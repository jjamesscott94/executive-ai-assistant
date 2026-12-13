"""Review-card descriptions must not run markup from an inbound email.

An outside sender can put HTML in the subject, From, Reply-To, To, and body.
Ingest keeps that text, and every review interrupt copies it into the card
description. Agent Inbox renders that description with remark-gfm and
rehype-raw and no sanitizer. These tests follow that path and fail while
sender markup can read the inbox credentials the review page stores.
"""

import asyncio
import base64
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph

from eaia.gmail import fetch_group_emails
from eaia.main.human_inbox import (
    notify,
    send_cal_invite,
    send_email_draft,
    send_message,
)
from eaia.schemas import State

RENDERER = Path(__file__).parent / "review_card_xss" / "render_description.mjs"
MONITORED = "owner@example.com"
CONFIG = {
    "configurable": {
        "email": MONITORED,
        "name": "Owner",
        "memory": False,
    }
}

OPERATIONS = {
    "notify": (notify, None),
    "send_message": (send_message, ("Question", {"content": "when?"})),
    "send_email_draft": (
        send_email_draft,
        ("ResponseEmailDraft", {"content": "Thanks", "new_recipients": []}),
    ),
    "send_cal_invite": (
        send_cal_invite,
        (
            "SendCalendarInvite",
            {
                "emails": ["sender@example.com"],
                "title": "Meet",
                "start_time": "2024-07-01T14:00:00",
                "end_time": "2024-07-01T14:30:00",
            },
        ),
    ),
}


def _hostile(marker: str) -> str:
    # Markup a sender can put in a message. The image handler is nested in a
    # frame the review renderer keeps; the parent page's image handler is not
    # the step that reads storage.
    return (
        f"{marker}\n\n"
        "<iframe srcdoc=\"<img src=x onerror=&quot;parent.__xss=1;"
        "parent.__stolen=parent.localStorage.getItem('inbox:langchain_api_key')"
        "&quot;>\"></iframe>"
    )


def _gmail_message(body: str, mime: str, subject: str, from_header: str, to_header: str, reply_to: str | None):
    encoded = base64.urlsafe_b64encode(body.encode()).decode()
    headers = [
        {"name": "From", "value": from_header},
        {"name": "To", "value": to_header},
        {"name": "Subject", "value": subject},
        {"name": "Date", "value": "Tue, 13 Dec 2026 12:00:00 +0000"},
    ]
    if reply_to is not None:
        headers.append({"name": "Reply-To", "value": reply_to})
    return {
        "id": "gmail-message-1",
        "threadId": "gmail-thread-1",
        "payload": {
            "mimeType": mime,
            "headers": headers,
            "body": {"data": encoded},
        },
    }


class _Call:
    def __init__(self, value):
        self._value = value

    def execute(self):
        return self._value


class _Service:
    def __init__(self, message):
        self._message = message

    def users(self):
        message = self._message

        class _Users:
            def messages(self):
                class _Messages:
                    def list(self, **kwargs):
                        # Gmail's list resource returns id and threadId; get returns the payload.
                        return _Call(
                            {
                                "messages": [
                                    {
                                        "id": message["id"],
                                        "threadId": message["threadId"],
                                    }
                                ]
                            }
                        )

                    def get(self, **kwargs):
                        return _Call(message)

                return _Messages()

            def threads(self):
                class _Threads:
                    def get(self, **kwargs):
                        return _Call({"id": message["threadId"], "messages": [message]})

                return _Threads()

        return _Users()


def _ingested_email(message):
    service = _Service(message)
    with (
        patch("eaia.gmail.get_credentials", return_value=object()),
        patch("eaia.gmail.build", return_value=service),
    ):
        rows = list(fetch_group_emails(MONITORED, minutes_since=60))
    emails = [row for row in rows if "page_content" in row]
    assert emails, "ingest dropped the inbound message before review"
    return emails[0]


def _description(operation, email):
    node, tool = OPERATIONS[operation]

    async def run(state, config, store):
        return await node(state, config, store)

    graph = StateGraph(State)
    graph.add_node("review", run)
    graph.add_edge(START, "review")
    graph.add_edge("review", END)
    compiled = graph.compile()
    messages = []
    if tool is not None:
        name, args = tool
        messages = [
            AIMessage(
                content="",
                tool_calls=[{"id": "call-1", "name": name, "args": args}],
            )
        ]

    async def collect():
        description = None
        async for chunk in compiled.astream(
            {"email": email, "messages": messages},
            CONFIG,
            stream_mode="updates",
        ):
            interrupt = chunk.get("__interrupt__")
            if interrupt:
                description = interrupt[0].value[0]["description"]
        return description

    description = asyncio.run(collect())
    assert description is not None, f"{operation} did not raise a review interrupt"
    return description


def _cases():
    cases = []
    fields = {
        "plain-body": dict(body_mime="text/plain", slot="body"),
        "html-body": dict(body_mime="text/html", slot="body"),
        "subject": dict(body_mime="text/plain", slot="subject"),
        "from": dict(body_mime="text/plain", slot="from"),
        "reply-to": dict(body_mime="text/plain", slot="reply-to"),
        "to": dict(body_mime="text/plain", slot="to"),
    }
    for field, spec in fields.items():
        for operation in OPERATIONS:
            marker = f"marker {field} {operation}"
            hostile = _hostile(marker)
            benign = "ordinary note"
            body = hostile if spec["slot"] == "body" else benign
            subject = hostile if spec["slot"] == "subject" else "Hello"
            from_header = hostile if spec["slot"] == "from" else "Sender <sender@example.com>"
            reply_to = hostile if spec["slot"] == "reply-to" else None
            to_header = hostile if spec["slot"] == "to" else MONITORED
            message = _gmail_message(
                body,
                spec["body_mime"],
                subject,
                from_header,
                to_header,
                reply_to,
            )
            email = _ingested_email(message)
            cases.append(
                {
                    "id": f"{field}:{operation}",
                    "marker": marker,
                    "markdown": _description(operation, email),
                }
            )
    return cases


def _render(cases):
    completed = subprocess.run(
        ["node", str(RENDERER)],
        input=json.dumps({"cases": cases}).encode(),
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise AssertionError(
            "review renderer failed\n"
            + completed.stderr.decode(errors="replace")
            + completed.stdout.decode(errors="replace")
        )
    payload = json.loads(completed.stdout.decode())
    return {item["id"]: item for item in payload["results"]}


def test_review_card_does_not_run_sender_markup():
    cases = _cases()
    rendered = _render(cases)
    failures = []
    for case in cases:
        result = rendered[case["id"]]
        if result["executed"]:
            failures.append(f"{case['id']} ran sender markup in the review page")
        elif case["marker"] not in result["text"]:
            failures.append(f"{case['id']} hid the sender's text")
    assert not failures, "\n".join(failures)
