"""Sender check used by email ingest.

Gmail `users.messages` payloads expose RFC 2822 headers as
`payload.headers[].name` / `value`. `googleapiclient` returns that JSON
unchanged (`JsonModel.deserialize`). These tests feed that shape into
`fetch_group_emails` and then into both ingest entry points.

A message is from the monitored mailbox only when the addr-spec matches
that mailbox exactly. An address that appears only in the display name,
or a different mailbox that merely contains the monitored address, must
be triaged. It must not be reported as `user_respond`, and it must not
move an existing assistant thread to `__end__`.
"""

import base64
import hashlib
import uuid
from email.utils import parseaddr

import httpx
import pytest
from unittest.mock import patch

import eaia.cron_graph as cron_graph
import eaia.gmail as gmail
import scripts.run_ingest as run_ingest

MONITORED = "exec@example.com"
ATTACKER = "attacker@evil.example"
SPOOFED_FROM = f'"Please review, {MONITORED}" <{ATTACKER}>'
SUBSTRING_MAILBOX_FROM = f"Someone <{MONITORED}.evil.example>"
OWNER_FROM = f"Executive <{MONITORED}>"
BARE_OWNER_FROM = MONITORED


def assistant_thread_id(gmail_thread_id: str) -> str:
    return str(uuid.UUID(hex=hashlib.md5(gmail_thread_id.encode("UTF-8")).hexdigest()))


def _address(from_header: str) -> str:
    """Addr-spec the tests accept as the sender mailbox."""
    _display, addr = parseaddr(from_header)
    return addr


def _b64(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii")


def gmail_message(message_id, thread_id, from_header, body, subject="Board packet"):
    return {
        "id": message_id,
        "threadId": thread_id,
        "payload": {
            "mimeType": "text/plain",
            "headers": [
                {"name": "From", "value": from_header},
                {"name": "To", "value": MONITORED},
                {"name": "Subject", "value": subject},
                {"name": "Date", "value": "Sat, 12 Dec 2026 12:00:00 +0000"},
            ],
            "body": {"data": _b64(body)},
        },
    }


class _Done:
    def __init__(self, payload):
        self._payload = payload

    def execute(self):
        return self._payload


class GmailService:
    """Minimal stand-in for the Gmail JSON the client returns after execute()."""

    def __init__(self, messages):
        self.ordered = list(messages)
        self.by_id = {message["id"]: message for message in messages}
        self.by_thread = {}
        for message in messages:
            self.by_thread.setdefault(message["threadId"], []).append(message)

    def users(self):
        return self

    def messages(self):
        return _Messages(self)

    def threads(self):
        return _Threads(self)


class _Messages:
    def __init__(self, service):
        self.service = service

    def list(self, **_kwargs):
        return _Done(
            {
                "messages": [
                    {"id": message["id"], "threadId": message["threadId"]}
                    for message in self.service.ordered
                ]
            }
        )

    def get(self, userId, id):
        return _Done(self.service.by_id[id])


class _Threads:
    def __init__(self, service):
        self.service = service

    def get(self, userId, id):
        return _Done({"id": id, "messages": self.service.by_thread[id]})


def _not_found(thread_id: str) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", f"http://api/threads/{thread_id}")
    response = httpx.Response(404, request=request)
    return httpx.HTTPStatusError("missing", request=request, response=response)


class IngestClient:
    def __init__(self, existing=None):
        self.threads_by_id = dict(existing or {})
        self.created = []
        self.state_updates = []
        self.threads = _ThreadsApi(self)
        self.runs = _RunsApi(self)
        self._run_calls = []

    @property
    def run_calls(self):
        return self._run_calls


class _ThreadsApi:
    def __init__(self, client):
        self.client = client

    async def get(self, thread_id):
        info = self.client.threads_by_id.get(thread_id)
        if info is None:
            raise _not_found(thread_id)
        return info

    async def create(self, thread_id):
        info = {"thread_id": thread_id, "metadata": {}}
        self.client.threads_by_id[thread_id] = info
        self.client.created.append(thread_id)
        return info

    async def update(self, thread_id, metadata=None):
        self.client.threads_by_id[thread_id]["metadata"].update(metadata or {})

    async def update_state(self, thread_id, values, as_node=None):
        self.client.state_updates.append(
            {"thread_id": thread_id, "values": values, "as_node": as_node}
        )


class _RunsApi:
    def __init__(self, client):
        self.client = client

    async def create(self, thread_id, assistant_id, input, multitask_strategy):
        self.client._run_calls.append(
            {
                "thread_id": thread_id,
                "assistant_id": assistant_id,
                "input": input,
                "multitask_strategy": multitask_strategy,
            }
        )


def _fetch(messages):
    service = GmailService(messages)
    with (
        patch.object(gmail, "get_credentials", return_value=object()),
        patch.object(gmail, "build", return_value=service),
    ):
        return list(gmail.fetch_group_emails(MONITORED, minutes_since=120))


async def _run_entry(entry, messages, client):
    service = GmailService(messages)
    with (
        patch.object(gmail, "get_credentials", return_value=object()),
        patch.object(gmail, "build", return_value=service),
    ):
        if entry == "cron":
            with patch.object(cron_graph, "client", client):
                await cron_graph.main(
                    {"minutes_since": 120},
                    {"configurable": {"email": MONITORED}},
                )
        elif entry == "ingest":
            with patch.object(run_ingest, "get_client", return_value=client):
                await run_ingest.main(
                    minutes_since=120,
                    email=MONITORED,
                    early=False,
                    rerun=True,
                )
        else:
            raise AssertionError(entry)


def _assert_triage(record, message):
    assert "user_respond" not in record
    assert record["id"] == message["id"]
    assert record["thread_id"] == message["threadId"]
    body = base64.urlsafe_b64decode(message["payload"]["body"]["data"]).decode("utf-8")
    assert record["page_content"] == body
    parsed = _address(record["from_email"])
    if parsed:
        assert parsed != MONITORED


def _assert_owner(records, message):
    assert records == [
        {
            "id": message["id"],
            "thread_id": message["threadId"],
            "user_respond": True,
        }
    ]


@pytest.mark.parametrize(
    "from_header",
    [SPOOFED_FROM, SUBSTRING_MAILBOX_FROM, f"Please review {MONITORED} <{ATTACKER}>"],
)
def test_fetch_does_not_treat_unrelated_mailbox_as_owner(from_header):
    message = gmail_message("m-spoof", "gmail-thread-spoof", from_header, "Sign the packet")
    records = _fetch([message])
    assert len(records) == 1
    _assert_triage(records[0], message)


def test_fetch_last_spoofed_message_is_triaged_and_earlier_message_is_not_owner():
    earlier = gmail_message(
        "m-earlier", "gmail-thread", "Colleague <colleague@example.com>", "Original"
    )
    spoof = gmail_message("m-spoof", "gmail-thread", SPOOFED_FROM, "Follow up")
    records = _fetch([earlier, spoof])
    assert [record.get("id") for record in records] == ["m-spoof"]
    assert all("user_respond" not in record for record in records)
    _assert_triage(records[0], spoof)


def test_fetch_exact_bracketed_owner_is_owner():
    message = gmail_message("m-owner", "gmail-thread-owner", OWNER_FROM, "I replied")
    _assert_owner(_fetch([message]), message)


def test_fetch_bare_owner_mailbox_is_owner():
    message = gmail_message("m-owner", "gmail-thread-owner", BARE_OWNER_FROM, "I replied")
    _assert_owner(_fetch([message]), message)


@pytest.mark.parametrize("entry", ["cron", "ingest"])
async def test_new_spoofed_message_is_triaged(entry):
    message = gmail_message("m-new", "gmail-new", SPOOFED_FROM, "Complete with Docusign")
    client = IngestClient()
    await _run_entry(entry, [message], client)
    aid = assistant_thread_id("gmail-new")
    assert client.created == [aid]
    assert client.state_updates == []
    assert [call["thread_id"] for call in client.run_calls] == [aid]
    assert len(client.run_calls) == 1
    emailed = client.run_calls[0]["input"]["email"]
    assert "user_respond" not in emailed
    assert emailed["id"] == "m-new"
    assert _address(emailed["from_email"]) == ATTACKER


@pytest.mark.parametrize("entry", ["cron", "ingest"])
async def test_spoofed_reply_does_not_end_pending_review(entry):
    message = gmail_message("m-reply", "gmail-open", SPOOFED_FROM, "Another request")
    aid = assistant_thread_id("gmail-open")
    client = IngestClient(
        existing={
            aid: {
                "thread_id": aid,
                "metadata": {"email_id": "m-original"},
            }
        }
    )
    await _run_entry(entry, [message], client)
    assert client.state_updates == []
    assert client.created == []
    assert [call["thread_id"] for call in client.run_calls] == [aid]
    emailed = client.run_calls[0]["input"]["email"]
    assert emailed["id"] == "m-reply"
    assert "user_respond" not in emailed


@pytest.mark.parametrize("entry", ["cron", "ingest"])
async def test_mixed_batch_ends_only_the_owner_thread(entry):
    spoof = gmail_message("m-spoof", "gmail-spoof", SPOOFED_FROM, "Needs a look")
    owner = gmail_message("m-owner", "gmail-owner", OWNER_FROM, "Sent from my mailbox")
    spoof_aid = assistant_thread_id("gmail-spoof")
    owner_aid = assistant_thread_id("gmail-owner")
    client = IngestClient(
        existing={
            spoof_aid: {"thread_id": spoof_aid, "metadata": {"email_id": "old-spoof"}},
            owner_aid: {"thread_id": owner_aid, "metadata": {"email_id": "old-owner"}},
        }
    )
    await _run_entry(entry, [spoof, owner], client)
    assert client.state_updates == [
        {"thread_id": owner_aid, "values": None, "as_node": "__end__"}
    ]
    assert [call["thread_id"] for call in client.run_calls] == [spoof_aid]
    assert client.run_calls[0]["input"]["email"]["id"] == "m-spoof"
    assert "user_respond" not in client.run_calls[0]["input"]["email"]


@pytest.mark.parametrize("entry", ["cron", "ingest"])
async def test_real_owner_message_without_thread_is_not_started(entry):
    message = gmail_message("m-owner", "gmail-owner", OWNER_FROM, "Already answered")
    client = IngestClient()
    await _run_entry(entry, [message], client)
    assert client.created == []
    assert client.state_updates == []
    assert client.run_calls == []


@pytest.mark.parametrize("entry", ["cron", "ingest"])
async def test_real_owner_message_ends_that_thread_only(entry):
    message = gmail_message("m-owner", "gmail-owner", OWNER_FROM, "Already answered")
    aid = assistant_thread_id("gmail-owner")
    client = IngestClient(
        existing={aid: {"thread_id": aid, "metadata": {"email_id": "older"}}}
    )
    await _run_entry(entry, [message], client)
    assert client.state_updates == [
        {"thread_id": aid, "values": None, "as_node": "__end__"}
    ]
    assert client.run_calls == []
    assert client.created == []
