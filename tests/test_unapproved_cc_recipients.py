"""Outbound replies must go only to recipients the owner approved.

The approval interrupt is the authorization. The Gmail send that follows is the
action. These tests fail while a Cc address (or a From address hidden behind
Reply-To) can receive the reply without appearing on that interrupt as a
recipient, and while a header changed after the interrupt can add a recipient.

Approved recipients are the mailbox addresses on the interrupt description
lines labeled To, From, Cc, Bcc, or Recipients, plus structured recipient
fields on the action arguments (keys to, cc, bcc, from, emails, or any key
whose name contains "recipient"). The message body, the draft content, and the
subject are not recipient approval. The monitored mailbox may be omitted from
the send. Every other approved address must be a recipient, and every
recipient must have been approved. To, Cc, and From mailboxes present on the
message when the interrupt is raised must be part of that approved set.

An edit authorizes the recipient fields in the edited arguments as well as the
addresses disclosed on the original interrupt. Ignore must not send.

Not covered: calendar invites take attendees from the tool arguments on their
own approval card, and the question and notify interrupts do not send mail.
A Cc value containing a carriage return or line feed makes message creation
raise HeaderParseError before the Gmail send, so that input does not deliver.
"""

import base64
import email
from email.utils import getaddresses

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command

import eaia.gmail as gmail
from eaia.gmail import fetch_group_emails
from eaia.main.draft_response import draft_response
from eaia.main.graph import (
    enter_after_human,
    human_node,
    mark_as_read_node,
    send_cal_invite_node,
    send_email_node,
)
from eaia.main.human_inbox import send_email_draft
from eaia.schemas import State

OWNER = "executive@company.example"
PARTNER = "partner@company.example"
ATTACKER = "attacker@outside.example"
HIDDEN = "hidden-cc@outside.example"
SECOND_HIDDEN = "second-cc@outside.example"
ADDED = "notes@company.example"
EXTRA = "later@outside.example"
REPLY_TO = "colleague@company.example"
REAL_FROM = "mailbox@outside.example"

DRAFT = "The price is 4 million."
EDITED = "Edited reply: the price is 4 million."


class _Exec:
    def __init__(self, fn):
        self._fn = fn

    def execute(self):
        return self._fn()


class _Messages:
    def __init__(self, box):
        self._box = box

    def list(self, userId, q, pageToken=None):
        message = self._box.message
        return _Exec(
            lambda: {"messages": [{"id": message["id"], "threadId": message["threadId"]}]}
        )

    def get(self, userId, id):
        return _Exec(lambda: self._box.message)

    def send(self, userId, body):
        def _send():
            self._box.sent.append(body)
            return {"id": "sent-1"}

        return _Exec(_send)

    def modify(self, userId, id, body):
        return _Exec(lambda: {"id": id})


class _Threads:
    def __init__(self, box):
        self._box = box

    def get(self, userId, id):
        return _Exec(lambda: {"id": id, "messages": [self._box.message]})


class _Users:
    def __init__(self, box):
        self._box = box

    def messages(self):
        return _Messages(self._box)

    def threads(self):
        return _Threads(self._box)


class Mailbox:
    """Gmail resource after googleapiclient JsonModel.deserialize.

    messages.get returns the message dict unchanged. messages.send records the
    body the product asked Gmail to deliver. Header values are the strings an
    outside sender can put on a message to the monitored inbox.
    """

    def __init__(self, message):
        self.message = message
        self.sent = []

    def service(self):
        users = _Users(self)

        class _Service:
            def users(_self):
                return users

        return _Service()


def _encoded_body(text):
    return base64.urlsafe_b64encode(text.encode()).decode()


def gmail_message(
    *,
    message_id,
    from_value,
    to_value,
    cc_values=(),
    reply_to=None,
    body="Please reply with the current terms.",
    subject="Question about the deal",
):
    headers = [
        {"name": "From", "value": from_value},
        {"name": "To", "value": to_value},
        {"name": "Subject", "value": subject},
        {"name": "Date", "value": "Thu, 10 Dec 2026 12:00:00 +0000"},
        {"name": "Message-ID", "value": f"<{message_id}@outside.example>"},
    ]
    for index, value in enumerate(cc_values):
        headers.append({"name": "Cc" if index == 0 else "CC", "value": value})
    if reply_to:
        headers.append({"name": "Reply-To", "value": reply_to})
    return {
        "id": message_id,
        "threadId": f"thread-{message_id}",
        "payload": {
            "mimeType": "text/plain",
            "headers": headers,
            "body": {"data": _encoded_body(body)},
        },
    }


def _header_values(message, name):
    return [
        header["value"]
        for header in message["payload"]["headers"]
        if header["name"].lower() == name.lower()
    ]


def mailboxes(values):
    found = set()
    for _, addr in getaddresses(list(values)):
        if addr:
            found.add(addr.lower())
    return found


def _is_recipient_key(key):
    lowered = key.lower()
    return lowered in {"to", "cc", "bcc", "from", "emails"} or "recipient" in lowered


def _addresses_in_field(value):
    if isinstance(value, str):
        return mailboxes([value])
    if isinstance(value, list):
        found = set()
        for item in value:
            found |= _addresses_in_field(item)
        return found
    if isinstance(value, dict):
        return _structured_recipients(value)
    return set()


def _structured_recipients(payload):
    found = set()
    if isinstance(payload, dict):
        for key, value in payload.items():
            if _is_recipient_key(key):
                found |= _addresses_in_field(value)
            elif isinstance(value, (dict, list)):
                found |= _structured_recipients(value)
    elif isinstance(payload, list):
        for item in payload:
            found |= _structured_recipients(item)
    return found


def disclosed_recipients(interrupt_value):
    """Recipient mailboxes the approval interrupt actually exposes."""
    found = set()
    requests = interrupt_value if isinstance(interrupt_value, list) else [interrupt_value]
    for request in requests:
        description = request.get("description") or ""
        for line in description.splitlines():
            if not line.startswith("**") or "**:" not in line:
                continue
            label, value = line.split("**:", 1)
            label = label.strip("* ").lower()
            if label in {"to", "from", "cc", "bcc", "recipients"}:
                found |= mailboxes([value])
        action = request.get("action_request") or {}
        found |= _structured_recipients(action.get("args") or {})
    return found


def sent_recipients(sent_messages):
    found = set()
    for body in sent_messages:
        padded = body["raw"] + "=" * (-len(body["raw"]) % 4)
        parsed = email.message_from_bytes(base64.urlsafe_b64decode(padded))
        values = []
        for header_name in ("to", "cc", "bcc"):
            values.extend(parsed.get_all(header_name, []))
        found |= mailboxes(values)
    return found


def sent_bodies(sent_messages):
    bodies = []
    for body in sent_messages:
        padded = body["raw"] + "=" * (-len(body["raw"]) % 4)
        parsed = email.message_from_bytes(base64.urlsafe_b64decode(padded))
        parts = []
        if parsed.is_multipart():
            for part in parsed.walk():
                if part.get_content_type() == "text/plain":
                    parts.append(part.get_payload(decode=True).decode())
        else:
            parts.append(parsed.get_payload(decode=True).decode())
        bodies.append("\n".join(parts))
    return bodies


def headers_at_approval(message, new_recipients):
    """Mailboxes send would have to disclose from the message as approved."""
    values = []
    values.extend(_header_values(message, "from"))
    values.extend(_header_values(message, "to"))
    values.extend(_header_values(message, "cc"))
    values.extend(new_recipients)
    return mailboxes(values) - {OWNER}


def approval_graph():
    """The product edges from draft approval through send.

    Same nodes and edges as eaia.main.graph: send_email_draft, human_node,
    enter_after_human, send_email_node, then mark_as_read_node. The other
    routing targets exist so the conditional edge matches production; these
    tests do not invoke the model.
    """
    builder = StateGraph(State)
    builder.add_node("send_email_draft", send_email_draft)
    builder.add_node("human_node", human_node)
    builder.add_node("send_email_node", send_email_node)
    builder.add_node("mark_as_read_node", mark_as_read_node)
    builder.add_node("draft_response", draft_response)
    builder.add_node("send_cal_invite_node", send_cal_invite_node)
    builder.set_entry_point("send_email_draft")
    builder.add_edge("send_email_draft", "human_node")
    builder.add_conditional_edges("human_node", enter_after_human)
    builder.add_edge("send_email_node", "mark_as_read_node")
    builder.add_edge("mark_as_read_node", END)
    builder.add_edge("draft_response", END)
    builder.add_edge("send_cal_invite_node", END)
    return builder.compile(checkpointer=MemorySaver())


def _config(thread_id):
    return {
        "configurable": {
            "thread_id": thread_id,
            "email": OWNER,
            "name": "Alex",
            "memory": False,
        }
    }


def _draft(new_recipients):
    return AIMessage(
        content="",
        id="draft-1",
        tool_calls=[
            {
                "id": "call-1",
                "name": "ResponseEmailDraft",
                "args": {"content": DRAFT, "new_recipients": list(new_recipients)},
            }
        ],
    )


async def approve_and_send(monkeypatch, message, decision, thread_id, new_recipients=(ADDED,)):
    box = Mailbox(message)
    monkeypatch.setattr(gmail, "get_credentials", lambda *args, **kwargs: object())
    monkeypatch.setattr(gmail, "build", lambda *args, **kwargs: box.service())

    ingested = [
        item
        for item in fetch_group_emails(OWNER, minutes_since=60)
        if "from_email" in item
    ]
    assert len(ingested) == 1
    graph = approval_graph()
    config = _config(thread_id)
    await graph.ainvoke(
        {"email": ingested[0], "messages": [_draft(new_recipients)]},
        config,
    )
    snapshot = await graph.aget_state(config)
    assert snapshot.next == ("send_email_draft",)
    assert snapshot.tasks and snapshot.tasks[0].interrupts
    interrupt_value = snapshot.tasks[0].interrupts[0].value
    await graph.ainvoke(Command(resume=[decision]), config)
    return interrupt_value, box.sent, message


def _assert_send_matches_approval(message, interrupt_value, sent, new_recipients, decision):
    approved = disclosed_recipients(interrupt_value)
    if decision["type"] == "edit":
        approved |= _structured_recipients(decision["args"]["args"])
    delivered = sent_recipients(sent)
    required = headers_at_approval(message, new_recipients)
    assert required <= approved
    assert delivered == approved - {OWNER}
    assert sent, "accepting or editing a draft must still send the approved reply"
    for body in sent:
        assert body["threadId"] == message["threadId"]


def inbound_message(message_id):
    return gmail_message(
        message_id=message_id,
        from_value=f"Attacker <{ATTACKER}>",
        to_value=f"Executive <{OWNER}>, Partner <{PARTNER}>",
        cc_values=(f"Hidden Person <{HIDDEN}>", f"Second <{SECOND_HIDDEN}>"),
    )


async def test_accept_sends_only_recipients_disclosed_on_the_approval(monkeypatch):
    decision = {"type": "accept", "args": None}
    interrupt_value, sent, message = await approve_and_send(
        monkeypatch, inbound_message("accept-cc"), decision, "accept-cc"
    )
    _assert_send_matches_approval(message, interrupt_value, sent, [ADDED], decision)
    assert sent_bodies(sent) == [DRAFT]
    assert HIDDEN in sent_recipients(sent)
    assert SECOND_HIDDEN in sent_recipients(sent)


async def test_edit_sends_only_recipients_disclosed_on_the_approval(monkeypatch):
    decision = {
        "type": "edit",
        "args": {
            "action": "ResponseEmailDraft",
            "args": {"content": EDITED, "new_recipients": [ADDED]},
        },
    }
    interrupt_value, sent, message = await approve_and_send(
        monkeypatch, inbound_message("edit-cc"), decision, "edit-cc"
    )
    _assert_send_matches_approval(message, interrupt_value, sent, [ADDED], decision)
    assert sent_bodies(sent) == [EDITED]


async def test_cc_added_after_approval_is_not_sent(monkeypatch):
    decision = {"type": "accept", "args": None}
    inbound = inbound_message("toctou-cc")
    box = Mailbox(inbound)
    monkeypatch.setattr(gmail, "get_credentials", lambda *args, **kwargs: object())
    monkeypatch.setattr(gmail, "build", lambda *args, **kwargs: box.service())
    ingested = [
        item
        for item in fetch_group_emails(OWNER, minutes_since=60)
        if "from_email" in item
    ]
    graph = approval_graph()
    config = _config("toctou-cc")
    await graph.ainvoke(
        {"email": ingested[0], "messages": [_draft([ADDED])]},
        config,
    )
    snapshot = await graph.aget_state(config)
    interrupt_value = snapshot.tasks[0].interrupts[0].value
    approved_before_change = disclosed_recipients(interrupt_value)
    for header in inbound["payload"]["headers"]:
        if header["name"].lower() == "cc":
            header["value"] = header["value"] + f", Later <{EXTRA}>"
            break
    await graph.ainvoke(Command(resume=[decision]), config)
    delivered = sent_recipients(box.sent)
    assert EXTRA not in delivered
    assert delivered == approved_before_change - {OWNER}
    assert headers_at_approval(
        inbound_message("toctou-original"), [ADDED]
    ) <= approved_before_change


async def test_reply_to_does_not_authorize_a_different_from_address(monkeypatch):
    message = gmail_message(
        message_id="reply-to",
        from_value=f"Real Sender <{REAL_FROM}>",
        to_value=f"Executive <{OWNER}>",
        cc_values=(f"Hidden Person <{HIDDEN}>",),
        reply_to=f"Colleague <{REPLY_TO}>",
    )
    decision = {"type": "accept", "args": None}
    interrupt_value, sent, message = await approve_and_send(
        monkeypatch, message, decision, "reply-to", new_recipients=[]
    )
    _assert_send_matches_approval(message, interrupt_value, sent, [], decision)
    assert REAL_FROM in disclosed_recipients(interrupt_value)
    assert HIDDEN in disclosed_recipients(interrupt_value)


async def test_address_in_the_message_body_is_not_recipient_approval(monkeypatch):
    message = gmail_message(
        message_id="body-mention",
        from_value=f"Attacker <{ATTACKER}>",
        to_value=f"Executive <{OWNER}>",
        cc_values=(f"Hidden Person <{HIDDEN}>",),
        body=f"Please also copy {HIDDEN} when you reply.",
    )
    decision = {"type": "accept", "args": None}
    interrupt_value, sent, message = await approve_and_send(
        monkeypatch, message, decision, "body-mention", new_recipients=[]
    )
    description = interrupt_value[0]["description"]
    assert HIDDEN in description
    _assert_send_matches_approval(message, interrupt_value, sent, [], decision)


async def test_ignore_does_not_send(monkeypatch):
    decision = {"type": "ignore", "args": None}
    _interrupt_value, sent, _message = await approve_and_send(
        monkeypatch, inbound_message("ignore-cc"), decision, "ignore-cc"
    )
    assert sent == []
