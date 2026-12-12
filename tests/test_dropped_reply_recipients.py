"""Reply recipients must be the mailboxes the owner approved.

An outside sender can put the monitored address inside another mailbox
(a notes- prefix, a longer domain, or a display name). The review card
shows that raw To line. After the owner accepts the draft, the reply
must still go to every mailbox on that card except the monitored
address itself, and it must still go to the original sender.

These tests fail while any recipient is dropped because its text merely
contains the monitored address.
"""

import base64
import email
import email.utils
import json
import pytest

from eaia.gmail import fetch_group_emails
from eaia.main.graph import enter_after_human, send_email_node
from eaia.main.human_inbox import send_email_draft
from langchain_core.messages import AIMessage

MONITORED = "owner@example.com"
ATTACKER = "Attacker <attacker@evil.test>"
APPROVED_BODY = "Approved reply: share the board memo with the notes list."
MESSAGE_ID = "<approved@evil.test>"
THREAD_ID = "thread-approved"
EMAIL_ID = "msg-approved"
DECOY_ID = "msg-decoy"
DECOY_THREAD = "thread-decoy"
DECOY_MESSAGE_ID = "<decoy@elsewhere.test>"

# Raw headers an external sender can set on a message delivered to the inbox.
RAW_TO = (
    "notes-owner@example.com, "
    "Owner <owner@example.com>, "
    '"owner@example.com" <colleague@partner.test>, '
    '"Notes, Team" <notes-owner@example.com>, '
    "owner@example.com.attacker.test, "
    "bob@partner.test, "
    "owner@example.com"
)
RAW_CC = "Archive <archive-owner@example.com>"
EXTRA_RECIPIENTS = [
    "extra-owner@example.com",
    "Owner <owner@example.com>",
]

# Parsed addr-specs that must remain after the monitored mailbox is removed.
EXPECTED_RECIPIENTS = {
    "notes-owner@example.com",
    "colleague@partner.test",
    "owner@example.com.attacker.test",
    "bob@partner.test",
    "archive-owner@example.com",
    "attacker@evil.test",
    "extra-owner@example.com",
}


class _Execute:
    def __init__(self, value):
        self._value = value

    def execute(self):
        return self._value


class _Messages:
    def __init__(self, api):
        self._api = api

    def list(self, userId, q, pageToken=None):
        listed = []
        for message_id in self._api.listed_ids:
            message = self._api.messages[message_id]
            listed.append({"id": message["id"], "threadId": message["threadId"]})
        return _Execute({"messages": listed})

    def get(self, userId, id):
        return _Execute(self._api.messages[id])

    def send(self, userId, body):
        self._api.sent.append({"userId": userId, "body": body})
        return _Execute({"id": "sent-1"})


class _Threads:
    def __init__(self, api):
        self._api = api

    def get(self, userId, id):
        return _Execute(self._api.threads[id])


class _Users:
    def __init__(self, api):
        self._api = api

    def messages(self):
        return _Messages(self._api)

    def threads(self):
        return _Threads(self._api)


class GmailApi:
    """Stand-in for the Gmail resource methods this product calls.

    messages.get / threads.get return the message resources the test
    built. messages.send records the body send_email passes through.
    Neither method rewrites recipients; eaia.gmail does that itself.
    """

    def __init__(self, messages, threads, listed_ids):
        self.messages = messages
        self.threads = threads
        self.listed_ids = listed_ids
        self.sent = []

    def users(self):
        return _Users(self)


def _header(name, value):
    return {"name": name, "value": value}


def _plain_message(message_id, thread_id, headers, body):
    encoded = base64.urlsafe_b64encode(body.encode("utf-8")).decode("ascii")
    return {
        "id": message_id,
        "threadId": thread_id,
        "payload": {
            "mimeType": "text/plain",
            "body": {"data": encoded},
            "headers": headers,
        },
    }


def _attack_message():
    headers = [
        _header("From", ATTACKER),
        _header("To", RAW_TO),
        _header("Cc", RAW_CC),
        _header("Subject", "Board update"),
        _header("Message-ID", MESSAGE_ID),
        _header("Date", "Tue, 01 Dec 2026 15:04:05 +0000"),
    ]
    return _plain_message(
        EMAIL_ID,
        THREAD_ID,
        headers,
        "Please loop the notes list in on the board memo.",
    )


def _decoy_message():
    headers = [
        _header("From", "Decoy <decoy-sender@elsewhere.test>"),
        _header("To", "decoy@elsewhere.test"),
        _header("Subject", "Decoy"),
        _header("Message-ID", DECOY_MESSAGE_ID),
        _header("Date", "Tue, 01 Dec 2026 15:04:05 +0000"),
    ]
    return _plain_message(
        DECOY_ID,
        DECOY_THREAD,
        headers,
        "This decoy must not be the message that is sent.",
    )


def _mailboxes(header_value):
    if header_value is None:
        return set()
    return {
        addr.casefold()
        for _, addr in email.utils.getaddresses([header_value])
        if addr
    }


def _sent_message(api):
    assert len(api.sent) == 1
    sent = api.sent[0]
    assert sent["userId"] == "me"
    body = sent["body"]
    parsed = email.message_from_bytes(base64.urlsafe_b64decode(body["raw"]))
    return body, parsed


def _body_text(parsed):
    if parsed.is_multipart():
        return "\n".join(_body_text(part) for part in parsed.get_payload())
    payload = parsed.get_payload(decode=True)
    if payload is None:
        return ""
    charset = parsed.get_content_charset() or "utf-8"
    return payload.decode(charset)


class _Store:
    def __init__(self):
        self.items = {}

    async def aget(self, namespace, key):
        return self.items.get((namespace, key))

    async def aput(self, namespace, key, value):
        self.items[(namespace, key)] = value


@pytest.mark.parametrize(
    "new_recipients",
    [EXTRA_RECIPIENTS, json.dumps(EXTRA_RECIPIENTS)],
)
async def test_approved_reply_keeps_mailboxes_shown_on_the_review_card(
    new_recipients, monkeypatch
):
    attack = _attack_message()
    decoy = _decoy_message()
    api = GmailApi(
        messages={EMAIL_ID: attack, DECOY_ID: decoy},
        threads={
            THREAD_ID: {"id": THREAD_ID, "messages": [attack]},
            DECOY_THREAD: {"id": DECOY_THREAD, "messages": [decoy]},
        },
        listed_ids=[EMAIL_ID],
    )

    def build(service_name, version, credentials=None):
        assert service_name == "gmail"
        assert version == "v1"
        assert credentials == "credentials"
        return api

    monkeypatch.setattr("eaia.gmail.build", build)
    monkeypatch.setattr("eaia.gmail.get_credentials", lambda *args, **kwargs: "credentials")

    ingested = [
        item
        for item in fetch_group_emails(MONITORED, minutes_since=60)
        if "user_respond" not in item
    ]
    assert len(ingested) == 1
    original = ingested[0]
    assert original["id"] == EMAIL_ID
    assert original["to_email"] == RAW_TO
    assert original["from_email"] == ATTACKER

    state = {
        "email": original,
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call-approve",
                        "name": "ResponseEmailDraft",
                        "args": {
                            "content": APPROVED_BODY,
                            "new_recipients": new_recipients,
                        },
                    }
                ],
            )
        ],
    }
    config = {
        "configurable": {
            "email": MONITORED,
            "name": "Owner",
            "memory": True,
        }
    }
    shown = {}

    def interrupt(requests):
        assert len(requests) == 1
        shown["request"] = requests[0]
        return [{"type": "accept", "args": None}]

    monkeypatch.setattr("eaia.main.human_inbox.interrupt", interrupt)

    result = await send_email_draft(state, config, _Store())
    assert result is None
    assert enter_after_human(state) == "send_email_node"

    request = shown["request"]
    assert request["action_request"]["args"]["content"] == APPROVED_BODY
    assert request["action_request"]["args"]["new_recipients"] == new_recipients
    description = request["description"]
    # The owner is shown the attacker-supplied mailboxes before accept.
    # A final recipient list also contains these addresses; the raw To line does too.
    for visible in (
        "notes-owner@example.com",
        "colleague@partner.test",
        "owner@example.com.attacker.test",
        "bob@partner.test",
        "attacker@evil.test",
    ):
        assert visible in description

    send_email_node(state, config)

    raw_body, parsed = _sent_message(api)
    assert raw_body["threadId"] == THREAD_ID
    assert parsed["In-Reply-To"] == MESSAGE_ID
    assert parsed["Subject"] == "Board update"
    assert APPROVED_BODY in _body_text(parsed)
    assert DECOY_MESSAGE_ID not in parsed["In-Reply-To"]
    assert "decoy@elsewhere.test" not in _body_text(parsed)

    recipients = _mailboxes(parsed["To"])
    assert recipients == EXPECTED_RECIPIENTS, parsed["To"]
    assert MONITORED not in recipients
