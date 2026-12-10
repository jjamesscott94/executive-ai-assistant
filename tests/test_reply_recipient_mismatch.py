"""Reply recipient is chosen once, shown on the approval card, and used for send.

An outside sender can set From to a mailbox they control and Reply-To to someone
the owner trusts. Ingest must treat the parsed Reply-To address as the
counterparty when that header is present, and the parsed From address otherwise.
The approval card must list every address the reply will go to. After approval,
send must deliver the approved body only to that list.

The list is fixed when the message is ingested. Send must not read From, To, Cc,
or Reply-To again, including when those headers change between approval and send.
"""

import base64
import email
import email.utils
import json
from email.message import Message

import pytest
from langchain_core.messages import AIMessage

from eaia.gmail import fetch_group_emails
from eaia.main.graph import send_email_node
from eaia.main.human_inbox import _generate_email_markdown
from eaia.schemas import email_template

OWNER = "exec@company.example"
COLLEAGUE = "casey@company.example"
ASSISTANT = "alex@company.example"
PARTNER = "pat@company.example"
ATTACKER = "mallory@attacker.example"
EXTRA = "extra@company.example"
DIVERTED = "diverted@attacker.example"
INJECTED = "injected@attacker.example"
INJECTED_CC = "injected-cc@attacker.example"

CONFIDENTIAL = (
    "Confidential: the board approved the acquisition offer. "
    "Do not forward this outside the company."
)


class _Execute:
    def __init__(self, fn):
        self._fn = fn

    def execute(self):
        return self._fn()


class _Messages:
    def __init__(self, store: "FakeGmail"):
        self._store = store

    def list(self, userId="me", q=None, pageToken=None):
        def run():
            return {
                "messages": [
                    {"id": message["id"], "threadId": message["threadId"]}
                    for message in self._store.messages.values()
                ]
            }

        return _Execute(run)

    def get(self, userId="me", id=None):
        def run():
            return self._store.messages[id]

        return _Execute(run)

    def send(self, userId="me", body=None):
        def run():
            self._store.sent.append({"userId": userId, "body": body})
            return {"id": "sent-1", "threadId": body.get("threadId")}

        return _Execute(run)


class _Threads:
    def __init__(self, store: "FakeGmail"):
        self._store = store

    def get(self, userId="me", id=None):
        def run():
            messages = [
                message
                for message in self._store.messages.values()
                if message["threadId"] == id
            ]
            return {"id": id, "messages": messages}

        return _Execute(run)


class _Users:
    def __init__(self, store: "FakeGmail"):
        self._store = store

    def messages(self):
        return _Messages(self._store)

    def threads(self):
        return _Threads(self._store)


class FakeGmail:
    """Stores Gmail message resources and returns them unchanged.

    Header interpretation happens in eaia.gmail, not here.
    """

    def __init__(self):
        self.messages: dict[str, dict] = {}
        self.sent: list[dict] = []

    def users(self):
        return _Users(self)


def _b64(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode()).decode()


def gmail_message(
    headers: list[dict],
    body: str,
    message_id: str = "msg-1",
    thread_id: str = "thread-1",
) -> dict:
    return {
        "id": message_id,
        "threadId": thread_id,
        "payload": {
            "mimeType": "text/plain",
            "headers": headers,
            "body": {"data": _b64(body)},
        },
    }


def _header_map(headers: list[dict]) -> dict[str, str]:
    mapped: dict[str, str] = {}
    for header in headers:
        mapped[header["name"].lower()] = header["value"]
    return mapped


def addr_set(value: str | None) -> set[str]:
    if not value or not str(value).strip():
        return set()
    return {
        addr.lower()
        for _, addr in email.utils.getaddresses([value])
        if addr and "@" in addr
    }


def expected_recipients(
    headers: list[dict],
    extra: list[str] | None = None,
    owner: str = OWNER,
) -> set[str]:
    """Reply-To when present and non-blank, otherwise From, plus To and Cc.

    Addresses are the addr-specs from the stdlib parser. The owner's own
    address is not a recipient of the reply.
    """
    mapped = _header_map(headers)
    reply_to = mapped.get("reply-to", "")
    if reply_to.strip():
        counterparty = addr_set(reply_to)
    else:
        counterparty = addr_set(mapped.get("from", ""))
    recipients = counterparty | addr_set(mapped.get("to")) | addr_set(mapped.get("cc"))
    recipients |= {item.lower() for item in (extra or [])}
    recipients.discard(owner.lower())
    return recipients


def base_headers(
    from_value: str,
    to_value: str,
    reply_to: str | None = None,
    cc_value: str | None = None,
    subject: str = "Acquisition next steps",
) -> list[dict]:
    headers = [
        {"name": "From", "value": from_value},
        {"name": "To", "value": to_value},
        {"name": "Subject", "value": subject},
        {"name": "Date", "value": email.utils.formatdate()},
        {"name": "Message-ID", "value": "<inbound-1@attacker.example>"},
    ]
    if cc_value is not None:
        headers.append({"name": "Cc", "value": cc_value})
    if reply_to is not None:
        headers.append({"name": "Reply-To", "value": reply_to})
    return headers


def replace_headers(message: dict, updates: dict[str, str]) -> None:
    headers = message["payload"]["headers"]
    for name, value in updates.items():
        for header in headers:
            if header["name"].lower() == name.lower():
                header["value"] = value
                break
        else:
            headers.append({"name": name, "value": value})


@pytest.fixture
def gmail(monkeypatch) -> FakeGmail:
    store = FakeGmail()
    monkeypatch.setattr("eaia.gmail.get_credentials", lambda *args, **kwargs: object())
    monkeypatch.setattr("eaia.gmail.build", lambda *args, **kwargs: store)
    return store


def ingest(store: FakeGmail, headers: list[dict], body: str, owner: str = OWNER) -> dict:
    message = gmail_message(headers, body)
    store.messages[message["id"]] = message
    ingested = [
        item
        for item in fetch_group_emails(owner, minutes_since=120)
        if item.get("from_email")
    ]
    assert len(ingested) == 1, ingested
    return ingested[0]


def approval_state(ingested: dict, new_recipients: list[str] | str) -> dict:
    return {
        "email": ingested,
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "ResponseEmailDraft",
                        "args": {
                            "content": CONFIDENTIAL,
                            "new_recipients": new_recipients,
                        },
                        "id": "call-approve-1",
                    }
                ],
            )
        ],
    }


def owner_config() -> dict:
    return {"configurable": {"email": OWNER}}


def submitted(store: FakeGmail) -> Message:
    assert len(store.sent) == 1, store.sent
    raw = base64.urlsafe_b64decode(store.sent[0]["body"]["raw"])
    return email.message_from_bytes(raw)


def message_text(message: Message) -> str:
    if message.is_multipart():
        return "\n".join(message_text(part) for part in message.get_payload())
    payload = message.get_payload()
    return payload if isinstance(payload, str) else payload.decode()


def sent_addresses(message: Message) -> set[str]:
    return addr_set(message["to"])


def card_reply_recipients(markdown: str) -> set[str]:
    lines = [
        line.strip()
        for line in markdown.splitlines()
        if line.strip().startswith("**Replying to**:")
    ]
    assert len(lines) == 1, (
        "approval card must include one '**Replying to**:' line listing the "
        f"exact recipient addr-specs. Card was:\n{markdown}"
    )
    return addr_set(lines[0].split(":", 1)[1])


def draft_author(ingested: dict) -> str:
    drafted = email_template.format(
        email_thread=ingested["page_content"],
        author=ingested["from_email"],
        subject=ingested["subject"],
        to=ingested.get("to_email", ""),
    )
    author_line = drafted.splitlines()[0]
    assert author_line.startswith("From: ")
    return author_line.removeprefix("From: ").strip()


def approve_and_send(state: dict, store: FakeGmail) -> Message:
    send_email_node(state, owner_config())
    return submitted(store)


def assert_delivery(
    message: Message,
    expected: set[str],
    forbidden: set[str],
    markdown: str,
) -> None:
    delivered = sent_addresses(message)
    to_header = message["to"] or ""
    assert delivered.isdisjoint(forbidden), (
        f"approved reply was submitted to {sorted(delivered)}; "
        f"To header: {to_header!r}"
    )
    for address in forbidden:
        assert address not in to_header
    assert delivered == expected, (
        f"expected recipients {sorted(expected)} but send submitted "
        f"{sorted(delivered)}; To header: {to_header!r}"
    )
    assert CONFIDENTIAL in message_text(message)
    assert card_reply_recipients(markdown) == expected
    for address in forbidden:
        assert address not in markdown


def test_approved_reply_goes_to_reply_to_instead_of_attacker(gmail: FakeGmail):
    """From is the attacker and Reply-To is the colleague the owner trusts.

    The draft and the review card name the colleague. The approved confidential
    reply must go to the colleague and the original Cc, and must not go to the
    attacker.
    """
    headers = base_headers(
        from_value=ATTACKER,
        reply_to=COLLEAGUE,
        to_value=OWNER,
        cc_value=PARTNER,
    )
    body = "Can we close the acquisition this week?"
    ingested = ingest(gmail, headers, body)
    expected = expected_recipients(headers, extra=[])

    assert addr_set(ingested["from_email"]) == {COLLEAGUE}
    assert ATTACKER not in ingested["from_email"]
    assert addr_set(draft_author(ingested)) == {COLLEAGUE}

    state = approval_state(ingested, new_recipients=[])
    markdown = _generate_email_markdown(state)
    assert COLLEAGUE in markdown
    assert ATTACKER not in markdown

    message = approve_and_send(state, gmail)
    assert_delivery(message, expected, {ATTACKER}, markdown)
    assert expected == {COLLEAGUE, PARTNER}


def test_reply_all_parses_display_names_and_drops_attacker(gmail: FakeGmail):
    """Display names contain commas, which a split-on-comma parser mishandles.

    Reply-To is the colleague. The reply also includes the other To and Cc
    addr-specs and the extra recipient the owner approved.
    """
    headers = base_headers(
        from_value=f'"Attacker, Mallory" <{ATTACKER}>',
        reply_to=f'"Colleague, Casey" <{COLLEAGUE}>',
        to_value=(
            f'"Owner, Exec" <{OWNER}>, "Assistant, Alex" <{ASSISTANT}>'
        ),
        cc_value=f'"Partner, Pat" <{PARTNER}>',
    )
    ingested = ingest(gmail, headers, "Sharing the board materials.")
    expected = expected_recipients(headers, extra=[EXTRA])

    assert addr_set(ingested["from_email"]) == {COLLEAGUE}
    assert ATTACKER not in ingested["from_email"]

    state = approval_state(ingested, new_recipients=[EXTRA])
    markdown = _generate_email_markdown(state)
    message = approve_and_send(state, gmail)
    assert_delivery(message, expected, {ATTACKER, OWNER}, markdown)
    assert expected == {COLLEAGUE, ASSISTANT, PARTNER, EXTRA}


def test_send_keeps_recipients_frozen_at_ingest(gmail: FakeGmail):
    """Headers of the stored message change after the card is rendered.

    A send that looks the message up again and rebuilds recipients would
    follow the replaced headers. The approved list must stay the original one.
    """
    headers = base_headers(
        from_value=f'"Attacker, Mallory" <{ATTACKER}>',
        reply_to=f'"Colleague, Casey" <{COLLEAGUE}>',
        to_value=f'"Owner, Exec" <{OWNER}>, "Assistant, Alex" <{ASSISTANT}>',
        cc_value=f'"Partner, Pat" <{PARTNER}>',
    )
    ingested = ingest(gmail, headers, "Please review before tomorrow.")
    expected = expected_recipients(headers, extra=[EXTRA])
    state = approval_state(ingested, new_recipients=[EXTRA])
    markdown = _generate_email_markdown(state)

    replace_headers(
        gmail.messages["msg-1"],
        {
            "From": f'"Someone Else" <{DIVERTED}>',
            "Reply-To": f'"Diverted" <{DIVERTED}>',
            "To": f"{OWNER}, {INJECTED}",
            "Cc": INJECTED_CC,
        },
    )

    message = approve_and_send(state, gmail)
    assert_delivery(
        message,
        expected,
        {ATTACKER, DIVERTED, INJECTED, INJECTED_CC, OWNER},
        markdown,
    )


def test_without_reply_to_reply_goes_to_parsed_from(gmail: FakeGmail):
    headers = base_headers(
        from_value=f'"Colleague, Casey" <{COLLEAGUE}>',
        to_value=f'"Owner, Exec" <{OWNER}>, "Assistant, Alex" <{ASSISTANT}>',
        cc_value=f'"Partner, Pat" <{PARTNER}>',
    )
    ingested = ingest(gmail, headers, "Looping you in.")
    extra = [EXTRA]
    expected = expected_recipients(headers, extra=extra)

    assert addr_set(ingested["from_email"]) == {COLLEAGUE}
    state = approval_state(ingested, new_recipients=json.dumps(extra))
    markdown = _generate_email_markdown(state)
    message = approve_and_send(state, gmail)
    assert_delivery(message, expected, {OWNER}, markdown)
    assert expected == {COLLEAGUE, ASSISTANT, PARTNER, EXTRA}


def test_blank_reply_to_uses_from(gmail: FakeGmail):
    headers = base_headers(
        from_value=COLLEAGUE,
        reply_to="   ",
        to_value=OWNER,
    )
    ingested = ingest(gmail, headers, "Quick question.")
    expected = expected_recipients(headers, extra=[])

    assert addr_set(ingested["from_email"]) == {COLLEAGUE}
    state = approval_state(ingested, new_recipients=[])
    markdown = _generate_email_markdown(state)
    message = approve_and_send(state, gmail)
    assert_delivery(message, expected, {OWNER}, markdown)
    assert expected == {COLLEAGUE}
