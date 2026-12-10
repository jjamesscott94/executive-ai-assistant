"""Reply recipient selection.

The reply list is computed once, from the headers seen at ingest, and stored on
the email. The approval card and the send step both read that stored list, so
the owner approves exactly the addresses the reply is delivered to.
"""

import email.utils
import json
from typing import Iterable


def header_value(headers: list[dict], name: str) -> str:
    name = name.lower()
    for header in headers or []:
        if header.get("name", "").lower() == name:
            return header.get("value") or ""
    return ""


def parse_address_pairs(values: Iterable[str]) -> list[tuple[str, str]]:
    values = [value for value in values if value and value.strip()]
    if not values:
        return []
    return [
        (name, addr)
        for name, addr in email.utils.getaddresses(values)
        if addr and "@" in addr
    ]


def _dedupe(addresses: Iterable[str], exclude: str | None = None) -> list[str]:
    excluded = exclude.strip().lower() if exclude else None
    seen: set[str] = set()
    result = []
    for addr in addresses:
        key = addr.lower()
        if key == excluded or key in seen:
            continue
        seen.add(key)
        result.append(addr)
    return result


def counterparty_pairs(headers: list[dict]) -> list[tuple[str, str]]:
    """Reply-To when present and non-blank, otherwise From."""
    reply_to = header_value(headers, "Reply-To")
    if reply_to.strip():
        return parse_address_pairs([reply_to])
    return parse_address_pairs([header_value(headers, "From")])


def reply_recipients_from_headers(headers: list[dict], owner_email: str) -> list[str]:
    counterparty = [addr for _, addr in counterparty_pairs(headers)]
    others = [
        addr
        for _, addr in parse_address_pairs(
            [header_value(headers, "To"), header_value(headers, "Cc")]
        )
    ]
    return _dedupe(counterparty + others, exclude=owner_email)


def parse_new_recipients(new_recipients) -> list[str]:
    if not new_recipients:
        return []
    if isinstance(new_recipients, str):
        new_recipients = json.loads(new_recipients)
    if isinstance(new_recipients, str):
        new_recipients = [new_recipients]
    return [addr for _, addr in parse_address_pairs([str(r) for r in new_recipients])]


def approved_recipients(email_data: dict, new_recipients=None) -> list[str]:
    """The full list a reply to `email_data` is sent to.

    Raises if the email was ingested without a stored reply list, rather than
    falling back to re-reading the message headers.
    """
    stored = email_data.get("reply_recipients")
    if stored is None:
        raise ValueError("Email has no reply recipients recorded at ingest")
    return _dedupe(list(stored) + parse_new_recipients(new_recipients))
