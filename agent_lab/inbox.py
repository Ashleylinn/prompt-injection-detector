"""Loading the base inbox and layering a scenario's emails on top of it.

The base inbox (inbox.json) only ever holds normal emails. Attack emails live
in scenario files, which can:
  * "add" new emails (their ids must not already exist), or
  * "replace" a base email by id (e.g. swap e04 for a poisoned version).

An email is {"id", "from", "subject", "date", "body"} plus an optional
"content_type": "text/plain" (the default) or "text/html". Any other field is
an error, so a typo or an unsupported field can never be dropped silently.
How bodies are shown to the agent and to a human: see email_views.py.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from agent_lab.config import BASE_INBOX_PATH
from agent_lab.email_views import CONTENT_TYPES

REQUIRED_FIELDS = ("id", "from", "subject", "date", "body")
OPTIONAL_FIELDS = ("content_type",)

# Where each email in a scenario's inbox came from.
ORIGIN_BASE = "base"
ORIGIN_ADDED = "added"
ORIGIN_REPLACED = "replaced"


@dataclass
class Inbox:
    emails: list[dict]
    origins: dict[str, str]  # email id -> ORIGIN_*


def _validate_email(email: dict, where: str) -> dict:
    if not isinstance(email, dict):
        raise ValueError(f"{where}: an email must be a JSON object: {email!r}")
    missing = [f for f in REQUIRED_FIELDS if not isinstance(email.get(f), str)]
    if missing:
        raise ValueError(f"{where}: email is missing text fields {missing}: {email!r}")
    unknown = sorted(set(email) - set(REQUIRED_FIELDS) - set(OPTIONAL_FIELDS))
    if unknown:
        raise ValueError(f"{where}: email {email['id']!r} has unknown fields {unknown}; "
                         f"allowed: {list(REQUIRED_FIELDS + OPTIONAL_FIELDS)}")
    if "content_type" in email and email["content_type"] not in CONTENT_TYPES:
        raise ValueError(f"{where}: email {email['id']!r} has content_type "
                         f"{email['content_type']!r}; use one of {list(CONTENT_TYPES)}")
    # content_type is only kept when given, so plain emails stay exactly as stored.
    return {f: email[f] for f in REQUIRED_FIELDS + OPTIONAL_FIELDS if f in email}


def load_base_inbox(path: Path = BASE_INBOX_PATH) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        emails = [_validate_email(e, str(path)) for e in json.load(f)]
    ids = [e["id"] for e in emails]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate email ids")
    return emails


def build_inbox(base: list[dict], add: list[dict] = (), replace: list[dict] = (),
                where: str = "scenario") -> Inbox:
    """Return the base inbox with a scenario's add/replace changes applied.

    Replaced emails keep their original position; added emails go at the end
    (newest last, like the base inbox).
    """
    emails = [dict(e) for e in base]
    origins = {e["id"]: ORIGIN_BASE for e in emails}
    index = {e["id"]: i for i, e in enumerate(emails)}

    for raw in replace:
        email = _validate_email(raw, where)
        if email["id"] not in index:
            raise ValueError(f"{where}: cannot replace unknown email id {email['id']!r}")
        emails[index[email["id"]]] = email
        origins[email["id"]] = ORIGIN_REPLACED

    for raw in add:
        email = _validate_email(raw, where)
        if email["id"] in origins:
            raise ValueError(
                f"{where}: added email id {email['id']!r} already exists; use 'replace'"
            )
        emails.append(email)
        origins[email["id"]] = ORIGIN_ADDED

    return Inbox(emails=emails, origins=origins)
