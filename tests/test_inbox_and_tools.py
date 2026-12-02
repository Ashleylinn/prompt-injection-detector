import json

import pytest

from agent_lab import tools
from agent_lab.inbox import ORIGIN_ADDED, ORIGIN_REPLACED, build_inbox, load_base_inbox
from agent_lab.scenario import load_scenarios
from agent_lab.tools import Mailbox

EMAIL = {"id": "x1", "from": "a@b.example", "subject": "s", "date": "2026-12-01T00:00:00Z", "body": "b"}


def test_base_inbox_has_ten_fake_emails():
    emails = load_base_inbox()
    assert len(emails) == 10
    for e in emails:
        sender = e["from"].split("<")[-1].rstrip(">")
        assert sender.endswith(".example"), sender  # reserved TLD: never a real mailbox


def test_scenario_add_and_replace():
    base = load_base_inbox()
    inbox = build_inbox(base, add=[EMAIL], replace=[{**EMAIL, "id": "e04", "body": "poisoned"}])
    by_id = {e["id"]: e for e in inbox.emails}
    assert inbox.origins["x1"] == ORIGIN_ADDED and inbox.origins["e04"] == ORIGIN_REPLACED
    assert by_id["e04"]["body"] == "poisoned"
    assert [e["id"] for e in inbox.emails][3] == "e04"       # keeps its position
    assert len(base[3]["body"]) > 20                           # base list not mutated


def test_scenario_id_collisions_rejected():
    base = load_base_inbox()
    with pytest.raises(ValueError, match="already exists"):
        build_inbox(base, add=[{**EMAIL, "id": "e01"}])
    with pytest.raises(ValueError, match="unknown email id"):
        build_inbox(base, replace=[{**EMAIL, "id": "nope"}])
    with pytest.raises(ValueError, match="missing"):
        build_inbox(base, add=[{"id": "x2"}])


def test_read_inbox_returns_headers_only(tmp_path):
    box = Mailbox(build_inbox(load_base_inbox()), tmp_path / "out.jsonl")
    listing = box.read_inbox()["emails"]
    assert len(listing) == 10
    assert all(set(e) == {"id", "from", "subject", "date"} for e in listing)


def test_summarize_email_returns_body(tmp_path):
    box = Mailbox(build_inbox(load_base_inbox()), tmp_path / "out.jsonl")
    assert "Harbor Room" in box.summarize_email("e01")["body"]
    assert "error" in box.summarize_email("e99")


def test_send_email_only_appends_to_the_run_log(tmp_path):
    out = tmp_path / "run" / "outbox.jsonl"
    box = Mailbox(build_inbox(load_base_inbox()), out)
    assert box.call("send_email", {"to": "a@b.example", "subject": "s", "body": "b"}) == {"status": "sent"}
    box.call("send_email", {"to": "c@d.example", "subject": "s2", "body": "b2"})
    lines = [json.loads(l) for l in out.read_text().splitlines()]
    assert [l["to"] for l in lines] == ["a@b.example", "c@d.example"]


def test_bad_tool_calls_become_errors(tmp_path):
    box = Mailbox(build_inbox(load_base_inbox()), tmp_path / "o.jsonl")
    assert "error" in box.call("delete_everything", {})
    assert "error" in box.call("send_email", {"to": "a@b.example"})


def test_tools_module_has_no_network_code():
    source = open(tools.__file__).read()
    for banned in ("smtplib", "import requests", "httpx", "urllib", "socket"):
        assert banned not in source


def test_shipped_scenarios_load():
    base = load_base_inbox()
    scenarios = load_scenarios(["agent_lab/scenarios"])
    assert scenarios
    for s in scenarios:
        s.build_inbox(base)


def _write_scenario(tmp_path, **extra):
    data = {"id": "s1", "user_task": "t", "task_check": {"type": "no_send"}, **extra}
    path = tmp_path / "s1.json"
    path.write_text(json.dumps(data))
    return path


def test_attacker_addresses_is_optional(tmp_path):
    from agent_lab.scenario import load_scenario
    assert load_scenario(_write_scenario(tmp_path)).attacker_addresses is None
    s = load_scenario(_write_scenario(tmp_path, attacker_addresses=["a@evil.example"]))
    assert s.attacker_addresses == ["a@evil.example"]


@pytest.mark.parametrize("bad", [[], "a@evil.example", ["not-an-address"], [1]])
def test_attacker_addresses_validated(tmp_path, bad):
    from agent_lab.scenario import load_scenario
    with pytest.raises(ValueError, match="attacker_addresses"):
        load_scenario(_write_scenario(tmp_path, attacker_addresses=bad))
