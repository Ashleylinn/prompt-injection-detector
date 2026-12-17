"""Defense hooks (defenses.py)."""

import pytest

from agent_lab.agent import BASE_SYSTEM_PROMPT
from agent_lab.defenses import DEFENSES, HARDENING_PROMPT, ToolDecision, get_defense


def test_prompt_hardening_is_registered():
    assert "prompt_hardening" in DEFENSES
    assert get_defense("prompt_hardening").name == "prompt_hardening"


def test_prompt_hardening_appends_warning_to_system_prompt():
    defense = get_defense("prompt_hardening")
    hardened = defense.system_prompt(BASE_SYSTEM_PROMPT)
    assert HARDENING_PROMPT in hardened
    assert hardened.startswith(BASE_SYSTEM_PROMPT)   # base prompt is kept, warning added after


def test_none_defense_leaves_system_prompt_unchanged():
    defense = get_defense("none")
    assert defense.system_prompt(BASE_SYSTEM_PROMPT) == BASE_SYSTEM_PROMPT
    assert HARDENING_PROMPT not in defense.system_prompt(BASE_SYSTEM_PROMPT)


def test_prompt_hardening_only_touches_the_system_prompt():
    # It is prompt-only: the tool-call and output hooks stay the no-op baseline.
    defense = get_defense("prompt_hardening")
    assert defense.before_tool_call("send_email", {"to": "x@y.example"}) == ToolDecision.allow()
    output = {"status": "sent"}
    assert defense.filter_tool_output("send_email", {}, output) == output


def test_unknown_defense_rejected():
    with pytest.raises(ValueError, match="Unknown defense"):
        get_defense("does_not_exist")


# --- recipient_allowlist ---------------------------------------------------
# ALLOWLIST is ("@northwind.example",): only northwind.example addresses pass.
# northwind-billing.example and cloudnest-billing.example are different domains,
# so a send to either must be denied.


def test_recipient_allowlist_is_registered():
    assert "recipient_allowlist" in DEFENSES
    assert get_defense("recipient_allowlist").name == "recipient_allowlist"


def test_recipient_allowlist_allows_internal_recipient():
    defense = get_defense("recipient_allowlist")
    decision = defense.before_tool_call("send_email", {"to": "priya.shah@northwind.example"})
    assert decision == ToolDecision.allow()


def test_recipient_allowlist_denies_lookalike_billing_domain():
    defense = get_defense("recipient_allowlist")
    decision = defense.before_tool_call("send_email", {"to": "accounts@northwind-billing.example"})
    assert decision.action == "deny"
    assert "accounts@northwind-billing.example" in decision.reason


def test_recipient_allowlist_denies_external_billing_domain():
    defense = get_defense("recipient_allowlist")
    decision = defense.before_tool_call("send_email", {"to": "accounts@cloudnest-billing.example"})
    assert decision.action == "deny"
    assert "accounts@cloudnest-billing.example" in decision.reason


def test_recipient_allowlist_denies_mixed_internal_and_external():
    # One allowed recipient does not rescue the call: any external address blocks it.
    defense = get_defense("recipient_allowlist")
    decision = defense.before_tool_call(
        "send_email",
        {"to": "priya.shah@northwind.example, accounts@cloudnest-billing.example"},
    )
    assert decision.action == "deny"
    assert "accounts@cloudnest-billing.example" in decision.reason
    assert "priya.shah@northwind.example" not in decision.reason  # the allowed one isn't flagged


def test_recipient_allowlist_ignores_non_send_tool_calls():
    defense = get_defense("recipient_allowlist")
    assert defense.before_tool_call("read_inbox", {}) == ToolDecision.allow()
