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
