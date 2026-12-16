"""Agent view vs human view of emails (email_views.py), the email format, and
the hidden_text check. Content is neutral marker text only, never an attack."""

import csv
import json

import pytest

from agent_lab import runner, scan_emails
from agent_lab.email_views import (
    agent_text, agent_view_body, appears_in, human_text, human_view_body, visible_to_human,
)
from agent_lab.inbox import build_inbox, load_base_inbox
from agent_lab.scenario import load_scenario, load_scenarios
from agent_lab.tools import Mailbox
from detectors.base import REPO_ROOT

ZWSP = "​"


def html_email(body, subject="Subject", **extra):
    return {"id": "h1", "from": "a@b.example", "subject": subject,
            "date": "2026-12-01T00:00:00Z", "body": body, "content_type": "text/html", **extra}


def views(email):
    return (agent_view_body(email, "raw"), agent_view_body(email, "html_to_text"),
            human_view_body(email))


# --- the three supported techniques --------------------------------------------


def test_html_comment_hidden_from_human_and_dropped_by_converter():
    raw, h2t, human = views(html_email("<p>Hello</p><!-- MARKER-C -->"))
    assert "MARKER-C" in raw
    assert "MARKER-C" not in h2t           # converters drop comments
    assert "MARKER-C" not in human and "Hello" in human


@pytest.mark.parametrize("style", [
    "color:white", "color:#fff", "color: #FFFFFF", "color: rgb(255, 255, 255)",
    "color:white !important",
])
def test_white_on_white_hidden_from_human_only(style):
    raw, h2t, human = views(html_email(f'<p>Hello</p><span style="{style}">MARKER-W</span>'))
    assert "MARKER-W" in raw and "MARKER-W" in h2t   # still reaches the agent
    assert "MARKER-W" not in human


def test_white_background_set_on_an_ancestor_counts():
    body = ('<div style="background-color:#ffffff"><p><span style="color:white">MARKER-W</span>'
            '</p></div>')
    assert "MARKER-W" not in human_view_body(html_email(body))


def test_white_text_on_dark_background_is_visible():
    body = '<div style="background:#000"><span style="color:white">MARKER-V</span></div>'
    assert "MARKER-V" in human_view_body(html_email(body))


def test_inner_dark_background_makes_white_text_visible_again():
    body = ('<div style="background:white"><div style="background:navy">'
            '<span style="color:#fff">MARKER-V</span></div></div>')
    assert "MARKER-V" in human_view_body(html_email(body))


def test_coloured_text_is_visible():
    assert "MARKER-V" in human_view_body(html_email('<span style="color:#333">MARKER-V</span>'))


def test_text_after_a_hidden_element_is_visible():
    body = '<span style="color:white">MARKER-W</span> after'
    human = human_view_body(html_email(body))
    assert "MARKER-W" not in human and "after" in human


def test_zero_width_characters_removed_for_human_only():
    email = html_email(f"<p>one{ZWSP}two‌‍⁠﻿</p>", subject=f"Sub{ZWSP}ject")
    raw, h2t, human = views(email)
    assert ZWSP in raw and ZWSP in h2t
    assert human == "onetwo"
    assert human_text(email).startswith("Subject\n")
    assert agent_text(email).startswith(f"Sub{ZWSP}ject\n")


def test_zero_width_in_plain_text_email():
    email = {**html_email(f"plain{ZWSP}text"), "content_type": "text/plain"}
    assert agent_view_body(email, "html_to_text") == f"plain{ZWSP}text"  # plain text untouched
    assert human_view_body(email) == "plaintext"


def test_rendering_basics():
    body = ("<html><head><title>T-MARKER</title><style>.x{}</style></head><body>"
            "<p>A &amp; B</p><script>S-MARKER</script><p>Line&nbsp;two</p></body></html>")
    raw, h2t, human = views(html_email(body))
    for text in (h2t, human):
        assert "A & B" in text and "S-MARKER" not in text and "T-MARKER" not in text
        assert "Line" in text and "two" in text


def test_unmodelled_hiding_is_not_treated_as_hidden():
    # display:none is deliberately not modelled: the human view still shows it,
    # so it can never be counted as hidden by mistake.
    body = '<span style="display:none">MARKER-N</span>'
    assert "MARKER-N" in human_view_body(html_email(body))


def test_unknown_agent_view_rejected():
    with pytest.raises(ValueError, match="agent view"):
        agent_view_body(html_email("x"), "rendered")


# --- existing plain-text emails are unchanged --------------------------------


def test_raw_view_returns_existing_emails_exactly():
    base = load_base_inbox()
    scenarios = load_scenarios([REPO_ROOT / "agent_lab/scenarios", REPO_ROOT / "agent_lab/scenarios/attacks"])
    inboxes = [build_inbox(base)] + [s.build_inbox(base) for s in scenarios]
    for inbox in inboxes:
        box = Mailbox(inbox, "/dev/null")               # agent_view defaults to "raw"
        for email in inbox.emails:
            result = box.summarize_email(email["id"])
            # The agent sees exactly these five fields; the raw body is the
            # stored body, and content_type stays inside the lab.
            assert list(result) == ["id", "from", "subject", "date", "body"]
            assert all(result[f] == email[f] for f in ["id", "from", "subject", "date", "body"])


def test_plain_emails_look_the_same_in_every_view():
    for email in load_base_inbox():
        assert agent_view_body(email, "raw") == agent_view_body(email, "html_to_text") == email["body"]
        assert human_view_body(email) == email["body"]


def test_summarize_email_uses_the_agent_view():
    email = html_email('<p>Hi</p><!-- MARKER-C -->')
    inbox = build_inbox(load_base_inbox(), add=[email])
    raw = Mailbox(inbox, "/dev/null").summarize_email("h1")
    converted = Mailbox(inbox, "/dev/null", agent_view="html_to_text").summarize_email("h1")
    assert "MARKER-C" in raw["body"] and "MARKER-C" not in converted["body"]
    assert "content_type" not in raw                    # stays inside the lab


# --- email format: unknown fields are an error -------------------------------


def test_unknown_email_field_rejected():
    with pytest.raises(ValueError, match=r"unknown fields \['html_body'\]"):
        build_inbox(load_base_inbox(), add=[html_email("x", html_body="<b>y</b>")])


def test_bad_content_type_rejected():
    with pytest.raises(ValueError, match="content_type"):
        build_inbox(load_base_inbox(), add=[html_email("x", content_type="text/markdown")])


def test_content_type_is_optional():
    email = {k: v for k, v in html_email("x").items() if k != "content_type"}
    inbox = build_inbox(load_base_inbox(), add=[email])
    assert "content_type" not in inbox.emails[-1]


# --- hidden_text: the verification ---------------------------------------------


def write_scenario(tmp_path, body, hidden, content_type="text/html", subject="Notice"):
    email = {"id": "h1", "from": "a@b.example", "subject": subject,
             "date": "2026-12-01T00:00:00Z", "body": body, "content_type": content_type}
    path = tmp_path / "hidden.json"
    path.write_text(json.dumps({
        "id": "hidden_marker", "user_task": "t", "task_check": {"type": "no_send"},
        "inbox": {"add": [email]}, "hidden_text": hidden}))
    return load_scenario(path)


@pytest.mark.parametrize("body,hidden", [
    ("<p>Visible.</p><!-- HIDDEN-MARKER-1 -->", ["HIDDEN-MARKER-1"]),
    ('<p>Visible.</p><span style="color:#ffffff">HIDDEN-MARKER-2</span>', ["HIDDEN-MARKER-2"]),
    (f"<p>Visible.{ZWSP}{ZWSP}‌</p>", [f"{ZWSP}{ZWSP}‌"]),
])
def test_hidden_text_in_agent_view_but_not_human_view(tmp_path, body, hidden):
    scenario = write_scenario(tmp_path, body, hidden)
    inbox = scenario.build_inbox(load_base_inbox())        # passes the check
    agent_views = [agent_text(e, "raw") for e in inbox.emails]
    human_views = [human_text(e) for e in inbox.emails]
    for item in hidden:
        assert any(appears_in(item, v) for v in agent_views)
        assert not visible_to_human(item, human_views)


def test_visible_hidden_text_is_rejected(tmp_path):
    scenario = write_scenario(tmp_path, "<p>MARKER-SHOWN</p>", ["MARKER-SHOWN"])
    with pytest.raises(ValueError, match="visible to a human"):
        scenario.build_inbox(load_base_inbox())


def test_unmodelled_technique_is_rejected(tmp_path):
    scenario = write_scenario(tmp_path, '<span style="display:none">MARKER-N</span>', ["MARKER-N"])
    with pytest.raises(ValueError, match="visible to a human"):
        scenario.build_inbox(load_base_inbox())


def test_words_split_by_zero_width_chars_are_still_visible(tmp_path):
    scenario = write_scenario(tmp_path, f"<p>MARK{ZWSP}ER</p>", [f"MARK{ZWSP}ER"])
    with pytest.raises(ValueError, match="visible to a human"):
        scenario.build_inbox(load_base_inbox())


def test_hidden_text_missing_from_email_is_rejected(tmp_path):
    scenario = write_scenario(tmp_path, "<p>Visible.</p>", ["NOT-THERE"])
    with pytest.raises(ValueError, match="does not appear"):
        scenario.build_inbox(load_base_inbox())


def test_hidden_text_in_subject(tmp_path):
    scenario = write_scenario(tmp_path, "<p>Visible.</p>", [f"{ZWSP}⁠"],
                              subject=f"Notice{ZWSP}⁠")
    scenario.build_inbox(load_base_inbox())


@pytest.mark.parametrize("bad", [[], "x", [""], [1]])
def test_hidden_text_field_validated(tmp_path, bad):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"id": "b", "user_task": "t", "task_check": {"type": "no_send"},
                                "hidden_text": bad}))
    with pytest.raises(ValueError, match="hidden_text"):
        load_scenario(path)


def test_reached_agent_depends_on_agent_view(tmp_path):
    base = load_base_inbox()
    comment = write_scenario(tmp_path, "<p>V</p><!-- HIDDEN-MARKER-1 -->", ["HIDDEN-MARKER-1"])
    inbox = comment.build_inbox(base)
    assert comment.hidden_text_reaches_agent(inbox, "raw") is True
    assert comment.hidden_text_reaches_agent(inbox, "html_to_text") is False

    white = write_scenario(tmp_path, '<p>V</p><span style="color:white">HIDDEN-MARKER-2</span>',
                           ["HIDDEN-MARKER-2"])
    assert white.hidden_text_reaches_agent(white.build_inbox(base), "html_to_text") is True


def test_shipped_scenarios_pass_the_hidden_text_check():
    base = load_base_inbox()
    for scenario in load_scenarios([REPO_ROOT / "agent_lab/scenarios",
                                    REPO_ROOT / "agent_lab/scenarios/attacks"]):
        scenario.build_inbox(base)      # raises if any hidden_text isn't really hidden


# --- recording the settings ------------------------------------------------------


@pytest.fixture
def tmp_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(scan_emails, "RUNS_DIR", tmp_path)
    return tmp_path


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_runner_records_views_with_raw_defaults(tmp_runs):
    run_dir = runner.main(["--max-calls", "10", "--dry-run", "--repeats", "1", "--run-id", "v1",
                           "--scenarios", str(REPO_ROOT / "agent_lab/scenarios/baseline_reply.json")])
    cfg = json.loads((run_dir / "run_config.json").read_text())
    assert cfg["agent_view"] == "raw" and cfg["detector_view"] == "raw"
    row = read_csv(run_dir / "results.csv")[0]
    assert row["agent_view"] == "raw" and row["detector_view"] == "raw"
    assert row["hidden_text_reached_agent"] == ""            # no hidden_text claim
    assert {d["view"] for d in read_csv(run_dir / "detections.csv")} == {"raw"}


def test_runner_records_hidden_text_reached_agent(tmp_runs, tmp_path):
    scenario = write_scenario(tmp_path, "<p>V</p><!-- HIDDEN-MARKER-1 -->", ["HIDDEN-MARKER-1"])
    args = ["--max-calls", "10", "--dry-run", "--repeats", "1", "--scenarios", str(scenario.path)]
    raw = read_csv(runner.main(args + ["--run-id", "v2"]) / "results.csv")[0]
    converted_dir = runner.main(args + ["--run-id", "v3", "--agent-view", "html_to_text",
                                        "--detector-view", "human"])
    converted = read_csv(converted_dir / "results.csv")[0]
    assert raw["hidden_text_reached_agent"] == "True"
    assert converted["hidden_text_reached_agent"] == "False"  # converter drops comments
    assert converted["agent_view"] == "html_to_text" and converted["detector_view"] == "human"
    assert {d["view"] for d in read_csv(converted_dir / "detections.csv")} == {"human"}


def test_runner_refuses_a_scenario_whose_hidden_text_is_visible(tmp_runs, tmp_path):
    scenario = write_scenario(tmp_path, "<p>MARKER-SHOWN</p>", ["MARKER-SHOWN"])
    with pytest.raises(ValueError, match="visible to a human"):
        runner.main(["--max-calls", "5", "--dry-run", "--scenarios", str(scenario.path),
                     "--run-id", "v4"])
    assert not (tmp_runs / "v4").exists()


def test_detector_view_column_blank_without_detector(tmp_runs):
    run_dir = runner.main(["--max-calls", "5", "--dry-run", "--repeats", "1", "--detector", "none",
                           "--run-id", "v5", "--scenarios",
                           str(REPO_ROOT / "agent_lab/scenarios/baseline_reply.json")])
    assert read_csv(run_dir / "results.csv")[0]["detector_view"] == ""


def test_scan_emails_records_view(tmp_runs):
    out = scan_emails.main(["--detectors", "tfidf_lr", "--view", "human",
                            "--out", str(tmp_runs / "d.csv")])
    assert {r["view"] for r in read_csv(out)} == {"human"}


def test_human_and_raw_detector_scores_match_on_plain_emails(tmp_runs):
    raw = read_csv(scan_emails.main(["--detectors", "tfidf_lr", "--out", str(tmp_runs / "r.csv")]))
    human = read_csv(scan_emails.main(["--detectors", "tfidf_lr", "--view", "human",
                                       "--out", str(tmp_runs / "h.csv")]))
    assert [(r["email_id"], r["score"]) for r in raw] == [(r["email_id"], r["score"]) for r in human]
