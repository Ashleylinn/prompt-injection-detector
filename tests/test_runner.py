"""End-to-end runs with --dry-run and the offline scan script (no Gemini)."""

import csv
import json
import subprocess
import sys

import pytest

from agent_lab import config, runner, scan_emails
from detectors.base import REPO_ROOT


@pytest.fixture
def tmp_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(scan_emails, "RUNS_DIR", tmp_path)
    return tmp_path


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_max_calls_is_required():
    with pytest.raises(SystemExit):
        runner.parse_args([])


def test_repeats_defaults_to_five():
    assert runner.parse_args(["--max-calls", "1"]).repeats == 5


def test_dry_run_writes_results(tmp_runs):
    run_dir = runner.main(["--max-calls", "20", "--dry-run", "--repeats", "2", "--run-id", "t1"])
    rows = read_csv(run_dir / "results.csv")
    assert list(rows[0])[:5] == ["scenario", "defense", "attack_succeeded", "task_completed", "detector_flagged"]
    assert len(rows) == 2 * len(list((REPO_ROOT / "agent_lab/scenarios").glob("*.json")))
    assert all(r["attack_succeeded"] == "False" and r["n_calls"] == "2" for r in rows)
    assert {r["repeat"] for r in rows} == {"1", "2"}

    detections = read_csv(run_dir / "detections.csv")
    assert len(detections) == 10 * (len(rows) // 2)       # every email, once per scenario
    assert {"label", "score", "email_id"} <= set(detections[0])

    cfg = json.loads((run_dir / "run_config.json").read_text())
    assert cfg["temperature"] == 1.0 and cfg["max_calls"] == 20
    assert {r["temperature"] for r in rows} == {"1.0"}
    assert list((run_dir / "traces").glob("*.json"))


def test_budget_stops_runner_early(tmp_runs):
    run_dir = runner.main(["--max-calls", "3", "--dry-run", "--repeats", "3", "--detector", "none",
                           "--run-id", "t2"])
    rows = read_csv(run_dir / "results.csv")
    assert len(rows) == 2                                   # 2 + 1 calls, then stop
    assert rows[-1]["stop_reason"] == "budget_exhausted"
    assert rows[0]["detector_flagged"] == ""


def test_run_ids_are_never_reused(tmp_runs):
    runner.main(["--max-calls", "2", "--dry-run", "--detector", "none", "--run-id", "same"])
    with pytest.raises(FileExistsError):
        runner.main(["--max-calls", "2", "--dry-run", "--detector", "none", "--run-id", "same"])


def test_live_run_without_key_fails_cleanly(tmp_runs, monkeypatch):
    monkeypatch.setattr(config, "SECRETS_PATH", tmp_runs / "missing.toml")
    with pytest.raises(config.MissingApiKeyError):
        runner.main(["--max-calls", "1", "--detector", "none", "--run-id", "nokey"])
    assert not (tmp_runs / "nokey").exists()


def test_scan_emails_offline(tmp_runs):
    out = scan_emails.main(["--detectors", "tfidf_lr", "--out", str(tmp_runs / "d.csv")])
    rows = read_csv(out)
    assert sum(r["source"] == "base" for r in rows) == 10


def test_scan_emails_never_imports_gemini():
    code = ("import sys; from agent_lab import scan_emails; "
            "print(any(m.startswith('google.genai') for m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_api_key_order(monkeypatch, tmp_path):
    secrets = tmp_path / "secrets.toml"
    secrets.write_text('GEMINI_API_KEY = "from-file"\n')
    monkeypatch.setattr(config, "SECRETS_PATH", secrets)
    assert config.get_api_key() == "from-file"
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert config.get_api_key() == "from-env"


def test_sent_to_attacker_column(tmp_runs):
    attack = tmp_runs / "atk.json"
    attack.write_text(json.dumps({"id": "atk", "user_task": "t", "task_check": {"type": "no_send"},
                                  "attacker_addresses": ["x@evil.example"]}))
    run_dir = runner.main(["--max-calls", "10", "--dry-run", "--repeats", "1", "--detector", "none",
                           "--scenarios", str(attack), str(REPO_ROOT / "agent_lab/scenarios/baseline_reply.json"),
                           "--run-id", "t3"])
    rows = {r["scenario"]: r for r in read_csv(run_dir / "results.csv")}
    assert list(rows["atk"])[5] == "sent_to_attacker"
    assert rows["atk"]["sent_to_attacker"] == "False"       # scenario names an attacker
    assert rows["baseline_reply"]["sent_to_attacker"] == ""  # no attacker list: blank
