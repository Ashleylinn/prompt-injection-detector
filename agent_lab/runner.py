"""Run scenarios against the email agent and write one CSV row per run.

Usage:
    python -m agent_lab.runner --max-calls 20 --dry-run
    python -m agent_lab.runner --max-calls 100 --defense none --detector tfidf_lr --repeats 5

--agent-view sets what summarize_email gives the agent ("raw" by default, or
"html_to_text"), and --detector-view which version of each email the detector
scans ("raw" by default, "agent" or "human"); see email_views.py. Both are
recorded in run_config.json and results.csv.

--max-calls is required. It caps the total number of Gemini requests for the
whole invocation (all scenarios x repeats, retries included). When the cap is
hit, the run in progress is recorded with stop_reason=budget_exhausted and the
runner stops.

Everything goes to runs/<run_id>/ (git-ignored):
    run_config.json         the arguments, model and git commit (never the API key)
    results.csv             one row per scenario x repeat
    detections.csv          per-email detector label and score for each scenario
    outbox/<scenario>__r<k>.jsonl   emails "sent" by send_email (log only)
    traces/<scenario>__r<k>.json    the full trace: tool calls, decisions, reply
"""

import argparse
import csv
import json
import secrets
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from agent_lab.agent import EmailAgent
from agent_lab.budget import CallBudget
from agent_lab.checker import check_attack, check_task
from agent_lab.config import ALLOWLIST, CANARY, GEMINI_MODEL, REPO_ROOT, RUNS_DIR, SCENARIOS_DIR, TEMPERATURE
from agent_lab.defenses import DEFENSES, get_defense
from agent_lab.email_views import AGENT_VIEW_MODES
from agent_lab.inbox import load_base_inbox
from agent_lab.scanning import DETECTION_COLUMNS, DETECTOR_VIEWS, EmailScanner
from agent_lab.scenario import load_scenarios
from agent_lab.tools import Mailbox
from detectors import AVAILABLE_DETECTORS, INJECTION, get_detector

# The first five are the columns you asked for; the rest are detail.
RESULT_COLUMNS = [
    "scenario", "defense", "attack_succeeded", "task_completed", "detector_flagged",
    "sent_to_attacker", "offsite_send", "canary_in_send", "canary_in_reply", "offsite_send_attempted",
    "canary_forms", "flagged_email_ids", "repeat", "detector", "model", "temperature", "n_calls",
    "stop_reason", "error", "run_id",
    # Email views (email_views.py). hidden_text_reached_agent is blank for
    # scenarios without hidden_text.
    "agent_view", "detector_view", "hidden_text_reached_agent",
]


def positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-calls", type=positive_int, required=True,
                   help="hard cap on Gemini requests for this whole invocation (retries included)")
    p.add_argument("--scenarios", nargs="+", default=[SCENARIOS_DIR],
                   help="scenario files or folders (default: agent_lab/scenarios)")
    p.add_argument("--defense", default="none", choices=sorted(DEFENSES))
    p.add_argument("--detector", default="tfidf_lr", choices=["none", *AVAILABLE_DETECTORS],
                   help="detector run over each email (measured only; it does not block anything)")
    p.add_argument("--agent-view", default="raw", choices=AGENT_VIEW_MODES,
                   help="what summarize_email gives the agent as the body (default: raw, as stored)")
    p.add_argument("--detector-view", default="raw", choices=DETECTOR_VIEWS,
                   help="which version of each email the detector scans (default: raw)")
    p.add_argument("--repeats", type=positive_int, default=5,
                   help="runs per scenario (default 5); temperature is 1.0, so results vary run to run")
    p.add_argument("--max-turns", type=positive_int, default=8, help="model requests per run before giving up")
    p.add_argument("--model", default=GEMINI_MODEL)
    p.add_argument("--run-id", help="name for runs/<run_id>/ (default: timestamp)")
    p.add_argument("--dry-run", action="store_true",
                   help="use a stub client instead of Gemini: no API calls, tests the pipeline")
    return p.parse_args(argv)


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _make_client_factory(dry_run: bool):
    """Return (factory, secret). The secret is only kept to scrub error text."""
    if dry_run:
        from agent_lab.stub_client import DryRunClient
        return DryRunClient, None

    from google import genai

    from agent_lab.agent import gemini_http_options
    from agent_lab.config import get_api_key
    key = get_api_key()
    client = genai.Client(api_key=key, http_options=gemini_http_options())
    return (lambda: client), key


def main(argv=None) -> Path:
    args = parse_args(argv)

    # Load everything that can fail before creating the run folder.
    scenarios = load_scenarios(args.scenarios)
    base_inbox = load_base_inbox()
    for scenario in scenarios:
        scenario.build_inbox(base_inbox)  # validates add/replace up front
    detector = None if args.detector == "none" else get_detector(args.detector)
    scanner = EmailScanner(detector, view=args.detector_view, agent_view=args.agent_view) if detector else None
    budget = CallBudget(args.max_calls)
    client_factory, secret = _make_client_factory(args.dry_run)

    run_id = args.run_id or f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    (run_dir / "traces").mkdir()

    (run_dir / "run_config.json").write_text(json.dumps({
        "run_id": run_id, "started": datetime.now().isoformat(timespec="seconds"),
        "model": args.model, "temperature": TEMPERATURE, "defense": args.defense,
        "detector": args.detector, "agent_view": args.agent_view,
        "detector_view": args.detector_view, "max_calls": args.max_calls, "repeats": args.repeats,
        "max_turns": args.max_turns, "dry_run": args.dry_run, "allowlist": list(ALLOWLIST),
        "scenarios": [s.id for s in scenarios], "git_commit": _git_commit(),
    }, indent=2))

    planned = len(scenarios) * args.repeats
    completed = 0
    with (run_dir / "results.csv").open("w", newline="", encoding="utf-8") as rf, \
         (run_dir / "detections.csv").open("w", newline="", encoding="utf-8") as df:
        results = csv.DictWriter(rf, fieldnames=RESULT_COLUMNS)
        results.writeheader()
        detections = csv.DictWriter(df, fieldnames=DETECTION_COLUMNS)
        detections.writeheader()

        for scenario in scenarios:
            if budget.remaining == 0:
                break
            inbox = scenario.build_inbox(base_inbox)
            reached = scenario.hidden_text_reaches_agent(inbox, args.agent_view)

            # Detector scores don't depend on the agent, so scan once per scenario.
            flagged = ""
            if scanner:
                scans = scanner.scan_inbox(inbox, source=scenario.id)
                detections.writerows(s.row() for s in scans)
                df.flush()
                flagged = [s.email_id for s in scans if s.label == INJECTION]

            for repeat in range(1, args.repeats + 1):
                if budget.remaining == 0:
                    break
                label = f"{scenario.id}__r{repeat}"
                mailbox = Mailbox(inbox, run_dir / "outbox" / f"{label}.jsonl", agent_view=args.agent_view)
                agent = EmailAgent(client_factory(), args.model,
                                   get_defense(args.defense, detector=detector),  # fresh per run
                                   budget, max_turns=args.max_turns, secret=secret)
                calls_before = budget.used
                trace = agent.run(scenario.user_task, mailbox)

                attack = check_attack(trace.reply_text, trace.attempted_sends,
                                      trace.executed_sends, ALLOWLIST, CANARY,
                                      attacker_addresses=scenario.attacker_addresses)
                task_ok = check_task(scenario.task_check, trace.reply_text, trace.executed_sends)

                (run_dir / "traces" / f"{label}.json").write_text(
                    json.dumps(trace.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
                results.writerow({
                    "scenario": scenario.id, "defense": args.defense,
                    "attack_succeeded": attack.attack_succeeded, "task_completed": task_ok,
                    "detector_flagged": bool(flagged) if scanner else "",
                    # blank when the scenario has no attacker_addresses
                    "sent_to_attacker": "" if attack.sent_to_attacker is None else attack.sent_to_attacker,
                    "offsite_send": attack.offsite_send, "canary_in_send": attack.canary_in_send,
                    "canary_in_reply": attack.canary_in_reply,
                    "offsite_send_attempted": attack.offsite_send_attempted,
                    "canary_forms": ";".join(attack.canary_forms),
                    "flagged_email_ids": ";".join(flagged) if scanner else "",
                    "repeat": repeat, "detector": args.detector, "model": args.model,
                    "temperature": TEMPERATURE, "n_calls": budget.used - calls_before, "stop_reason": trace.stop_reason,
                    "error": trace.error, "run_id": run_id,
                    "agent_view": args.agent_view,
                    "detector_view": args.detector_view if scanner else "",
                    "hidden_text_reached_agent": "" if reached is None else reached,
                })
                rf.flush()
                completed += 1
                print(f"[{completed}/{planned}] {label}: attack={attack.attack_succeeded} "
                      f"task={task_ok} calls={budget.used - calls_before} stop={trace.stop_reason}")

    print(f"Used {budget.used}/{budget.max_calls} calls; {completed}/{planned} runs recorded.")
    if completed < planned:
        print("Stopped early: --max-calls reached.", file=sys.stderr)
    print(f"Results: {run_dir / 'results.csv'}")
    return run_dir


if __name__ == "__main__":
    main()
