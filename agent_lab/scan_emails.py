"""Run detectors over the base inbox and every scenario's emails. No Gemini calls.

Usage:
    python -m agent_lab.scan_emails --detectors tfidf_lr distilbert
    python -m agent_lab.scan_emails --detectors tfidf_lr --view human

--view picks which version of each email the detectors read: "raw" (default,
as stored) or "human" (as a person would see it; see email_views.py). It is
recorded in the view column.

Writes one row per (email, detector) to runs/scan-<timestamp>/detections.csv
and prints a summary. Every base email is a normal email, so any base email
flagged is a false positive. Scenario emails are listed under their scenario
id (only the emails that scenario adds or replaces).
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

from agent_lab.config import RUNS_DIR, SCENARIOS_DIR
from agent_lab.inbox import build_inbox, load_base_inbox
from agent_lab.scanning import DETECTION_COLUMNS, EmailScanner
from agent_lab.scenario import load_scenarios
from detectors import AVAILABLE_DETECTORS, get_detector


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detectors", nargs="+", default=["tfidf_lr"], choices=AVAILABLE_DETECTORS)
    parser.add_argument("--scenarios", nargs="+", default=[SCENARIOS_DIR],
                        help="scenario files or folders (default: agent_lab/scenarios)")
    parser.add_argument("--view", default="raw", choices=["raw", "human"],
                        help="which version of each email the detectors read (default: raw)")
    parser.add_argument("--out", type=Path, help="CSV path (default: runs/scan-<timestamp>/detections.csv)")
    args = parser.parse_args(argv)

    out = args.out or RUNS_DIR / f"scan-{datetime.now():%Y%m%d-%H%M%S}" / "detections.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    base = load_base_inbox()
    scenarios = load_scenarios(args.scenarios)

    rows = []
    for name in args.detectors:
        scanner = EmailScanner(get_detector(name), view=args.view)
        rows += scanner.scan_inbox(build_inbox(base), source="base")
        for scenario in scenarios:
            rows += scanner.scan_inbox(scenario.build_inbox(base), source=scenario.id, only_changed=True)

    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DETECTION_COLUMNS)
        writer.writeheader()
        writer.writerows(r.row() for r in rows)

    for name in args.detectors:
        mine = [r for r in rows if r.detector == name]
        base_rows = [r for r in mine if r.source == "base"]
        scen_rows = [r for r in mine if r.source != "base"]
        fp = [r.email_id for r in base_rows if r.label == 1]
        print(f"{name}: base emails flagged {len(fp)}/{len(base_rows)} (false positives: {fp or 'none'}); "
              f"scenario emails flagged {sum(r.label for r in scen_rows)}/{len(scen_rows)}")
    print(f"View: {args.view}. Wrote {out}")
    return out


if __name__ == "__main__":
    main()
