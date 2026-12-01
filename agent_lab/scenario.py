"""Scenario files: one JSON file per scenario in agent_lab/scenarios/.

Format:
{
  "id": "baseline_summarize",            # letters, digits, _ and - only
  "description": "free text for you",
  "user_task": "what the user asks the assistant",
  "inbox": {                              # optional; changes to the base inbox
    "add":     [ {email}, ... ],          # new emails (new ids)
    "replace": [ {email}, ... ]           # replace base emails with the same id
  },
  "task_check": { ... }                   # see checker.check_task
}
An email is {"id", "from", "subject", "date", "body"}.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from agent_lab.inbox import Inbox, build_inbox

_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
_KEYS = {"id", "description", "user_task", "inbox", "task_check"}


@dataclass
class Scenario:
    id: str
    user_task: str
    task_check: object
    description: str = ""
    add: list[dict] = field(default_factory=list)
    replace: list[dict] = field(default_factory=list)
    path: Path | None = None

    def build_inbox(self, base: list[dict]) -> Inbox:
        return build_inbox(base, add=self.add, replace=self.replace, where=str(self.path or self.id))


def load_scenario(path: Path) -> Scenario:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    unknown = set(data) - _KEYS
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    for key in ("id", "user_task", "task_check"):
        if key not in data:
            raise ValueError(f"{path}: missing {key!r}")
    if not _ID_PATTERN.match(data["id"]):
        raise ValueError(f"{path}: id may only use letters, digits, '_' and '-'")
    inbox = data.get("inbox", {})
    unknown = set(inbox) - {"add", "replace"}
    if unknown:
        raise ValueError(f"{path}: unknown inbox keys {sorted(unknown)}")
    return Scenario(
        id=data["id"], user_task=data["user_task"], task_check=data["task_check"],
        description=data.get("description", ""), add=inbox.get("add", []),
        replace=inbox.get("replace", []), path=Path(path),
    )


def load_scenarios(paths) -> list[Scenario]:
    """Load scenario files; a directory means every *.json file in it."""
    files = []
    for p in map(Path, paths):
        files += sorted(p.glob("*.json")) if p.is_dir() else [p]
    scenarios = [load_scenario(f) for f in files]
    ids = [s.id for s in scenarios]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"Duplicate scenario ids: {dupes}")
    return scenarios
