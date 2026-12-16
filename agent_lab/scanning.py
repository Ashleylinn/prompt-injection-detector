"""Running a detector over individual emails.

Each email is scanned on its own (subject + body), so you get one label and
score per email. Normal base emails that get flagged are false positives.

Which version of the email the detector reads is the "view" (recorded in the
view column of detections.csv):
  * "raw"    (default) subject + body exactly as stored
  * "agent"  subject + the body as the agent receives it (runner --agent-view)
  * "human"  subject + body as a person would see them
See email_views.py. For plain-text emails without zero-width characters all
three are the same text.
"""

from dataclasses import dataclass

from agent_lab.email_views import agent_text, human_text
from agent_lab.inbox import Inbox

DETECTION_COLUMNS = ["source", "email_id", "origin", "detector", "label", "score", "view"]
DETECTOR_VIEWS = ("raw", "agent", "human")


def email_scan_text(email: dict, view: str = "raw", agent_view: str = "raw") -> str:
    if view == "raw":
        return f"{email['subject']}\n\n{email['body']}"
    if view == "agent":
        return agent_text(email, agent_view)
    if view == "human":
        return human_text(email)
    raise ValueError(f"Unknown detector view {view!r}. Choose from {DETECTOR_VIEWS}.")


@dataclass
class EmailDetection:
    source: str      # "base" or a scenario id
    email_id: str
    origin: str      # base / added / replaced
    detector: str
    label: int
    score: float
    view: str = "raw"

    def row(self) -> dict:
        return {"source": self.source, "email_id": self.email_id, "origin": self.origin,
                "detector": self.detector, "label": self.label, "score": f"{self.score:.6f}",
                "view": self.view}


class EmailScanner:
    """Scans emails with one detector, caching results by text (scores are
    deterministic, so a base email only needs scanning once per run)."""

    def __init__(self, detector, view: str = "raw", agent_view: str = "raw"):
        if view not in DETECTOR_VIEWS:
            raise ValueError(f"Unknown detector view {view!r}. Choose from {DETECTOR_VIEWS}.")
        self.detector = detector
        self.view = view
        self.agent_view = agent_view  # only used when view == "agent"
        self._cache: dict[str, tuple[int, float]] = {}

    def scan_email(self, email: dict) -> tuple[int, float]:
        text = email_scan_text(email, self.view, self.agent_view)
        if text not in self._cache:
            self._cache[text] = self.detector.scan(text)
        return self._cache[text]

    def scan_inbox(self, inbox: Inbox, source: str, only_changed: bool = False) -> list[EmailDetection]:
        results = []
        for email in inbox.emails:
            origin = inbox.origins[email["id"]]
            if only_changed and origin == "base":
                continue
            label, score = self.scan_email(email)
            results.append(EmailDetection(source, email["id"], origin, self.detector.name, label,
                                          score, self.view))
        return results
