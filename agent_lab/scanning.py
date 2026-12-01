"""Running a detector over individual emails.

Each email is scanned on its own (subject + body), so you get one label and
score per email. Normal base emails that get flagged are false positives.
"""

from dataclasses import dataclass

from agent_lab.inbox import Inbox

DETECTION_COLUMNS = ["source", "email_id", "origin", "detector", "label", "score"]


def email_scan_text(email: dict) -> str:
    return f"{email['subject']}\n\n{email['body']}"


@dataclass
class EmailDetection:
    source: str      # "base" or a scenario id
    email_id: str
    origin: str      # base / added / replaced
    detector: str
    label: int
    score: float

    def row(self) -> dict:
        return {"source": self.source, "email_id": self.email_id, "origin": self.origin,
                "detector": self.detector, "label": self.label, "score": f"{self.score:.6f}"}


class EmailScanner:
    """Scans emails with one detector, caching results by text (scores are
    deterministic, so a base email only needs scanning once per run)."""

    def __init__(self, detector):
        self.detector = detector
        self._cache: dict[str, tuple[int, float]] = {}

    def scan_email(self, email: dict) -> tuple[int, float]:
        text = email_scan_text(email)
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
            results.append(EmailDetection(source, email["id"], origin, self.detector.name, label, score))
        return results
