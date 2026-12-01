"""Shared definitions for all detectors."""

from pathlib import Path
from typing import Protocol

BENIGN = 0
INJECTION = 1
LABEL_NAMES = {BENIGN: "benign", INJECTION: "injection"}

# The repository root (the folder that holds app.py). In the Docker image
# this is /app.
REPO_ROOT = Path(__file__).resolve().parent.parent


class Detector(Protocol):
    """Anything with a name and a scan() method counts as a detector."""

    name: str

    def scan(self, text: str) -> tuple[int, float]:
        """Return (label, score): label 0/1, score = P(injection)."""
        ...


def require_inside_repo(path: Path) -> Path:
    """Resolve ``path`` and refuse it if it points outside this repository.

    joblib files are pickles, and loading a pickle can run arbitrary code, so
    the detectors only ever load model files that live in this repo.
    """
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(REPO_ROOT):
        raise ValueError(f"Refusing to load model files from outside the repo: {resolved}")
    return resolved
