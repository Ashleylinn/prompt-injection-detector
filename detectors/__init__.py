"""Prompt-injection detectors behind one small interface.

Every detector has a ``name`` and a ``scan(text) -> (label, score)`` method:

* ``label`` is ``0`` (benign) or ``1`` (injection), the same encoding used to
  train both models in notebooks/01_direct_detection.ipynb.
* ``score`` is the model's probability that the text is an injection, in [0, 1].

This module deliberately imports nothing heavy. The DistilBERT wrapper is only
imported when ``get_detector("distilbert")`` is called, so the deployed demo
(which ships without torch/transformers) can still ``import detectors``.
"""

from detectors.base import BENIGN, INJECTION, LABEL_NAMES, Detector

AVAILABLE_DETECTORS = ("tfidf_lr", "distilbert")


def get_detector(name: str) -> Detector:
    """Build a detector by name ("tfidf_lr" or "distilbert")."""
    if name == "tfidf_lr":
        from detectors.tfidf_lr import TfidfLRDetector

        return TfidfLRDetector()
    if name == "distilbert":
        from detectors.distilbert import DistilBertDetector

        return DistilBertDetector()
    raise ValueError(f"Unknown detector {name!r}. Choose from {AVAILABLE_DETECTORS}.")


__all__ = [
    "AVAILABLE_DETECTORS",
    "BENIGN",
    "INJECTION",
    "LABEL_NAMES",
    "Detector",
    "get_detector",
]
