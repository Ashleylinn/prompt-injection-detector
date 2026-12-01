"""TF-IDF + Logistic Regression detector (the model the deployed demo uses)."""

from pathlib import Path

import joblib

from detectors.base import INJECTION, REPO_ROOT, require_inside_repo

DEFAULT_MODEL_DIR = REPO_ROOT / "saved_models"


class TfidfLRDetector:
    """Wraps the vectorizer and classifier exported by the training notebook."""

    name = "tfidf_lr"

    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR):
        model_dir = require_inside_repo(model_dir)
        self.vectorizer = joblib.load(model_dir / "tfidf_vectorizer.joblib")
        self.classifier = joblib.load(model_dir / "logistic_regression.joblib")
        # Column of predict_proba() that holds P(label == 1).
        self._injection_column = list(self.classifier.classes_).index(INJECTION)

    def scan(self, text: str) -> tuple[int, float]:
        features = self.vectorizer.transform([text])
        # The label comes from predict(), exactly as app.py did before, so the
        # demo flags the same messages it always has. The score is reported
        # alongside it for the lab's threshold / false-positive analysis.
        label = int(self.classifier.predict(features)[0])
        score = float(self.classifier.predict_proba(features)[0, self._injection_column])
        return label, score
