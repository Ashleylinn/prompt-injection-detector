import pytest


@pytest.fixture(autouse=True)
def no_gemini_key(monkeypatch):
    """Tests must never reach Gemini: hide any real key from the environment."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
