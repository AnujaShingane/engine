import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True)
def _adaptive_questions_off_by_default(monkeypatch):
    """Existing tests exercise the KB question path and must never call a real model (a dev
    machine may have Ollama running). Adaptive-question tests switch it on explicitly."""
    from app.core.config import settings
    monkeypatch.setattr(settings, "dynamic_questions_enabled", False)
    monkeypatch.setattr(settings, "adaptive_llm_enabled", False)       # never call a real local model
    yield


@pytest.fixture(autouse=True)
def _semantic_matching_off_by_default():
    """The legacy suite is deterministic and must not load BGE-M3. Semantic tests enable it with an explicit embedder."""
    from app.engine import semantic_matcher
    semantic_matcher.configure(enabled=False)
    yield
    semantic_matcher.configure()
