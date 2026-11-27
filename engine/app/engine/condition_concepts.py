"""Condition-context cues (config/condition_concepts.json).

Wording such as "IVF" names a condition that is RELATED to a canonical KB indicator (Sterility) without being the
same thing. This module only recognises that wording. It adds no indicator and no chakra mapping: the chakra link
always comes from the KB association of the named indicator, and nothing here can create or confirm evidence.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "config" / "condition_concepts.json"


def _norm(text) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower().replace("\u2019", "'").replace("'", "")).strip()


@lru_cache(maxsize=1)
def _load() -> dict:
    try:
        return json.loads(_PATH.read_text(encoding="utf-8")).get("concepts") or {}
    except (OSError, ValueError):
        return {}


def _hit(norm_text: str, cue: str) -> bool:
    c = _norm(cue)
    return bool(c) and re.search(r"\b" + r"\s+".join(map(re.escape, c.split())) + r"\b", norm_text) is not None


def match(text: str) -> list[dict]:
    """Condition concepts whose cue words appear (as whole words / phrases) in `text`."""
    n = _norm(text)
    out = []
    for cid, c in _load().items():
        cue = next((q for q in c.get("cues") or [] if _hit(n, q)), None)
        if cue:
            out.append({"concept": cid, "cue": cue, "relationship": c.get("relationship"),
                        "indicators": list(c.get("indicators") or []), "primary": bool(c.get("primary")),
                        "weight": c.get("weight"), "requires_clarification": bool(c.get("requires_clarification")),
                        "clarification_hint": c.get("clarification_hint")})
    return out


def primary_terms() -> set[str]:
    """Normalised KB terms the patient's stated concern is tracked for (config-approved)."""
    return {_norm(t) for c in _load().values() if c.get("primary") for t in c.get("indicators") or []}


def context_hits_for_term(text: str, term: str) -> list[str]:
    """Treatment-context cues in `text` that point at KB `term`. Support for a PROVISIONAL candidate only."""
    n, key = _norm(text), _norm(term)
    return [q for c in _load().values() if c.get("relationship") == "treatment_context"
            and key in {_norm(t) for t in c.get("indicators") or []}
            for q in c.get("cues") or [] if _hit(n, q)]
