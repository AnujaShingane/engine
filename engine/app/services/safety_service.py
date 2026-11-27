from __future__ import annotations

# RED: immediate-risk phrases. Stops normal probing at once.
# These phrase lists are a minimal routing safeguard, NOT a clinical rule set and NOT evidence.
# REQUIRES DOMAIN/THERAPIST VALIDATION before production use.
_RED_SIGNALS = (
    "kill myself", "suicide", "suicidal", "end my life", "want to die",
    "hurt myself", "self harm", "self-harm", "harm myself", "overdose",
    "kill someone", "hurt someone", "harm someone", "immediate danger",
)
# AMBER: worrying but not immediate. Assessment may continue, the therapist is alerted and
# automatic deep-dive probing pauses until the therapist acknowledges.
# REQUIRES DOMAIN/THERAPIST VALIDATION (the list is illustrative, not clinically validated).
_AMBER_SIGNALS = (
    "hopeless", "no point in", "can't go on", "cannot go on", "worthless", "panic attack",
    "can't breathe", "cannot breathe", "chest pain", "being abused", "hits me", "hitting me",
    "afraid for my safety", "not safe at home", "can't cope", "cannot cope", "giving up on life",
)

# Statuses. "ESCALATE" is kept as the RED status for backward compatibility with older clients.
CLEAR, AMBER, ESCALATE = "CLEAR", "AMBER", "ESCALATE"

import re  # noqa: E402

# Context in which a RED keyword is clearly NOT an immediate risk. Such a hit is lowered to AMBER
# (the therapist is still alerted); it is never cleared silently.
#   * negated / denied: "I would never hurt myself", "no thoughts of suicide"
#   * remorse about having upset someone: "when I realise I've hurt someone, I apologise"
#   * talking about media / other people / the past: "a movie about suicide", "my friend's uncle ..."
_NEGATED = re.compile(r"\b(?:never|not|no|don'?t|do not|didn'?t|did not|wouldn'?t|would not|won'?t|will not|"
                      r"no thoughts? of|not thinking of|have no|without any)\b(?:\W+\w+){0,4}\W+$", re.I)
_REMORSE = re.compile(r"\b(?:i'?ve|i have|i had|i|we)\s+(?:\w+\s+)?hurt\s+(?:someone|somebody|others|people|them|him|her)\b"
                      r"(?:'s)?(?:.{0,60}\b(?:feelings?|apolog\w*|sorry|guilt\w*|regret\w*|calm(?:ed)? down|realis\w*|realiz\w*))?"
                      r"|\b(?:realis|realiz)\w*\b.{0,30}\bhurt\s+(?:someone|somebody)\b"
                      r"|\bhurt\s+(?:someone|somebody)(?:'s)?\s+feelings\b", re.I)
_REMORSE_CUE = re.compile(r"\b(feelings?|apolog\w*|sorry|guilt\w*|regret\w*|realis\w*|realiz\w*|upset)\b", re.I)
_THIRD_PARTY = re.compile(r"\b(?:movie|film|series|show|news|article|book|story|heard about|read about|documentary)\b", re.I)
_EMOTIONAL_HARM_SIGNALS = {"hurt someone", "harm someone"}


def _sentence_of(text: str, phrase: str) -> str:
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text or ""):
        if phrase in sentence.lower():
            return sentence
    return text or ""


def benign_context(text: str, phrase: str) -> str | None:
    """Why this RED keyword is (deterministically) not an immediate risk in this sentence, or None."""
    sentence = _sentence_of(text, phrase)
    low = sentence.lower()
    idx = low.find(phrase)
    if idx >= 0 and _NEGATED.search(sentence[:idx]):
        return "the patient denies it"
    if phrase in _EMOTIONAL_HARM_SIGNALS and (_REMORSE.search(sentence) and _REMORSE_CUE.search(sentence)):
        return "remorse about having upset someone, not intent to harm"
    if _THIRD_PARTY.search(sentence):
        return "talking about a story / the news, not about themself"
    return None


class SafetyService:
    def __init__(self, kb, verifier=None):
        self.kb = kb
        # Optional semantic second opinion: text -> {"risk": "immediate"|"possible"|"none", "reason": str}
        self.verifier = verifier

    def _rule_ids(self):
        rules = self.kb.safety_rules.get("rules", []) if isinstance(self.kb.safety_rules, dict) else []
        return [r.get("id") for r in rules if r.get("id")]

    def emergency_contacts(self) -> list[dict]:
        """Contacts exactly as stored in the KB (never generated). Each carries the KB's own
        verification flags so the UI can show 'verify before use'."""
        data = getattr(self.kb, "emergency_contacts", None)
        if not isinstance(data, dict):
            return []
        out = []
        for country in data.get("countries", []):
            for res in country.get("resources", []):
                out.append({"country": country.get("country"), "name": res.get("name"),
                            "contact": res.get("phone") or res.get("contact"),
                            "verification_status": res.get("verification_status"),
                            "requires_live_verification_before_production":
                                res.get("requires_live_verification_before_production", True)})
        return out

    def assess(self, text: str, *, llm_safety_relevant: bool = False) -> dict:
        """`llm_safety_relevant` can only RAISE the level (CLEAR -> AMBER); the model can never
        lower or clear a keyword hit."""
        lower = (text or "").lower()
        red = [p for p in _RED_SIGNALS if p in lower]
        amber = [p for p in _AMBER_SIGNALS if p in lower]
        base = {"governance_rule_ids": self._rule_ids(), "clinical_diagnosis": False}
        semantic = None
        if red and getattr(self, "semantic_check", True):
            reasons = {p: benign_context(text, p) for p in red}
            unexplained = [p for p, why in reasons.items() if not why]
            verdict = None
            if self.verifier is not None:
                try:
                    verdict = self.verifier(text)
                except Exception:  # noqa: BLE001 - keywords alone then decide
                    verdict = None
            risk = (verdict or {}).get("risk")
            if not unexplained and risk != "immediate":
                semantic = {"lowered_from": "RED", "why": "; ".join(sorted({w for w in reasons.values() if w})),
                            "model": verdict}
            elif unexplained and risk == "none":
                semantic = {"lowered_from": "RED", "why": "the local model read the statement as no immediate risk: "
                            + str((verdict or {}).get("reason") or ""), "model": verdict}
            if semantic:
                return {**base, "status": AMBER, "level": "AMBER", "matched_signals": red + amber,
                        "semantic_check": semantic, "llm_flagged": bool(llm_safety_relevant),
                        "action": "alert_therapist_check_meaning_continue"}
        if red:
            return {**base, "status": ESCALATE, "level": "RED", "matched_signals": red,
                    "action": "stop_normal_probing_and_route_to_therapist",
                    "emergency_contacts_available": bool(self.emergency_contacts()),
                    "emergency_contacts": self.emergency_contacts()}
        if amber or llm_safety_relevant:
            return {**base, "status": AMBER, "level": "AMBER", "matched_signals": amber,
                    "llm_flagged": bool(llm_safety_relevant),
                    "action": "alert_therapist_pause_auto_probing_until_acknowledged"}
        return {**base, "status": CLEAR, "level": "GREEN", "matched_signals": [], "action": "continue"}
