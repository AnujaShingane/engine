"""Prompt + output schema for the AI reasoning lane (app/engine/llm_reasoning.py).

The local model reads the whole session transcript (the patient's own answers) together with the KB
chakra descriptions and the KB prose documents, and proposes which chakras the patient's words indicate
- from its own chakra knowledge too, not only from the structured KB table. Every proposal must quote
the patient's sentences verbatim; the engine verifies every quote (and every KB text citation) before
anything reaches the report, and labels the result "AI reasoning", separate from the KB lane.
"""
from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CHAKRA = Literal["Root Chakra", "Sacral Chakra", "Solar Plexus Chakra", "Heart Chakra", "Throat Chakra",
                 "Third Eye Chakra", "Crown Chakra"]
DIRECTION = Literal["Deficient", "Excess", "Unclear"]
INTENSITY = Literal["Mild", "Moderate", "Severe"]


class ReasonedSign(BaseModel):
    model_config = ConfigDict(extra="ignore")
    sign: str = Field(default="", max_length=80)                  # short name in everyday words: "cold hands"
    patient_quote: str = Field(default="", max_length=300)        # copied verbatim from the transcript
    life_area: str | None = Field(default=None, max_length=40)    # one of the nine assessment areas


class ReasonedChakra(BaseModel):
    model_config = ConfigDict(extra="ignore")
    chakra: CHAKRA
    direction: DIRECTION = "Unclear"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    reason: str = Field(default="", max_length=500)
    signs: list[ReasonedSign] = Field(default_factory=list, max_length=8)
    kb_text_support: list[str] = Field(default_factory=list, max_length=6)   # phrases copied from the KB text
    intensity: INTENSITY | None = None                            # only when the patient stated how strong
    intensity_quote: str | None = Field(default=None, max_length=300)


class NotIndicated(BaseModel):
    model_config = ConfigDict(extra="ignore")
    chakra: CHAKRA
    reason: str = Field(default="", max_length=300)


class ChakraReasoning(BaseModel):
    model_config = ConfigDict(extra="ignore")
    chakras: list[ReasonedChakra] = Field(default_factory=list, max_length=7)
    not_indicated: list[NotIndicated] = Field(default_factory=list, max_length=7)
    notes: str | None = Field(default=None, max_length=400)


_SYSTEM = """
You are the reasoning assistant of a music-therapy wellbeing assessment that uses the seven-chakra
framework. A deterministic engine has already matched the patient's words against the structured
knowledge-base table ("kb_table_findings"). Your job is the SECOND opinion: read the patient's own words
in "transcript" and say which chakras they indicate, using your own knowledge of the chakra framework AND
the "knowledge_base_text" excerpts. You may name a chakra even when the structured table has no entry
for the patient's words (for example cold hands, dizziness on standing and skipped meals pointing to the
Root chakra), and you may agree with a chakra the table already found.

Rules (the engine checks every one of them and drops anything that breaks them):
1. For every chakra, list "signs": each sign has a short everyday name and "patient_quote", a sentence or
   phrase COPIED EXACTLY from the transcript answers (never from the questions, never paraphrased, never
   invented). Use a DIFFERENT patient sentence for each sign. One chakra needs at least two different
   sentences to count as an imbalance; one sentence is only a minor sign.
2. A sentence in which the patient DENIES something ("I don't feel anxious", "no, not really") is never a
   sign. Something with an ordinary cause (tired after sport) is not a sign.
3. "direction": Deficient (too little: fatigue, cold, withdrawal, insecurity), Excess (too much: anger,
   overworking, racing thoughts) or Unclear.
4. "kb_text_support": phrases copied exactly from "knowledge_base_text" of THAT chakra that match the
   patient's signs (for example "Cold extremities"). Leave it empty if nothing matches.
5. "intensity" only when the patient said how strong or how often it is ("very", "all the time", "mild");
   put that sentence in "intensity_quote". Otherwise null.
6. "life_area": the assessment area where this sign belongs, one of "life_areas".
7. "confidence" 0-1: how strongly the patient's words (not the form) indicate the chakra.
8. List chakras you considered and rejected in "not_indicated" with a short reason. Never diagnose a
   medical condition. Return ONLY the JSON object.
""".strip()


def build_reasoning_messages(context: dict) -> list[dict]:
    example_ctx = {
        "patient": {"age": 30, "occupation": "Teacher"},
        "transcript": [
            {"q": "How have things been lately?",
             "a": "I get very angry over small things at home. I also snap at my students and feel I have no patience."},
            {"q": "At work, how is your workload?",
             "a": "I work twelve hours most days and cannot stop; I feel I must control everything."}],
        "kb_table_findings": [{"chakra": "Solar Plexus Chakra", "indicators": ["Anger"]}],
        "knowledge_base_text": {"Solar Plexus Chakra": ["Anger", "Controlling behaviour", "Overworking"]},
        "life_areas": ["Family", "Profession", "Lifestyle"],
    }
    example_out = {
        "chakras": [{"chakra": "Solar Plexus Chakra", "direction": "Excess", "confidence": 0.85,
                     "reason": "Anger, impatience, overworking and a need to control everything indicate an excessive solar plexus.",
                     "signs": [{"sign": "anger", "patient_quote": "I get very angry over small things at home.", "life_area": "Family"},
                               {"sign": "overworking", "patient_quote": "I work twelve hours most days and cannot stop; I feel I must control everything.",
                                "life_area": "Profession"}],
                     "kb_text_support": ["Anger", "Overworking", "Controlling behaviour"],
                     "intensity": "Severe", "intensity_quote": "I get very angry over small things at home."}],
        "not_indicated": [{"chakra": "Heart Chakra", "reason": "No grief, loneliness or relationship withdrawal in the patient's words."}],
        "notes": None,
    }
    return [{"role": "system", "content": _SYSTEM},
            {"role": "user", "content": "CONTEXT:\n" + json.dumps(example_ctx, ensure_ascii=False)},
            {"role": "assistant", "content": json.dumps(example_out, ensure_ascii=False)},
            {"role": "user", "content": "CONTEXT:\n" + json.dumps(context, ensure_ascii=False)}]
