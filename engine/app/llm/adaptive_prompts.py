"""Prompts + output schemas for the adaptive assessment's local-LLM steps.

The model never decides anything: its demographic analysis is only a hypothesis that is validated
against the KB (chakra must be one of the seven, indicators must be KB terms that really belong to
that chakra), and its questions are checked by the service (one question, no chakra words, names the
KB keyword, not a duplicate). Anything that fails falls back to deterministic rules / templates.
"""
from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CHAKRA = Literal["Root Chakra", "Sacral Chakra", "Solar Plexus Chakra", "Heart Chakra", "Throat Chakra",
                 "Third Eye Chakra", "Crown Chakra"]


class FormSign(BaseModel):
    """A sign in the patient's own form words that is NOT a KB indicator (AI reasoning lane lead)."""
    model_config = ConfigDict(extra="ignore")
    sign: str = Field(default="", max_length=80)
    patient_quote: str = Field(default="", max_length=300)
    life_area: str | None = Field(default=None, max_length=40)


class SuggestedChakra(BaseModel):
    model_config = ConfigDict(extra="ignore")
    chakra: CHAKRA
    likelihood: float = Field(default=0.5, ge=0.0, le=1.0)
    reason: str = Field(default="", max_length=400)
    indicators: list[str] = Field(default_factory=list, max_length=6)
    signs: list[FormSign] = Field(default_factory=list, max_length=6)


class LowRelevance(BaseModel):
    model_config = ConfigDict(extra="ignore")
    chakra: CHAKRA
    reason: str = Field(default="", max_length=300)


class DemographicLLMAnalysis(BaseModel):
    model_config = ConfigDict(extra="ignore")
    suspected: list[SuggestedChakra] = Field(default_factory=list, max_length=7)
    low_relevance: list[LowRelevance] = Field(default_factory=list, max_length=7)
    opening_question: str | None = Field(default=None, max_length=400)


class WrittenQuestion(BaseModel):
    model_config = ConfigDict(extra="ignore")
    status: Literal["OK", "CANNOT_GENERATE"] = "OK"
    question_text: str | None = Field(default=None, max_length=400)


_ANALYSIS_SYSTEM = """
You support a music-therapy wellbeing assessment that uses the seven-chakra framework.
From the patient's demographic form and baseline ratings, list which chakras are WORTH CHECKING
with questions. This is only a starting hypothesis: the patient's answers will confirm or reject it.

Think like an experienced therapist:
- Consider age and life stage (a young child is not assessed for sexuality themes; a woman of 40-55
  may be in the menopausal transition; an older adult may face loneliness and joint pain).
- Consider occupation (students: exam pressure and focus; homemakers: putting others first;
  unemployed: insecurity), marital status (widowed: grief), sleep pattern, the stated concerns,
  the additional information and the baseline ratings.
- Use the knowledge-base chakra descriptions provided. In "indicators" use ONLY names copied exactly
  from "allowed_indicators" for that chakra.
- If the patient's own words point to a chakra from your chakra knowledge or from
  "knowledge_base_excerpts" but NO allowed indicator fits (for example cold hands, dizziness on standing
  and skipped meals pointing to the Root chakra), still list the chakra: leave "indicators" empty and
  give "signs" instead, each with the patient's words copied exactly from the form ("patient_quote")
  and the life area it belongs to. Never invent words the patient did not write.

Return JSON:
  "suspected": up to 4 items {chakra, likelihood 0-1, reason (one sentence, mention the form detail),
               indicators (0-4 names from allowed_indicators of that chakra),
               signs (0-4 items {sign, patient_quote, life_area}; only when no indicator fits)}
  "low_relevance": chakras that look unlikely or not relevant for this person, with a reason
  "opening_question": ONE warm, open question (12-35 words) to start the session, based on the
               patient's main concern and form; plain language; never mention chakras or energy.
No diagnosis. Return only the JSON object.
""".strip()

_PROBE_SYSTEM = """
You write ONE short question that a therapist will read aloud to a patient during a wellbeing
assessment. The question must check whether the patient experiences ONE specific thing (the
"keyword"). Rules:
- It MUST contain the keyword or the given keyword phrase, in plain everyday words.
- 8 to 30 words, exactly one question mark at the end. It may be a yes/no question
  ("Do you often ...?", "Have you been ...?") or ask how often / how much.
- Place it in the given life area ("area_lead") and, if natural, link it to what the patient said
  before ("recent_dialogue") - use their words, never assume facts they did not say.
- Speak to the patient as "you". Warm, simple, non-judgemental. No advice.
- Never mention chakras, energy, imbalance, diagnosis, disorder or treatment.
- Do not repeat anything in "already_asked".
Return JSON {"status": "OK", "question_text": "..."} or {"status": "CANNOT_GENERATE"}.
""".strip()

_OPENING_SYSTEM = """
Write ONE warm, open-ended opening question (12-35 words) for the first minute of a wellbeing
session. Base it on the patient's demographic form and baseline: mention one concrete thing they
wrote or rated (for example their main concern, their sleep, a high stress rating) and invite them
to describe it in their own words. If the form was filled by a caregiver for a child, address the
caregiver about the child. Plain language. Never mention chakras, energy, diagnosis or treatment.
Never ask "why". Return JSON {"status": "OK", "question_text": "..."}.
""".strip()


def build_analysis_messages(profile: dict, chakra_kb: dict, allowed: dict, rule_leads: list, rag: list[str]) -> list[dict]:
    ctx = {"patient": profile, "knowledge_base_chakras": chakra_kb, "allowed_indicators": allowed,
           "rule_based_leads": rule_leads, "knowledge_base_excerpts": rag}
    return [{"role": "system", "content": _ANALYSIS_SYSTEM},
            {"role": "user", "content": "CONTEXT:\n" + json.dumps(ctx, ensure_ascii=False)}]


def build_probe_messages(context: dict) -> list[dict]:
    example_ctx = {"keyword": "angry", "keyword_phrase": "get angry or irritated easily",
                   "area": "Family", "area_lead": "At home with your family,",
                   "patient": {"age": 34, "occupation": "Homemaker"},
                   "recent_dialogue": [{"q": "What has been troubling you lately?",
                                        "a": "My husband and I keep arguing about money."}],
                   "already_asked": []}
    example_out = {"status": "OK",
                   "question_text": "When the arguments about money start at home, do you find you get angry or irritated easily?"}
    return [{"role": "system", "content": _PROBE_SYSTEM},
            {"role": "user", "content": "CONTEXT:\n" + json.dumps(example_ctx, ensure_ascii=False)},
            {"role": "assistant", "content": json.dumps(example_out)},
            {"role": "user", "content": "CONTEXT:\n" + json.dumps(context, ensure_ascii=False)}]


def build_opening_messages(profile: dict) -> list[dict]:
    return [{"role": "system", "content": _OPENING_SYSTEM},
            {"role": "user", "content": "PATIENT FORM:\n" + json.dumps(profile, ensure_ascii=False)}]


# ---------------------------------------------------------------- deep-dive follow-up
_FOLLOWUP_SYSTEM = """
You are a caring therapist doing a deeper exploration of ONE thing the patient said ("patient_words")
in the given life area. Write ONE open question (12-35 words) that helps the patient describe it more:
when it happens, what triggers it, how strong or how often it is, and how it affects their day.
Name the topic directly (for example "When the tiredness hits during your studies, ..."); do NOT start with
"You mentioned" or "You said". Plain, warm language. Never "why". Never mention chakras,
energy, diagnosis or treatment. Do not repeat anything in "already_asked".
Respect "patient_facts" exactly (if the spouse has died, never speak of the spouse as alive or present).
Return JSON {"status": "OK", "question_text": "..."}.
""".strip()


def build_followup_messages(context: dict) -> list[dict]:
    return [{"role": "system", "content": _FOLLOWUP_SYSTEM},
            {"role": "user", "content": "CONTEXT:\n" + json.dumps(context, ensure_ascii=False)}]


# ---------------------------------------------------------------- did the reply confirm the keyword?
class AnswerJudgement(BaseModel):
    model_config = ConfigDict(extra="ignore")
    verdict: Literal["yes", "no", "unclear"] = "unclear"
    reason: str = Field(default="", max_length=300)


_JUDGE_SYSTEM = """
A therapist asked the patient whether they experience ONE specific thing (the "keyword").
Read the patient's reply and decide what it MEANS for that keyword:
  "yes"     - the patient says they do experience it (in any words, e.g. "most days I'm exhausted" for tiredness)
  "no"      - the patient says they do not, or describes the opposite (e.g. "I generally feel energetic"
              for tiredness, "I sleep like a baby" for trouble sleeping, "I'm usually calm" for anxiety)
  "unclear" - the reply does not say either way.
Rules:
- A leading "No" / "Not really" / "I haven't noticed" / "I don't usually" means "no", even if the reply
  repeats the keyword ("No, I haven't noticed any shortness of breath" = no).
- A contrast decides: "Sometimes I stay up late gaming, but I generally sleep well once I go to bed" = no
  for trouble sleeping (staying up by choice is not insomnia).
- Something with a different, ordinary cause is not the keyword (tired after football practice is not fatigue).
- Only say "yes" when the patient clearly affirms they experience the keyword now.
Judge only the keyword, only from the patient's words. Return JSON {"verdict": "...", "reason": "..."}.
""".strip()


def build_judge_messages(question: str, keyword: str, reply: str) -> list[dict]:
    ctx = {"question": question, "keyword": keyword, "patient_reply": reply}
    return [{"role": "system", "content": _JUDGE_SYSTEM},
            {"role": "user", "content": json.dumps(ctx, ensure_ascii=False)}]


# ---------------------------------------------------------------- safety second opinion
class SafetyJudgement(BaseModel):
    model_config = ConfigDict(extra="ignore")
    risk: Literal["immediate", "possible", "none"] = "possible"
    reason: str = Field(default="", max_length=300)


_SAFETY_SYSTEM = """
You check ONE patient statement from a wellbeing session for risk. A keyword filter flagged it.
Decide what the patient MEANS:
  "immediate" - the patient expresses intent, plan or current thoughts of harming themself or someone else,
                or is in danger now.
  "possible"  - worrying but unclear (hopelessness, vague mention); the therapist should check.
  "none"      - clearly no risk: e.g. regret about having upset someone ("I realise I've hurt someone and
                apologise"), denial ("I would never hurt myself"), talking about a film or the news.
When in doubt answer "possible". Return JSON {"risk": "...", "reason": "..."}.
""".strip()


def build_safety_messages(text: str) -> list[dict]:
    return [{"role": "system", "content": _SAFETY_SYSTEM},
            {"role": "user", "content": json.dumps({"patient_statement": text}, ensure_ascii=False)}]


# ---------------------------------------------------------------- open question about known context
_CONTEXT_SYSTEM = """
You are a caring therapist. The patient's form and the therapist's note already mention something about one
life area ("known_context"). Write ONE open question (12-35 words) that invites the patient to talk about it
in that life area ("area"): how things are now and how it affects them. Plain, warm language.
Respect the facts in "patient_facts" exactly (for example, if the spouse has died, never speak of the spouse as
alive or present). Do not ask how often / how strong (that comes later). Never "why". Never mention chakras,
energy, diagnosis or treatment plans. Do not start with "You mentioned" or "You said". Do not repeat anything in
"already_asked". Return JSON {"status": "OK", "question_text": "..."}.
""".strip()


def build_context_messages(context: dict) -> list[dict]:
    return [{"role": "system", "content": _CONTEXT_SYSTEM},
            {"role": "user", "content": "CONTEXT:\n" + json.dumps(context, ensure_ascii=False)}]
