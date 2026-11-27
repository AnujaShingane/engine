"""AI reasoning lane (case study 20, Pooja, 22 F, dancer with low blood pressure).

REAL KB + REAL scoring; the extraction LLM is scripted (harness) and the local reasoning model is a fake
that answers from the transcript it is shown, so these tests check OUR logic: grounding of every quote,
the two-sentence rule, denials, KB text support, additive merge, ranking after the KB lane, the
report-only prescription policy, follow-up questions and the KB owner's findings log."""
from __future__ import annotations

import json
import re

import pytest

from app.core.config import settings
from app.engine.scoring_engine import is_imbalanced
from app.models.assessment import BaselineCreate
from tests.scenarios.harness import concept, make_session
from tests.scenarios.test_adaptive_assessment import _run, _row  # noqa: F401 - shared simulated-therapist helpers

C = concept

POOJA = {"dob": "2004-06-08", "gender": "Female", "occupation": "Student", "maritalStatus": "Single", "city": "Pune",
         "sleepPattern": "Irregular",
         "otherConcern": ("I sometimes feel dizzy when I stand up, and I often feel tired and have cold hands. During dance "
                          "rehearsals, I sometimes skip meals because I get busy practicing. I'm concerned about my low blood "
                          "pressure and how these symptoms affect my energy and daily activities."),
         "additionalInfo": ("I'm a 22-year-old college student and dancer living in Pune. My dance rehearsals can keep me busy, "
                            "and sometimes I don't eat on time.")}
POOJA_CTX = ("Pooja is a 22-year-old college student and dancer from Pune experiencing low blood pressure, dizziness on "
             "standing, fatigue, and cold hands. She sometimes skips meals during dance rehearsals.")
BASELINE = dict(stress=3, anxiety=2, mood=7, sleep_quality="Fair", energy=4)

KB_YES = {"Fatigue": "Moderate", "Chronic Fatigue": "Moderate", "Chills": "Mild", "Blood Pressure, Low": "Moderate",
          "Dizziness": "Moderate"}


@pytest.fixture(autouse=True)
def _no_real_llm(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "adaptive_llm_enabled", False)      # the fake is injected explicitly
    monkeypatch.setattr(settings, "dynamic_questions_enabled", False)
    yield


def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+", text or "") if s.strip()]


class FakeReasoningLLM:
    """Stand-in for the local model: demographic analysis with an AI (non-KB) Root lead, template questions,
    first-word answer judgement, and a ChakraReasoning pass that quotes the transcript it is given
    (plus one invented quote and one denied quote, which the engine must drop)."""
    def __init__(self, root_from_form=True, invent=True):
        self.calls, self.root_from_form, self.invent = [], root_from_form, invent
        self.model = "fake-local-model"

    def available(self):
        return True

    def complete(self, messages, schema, *, timeout, temperature=None):
        self.calls.append(schema.__name__)
        name = schema.__name__
        if name == "DemographicLLMAnalysis":
            suspected = [{"chakra": "Solar Plexus Chakra", "likelihood": 0.8, "reason": "fatigue and low blood pressure",
                          "indicators": ["Fatigue"]}]
            if self.root_from_form:
                suspected.append({"chakra": "Root Chakra", "likelihood": 0.7, "indicators": [],
                                  "reason": "physical depletion, cold extremities and skipped meals point to the root",
                                  "signs": [{"sign": "cold hands", "patient_quote": "I often feel tired and have cold hands",
                                             "life_area": "Physical Nature"},
                                            {"sign": "dizzy when standing up", "patient_quote": "I sometimes feel dizzy when I stand up",
                                             "life_area": "Physical Nature"},
                                            {"sign": "skipping meals", "patient_quote": "I sometimes skip meals because I get busy practicing",
                                             "life_area": "Diet"},
                                            {"sign": "made up", "patient_quote": "I feel completely ungrounded and unsafe", "life_area": "Nature"}]})
            return schema.model_validate({"suspected": suspected, "opening_question": None})
        if name == "WrittenQuestion":
            return schema.model_validate({"status": "CANNOT_GENERATE"})
        if name == "AnswerJudgement":
            reply = json.loads(messages[-1]["content"])["patient_reply"].lower()
            v = "yes" if reply.startswith("yes") else "no" if reply.startswith("no") else "unclear"
            return schema.model_validate({"verdict": v, "reason": "first word"})
        if name == "SafetyJudgement":
            return schema.model_validate({"risk": "none", "reason": ""})
        if name == "ChakraReasoning":
            ctx = json.loads(messages[-1]["content"].split("CONTEXT:\n", 1)[1])
            answers = [s for t in ctx["transcript"] for s in _sentences(t["a"])]
            def find(*words):
                return next((s for s in answers if all(w in s.lower() for w in words)), None)
            root_signs = []
            for sign, words, area in (("cold hands", ("cold",), "Physical Nature"), ("dizzy when standing", ("dizzy",), "Physical Nature"),
                                      ("skipping meals", ("skip",), "Diet")):
                q = find(*words)
                if q:
                    root_signs.append({"sign": sign, "patient_quote": q, "life_area": area})
            if self.invent:
                root_signs.append({"sign": "feels unsafe", "patient_quote": "I feel unsafe and ungrounded all the time", "life_area": "Nature"})
            sp_signs = [{"sign": "tired", "patient_quote": q, "life_area": "Lifestyle"} for q in [find("tired")] if q]
            sp_signs += [{"sign": "low blood pressure", "patient_quote": q, "life_area": "Medical & Therapeutic Background"}
                         for q in [find("low blood pressure")] if q]
            heart = [{"sign": "anxiety", "patient_quote": q, "life_area": "Nature"} for q in [find("anxious")] if q]
            out = {"chakras": [
                {"chakra": "Root Chakra", "direction": "Deficient", "confidence": 0.8,
                 "reason": "cold extremities, dizziness on standing and skipped meals indicate a depleted root (grounding, nourishment)",
                 "signs": root_signs, "kb_text_support": ["Cold extremities", "Chronic fatigue", "Flying unicorns"],
                 "intensity": None, "intensity_quote": None},
                {"chakra": "Solar Plexus Chakra", "direction": "Deficient", "confidence": 0.75, "reason": "low energy and low blood pressure",
                 "signs": sp_signs, "kb_text_support": ["Chronic fatigue"]},
                {"chakra": "Heart Chakra", "direction": "Deficient", "confidence": 0.6, "reason": "anxiety", "signs": heart}],
                "not_indicated": [{"chakra": "Throat Chakra", "reason": "no expression or communication theme in the patient's words"}],
                "notes": "fake"}
            return schema.model_validate(out)
        raise AssertionError(f"unexpected schema {name}")


def _pooja_session(llm, log_path):
    svc, sid = make_session({}, {}, baseline=False)
    svc.set_baseline(sid, BaselineCreate(**BASELINE))
    svc.adaptive._llm = llm
    svc.ai_lane.cfg.setdefault("findings_log", {})["path"] = str(log_path)
    view = svc.adaptive.start(sid, POOJA, POOJA_CTX, use_llm=True)
    return svc, sid, view


def _simulated_pooja(svc, sid, script, asked_log):
    ctx = svc._ctx(sid)

    def answer(q):
        asked_log.append(q)
        p, terms = q["purpose"], q.get("target_terms") or []
        if p == "opening":
            a = ("I haven't been diagnosed with anorexia, but I sometimes skip meals when I'm busy with college and dance rehearsals. "
                 "This leaves me feeling tired and dizzy, especially when I stand up. I don't feel very anxious generally.")
            script[a] = [C("feeling tired", "Fatigue", intensity="Moderate"), C("dizzy", "Dizziness", intensity="Moderate")]
            return a
        if p == "intensity":
            term = next((e.indicator_term for e in ctx.evidence if e.evidence_id == q.get("evidence_id")), "")
            return KB_YES.get(term, "Mild")
        if p == "clarify":
            opts = re.findall(r"“([^”]+)”", q["text"])
            pick = opts[0] if opts else "Neither describes me exactly; I mostly feel physically tired."
            script.setdefault(pick, [])
            return pick
        if p == "ai_confirm":
            sign = (q.get("ai_sign") or "").lower()
            if "cold" in sign:
                a = "Yes, my hands are often cold, especially when I haven't eaten properly."
                script[a] = [C("my hands are often cold", "Chills", intensity="Mild")]
            elif "dizzy" in sign:
                a = "Yes, I feel dizzy when I stand up after sitting for a while."
                script[a] = [C("I feel dizzy when I stand up", "Dizziness", intensity="Moderate")]
            else:
                a = "Yes, I skip meals during rehearsals because I get busy, not because of my weight."
                script[a] = []
            return a
        if terms:
            term = terms[0]
            if term in KB_YES:
                a = f"Yes, I do get that ({term.lower()})."
                script[a] = [C(a, term, intensity=KB_YES[term])]
                return a
            a = "No, I don't have that."
            script[a] = []
            return a
        quad = q.get("quadrant") or ""
        if quad == "Medical & Therapeutic Background":
            a = "I'm not receiving any treatment. I know I have low blood pressure because of my symptoms."
            script[a] = [C("I have low blood pressure", "Blood Pressure, Low", intensity="Moderate")]
            return a
        if quad == "Diet":
            a = "My meals are fairly irregular. I sometimes skip meals or eat late because of college and dance rehearsals."
            script[a] = []
            return a
        a = f"My routine is hectic with college and dance rehearsals; nothing else to add about {quad.lower() or 'that'}."
        script[a] = []
        return a
    return answer


def _finish(svc, sid, view, script, answer):
    view, asked = _run(svc, sid, view, script, answer, limit=120)
    out = svc.finalize_session(sid)
    return out, asked


# ---------------------------------------------------------------- the case study end to end
def test_pooja_solar_plexus_from_kb_and_root_from_ai_reasoning(tmp_path):
    log = tmp_path / "ai_findings.jsonl"
    llm = FakeReasoningLLM()
    svc, sid, view = _pooja_session(llm, log)
    st = svc.adaptive._st(svc._ctx(sid))
    # 1. the form analysis kept Root as an AI lead (no KB indicator) with grounded signs only
    lead = next(x for x in st["analysis"]["ai_leads"] if x["chakra"] == "Root Chakra")
    assert {s["sign"] for s in lead["signs"]} == {"cold hands", "dizzy when standing up", "skipping meals"}   # "made up" dropped
    assert st["tracks"]["Root Chakra"]["origin"] == "ai" and st["tracks"]["Root Chakra"]["status"] == "suspected"

    script, asked = {}, []
    out, asked = _finish(svc, sid, view, script, _simulated_pooja(svc, sid, script, asked))
    res = out["final_result"]
    by = {c["chakra"]: c for c in res["chakras"]}

    # 2. follow-up questions about the AI's own signs were asked and answered Yes
    ai_qs = [q for q in asked if q["purpose"] == "ai_confirm"]
    assert ai_qs and all(q["target_chakras"] == ["Root Chakra"] for q in ai_qs)
    assert not any(re.search(r"chakra|energy|imbalance", q["text"], re.I) for q in ai_qs)
    conf = st["ai_confirmations"]
    assert conf and all(c["verdict"] == "yes" for c in conf)

    # 3. KB lane unchanged: Solar Plexus is a KB imbalance, ranked first
    sp = by["Solar Plexus Chakra"]
    assert is_imbalanced(sp["status"]) and sp["rank"] == 1
    assert sp["source"] in ("kb", "kb+ai")
    assert "Fatigue" in sp["evidence"][0]["term"] or any("Fatigue" in (t.get("term") or "") for t in sp["trace"])

    # 4. AI lane: Root is detected, labelled, ranked after the KB chakra, grounded in Pooja's sentences
    root = by["Root Chakra"]
    assert root["status"] == "IMBALANCED_AI" and root["source"] == "ai" and root["rank"] == 2
    assert not is_imbalanced(root["status"])                      # never counted as a KB imbalance
    ai = root["ai_reasoning"]
    assert ai["status"] == "imbalanced" and len(ai["signs"]) >= 2
    transcript_text = " ".join(r.raw_text for r in svc._ctx(sid).responses).lower()
    for s in ai["signs"]:
        assert s["quote"].lower().rstrip(".") in transcript_text or s["via"].startswith("follow-up")
    assert "Cold extremities" in {s["phrase"] for s in ai["kb_text_support"]}       # cited AND verified in the KB text
    assert "Flying unicorns" not in {s["phrase"] for s in ai["kb_text_support"]}    # an invented citation is dropped
    assert any(r["why"].startswith("quote not found") for r in ai["rejected_signs"])  # the invented quote is dropped
    assert root["severity_band"] in ("Mild", "Moderate", "Severe") and root["direction_label"].startswith("Deficient")
    assert any(t.get("domain") == "ai_reasoning" and t.get("counted") for t in root["trace"])
    assert "AI reasoning" in root["status_label"]

    # 5. a chakra whose only sign is a denial is dropped ("I don't feel very anxious" is not a Heart sign)
    assert "Heart Chakra" in {d["chakra"] for d in res["ai_reasoning"]["dropped"]}
    assert not is_imbalanced(by["Heart Chakra"]["status"]) and by["Heart Chakra"]["status"] != "IMBALANCED_AI"

    # 6. the summary names both lanes, KB first
    s = res["summary"]
    assert s["kb_imbalanced"] == ["Solar Plexus Chakra"] and s["ai_imbalanced"] == ["Root Chakra"]
    assert s["imbalanced"][:2] == ["Solar Plexus Chakra", "Root Chakra"]
    assert [r["source"] for r in s["ranked_imbalanced"][:2]] == [sp["source"], "ai"]

    # 7. report-only prescription policy: no raag for the AI-only chakra
    assert out["raga"]["ai_only_chakras"] == ["Root Chakra"]
    assert "Root Chakra" not in (out["raga"].get("approved_chakras") or [])
    draft = svc.prescription(sid)
    rows = {r["chakra"]: r for r in draft["chakra_imbalances"]}
    assert rows["Root Chakra"]["source"] == "ai" and rows["Root Chakra"]["raag_eligible"] is False
    assert rows["Solar Plexus Chakra"]["raag_eligible"] is True
    assert draft["ai_only_chakras"] == ["Root Chakra"]

    # 8. the KB owner's log has the finding, with the signs and the KB text that supports them
    lines = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    entry = next(x for x in lines if x["chakra"] == "Root Chakra")
    assert entry["status"] == "imbalanced" and "cold hands" in entry["signs"] and "Cold extremities" in entry["kb_text_support"]
    assert "ChakraReasoning" in llm.calls


def test_include_policy_gives_ai_only_chakras_raag_candidates_too(tmp_path):
    llm = FakeReasoningLLM()
    svc, sid, view = _pooja_session(llm, tmp_path / "log.jsonl")
    svc.ai_lane.cfg["result"]["prescription_policy"] = "include"
    script, asked = {}, []
    out, _ = _finish(svc, sid, view, script, _simulated_pooja(svc, sid, script, asked))
    assert "Root Chakra" in out["raga"]["approved_chakras"]
    draft = svc.prescription(sid)
    assert next(r for r in draft["chakra_imbalances"] if r["chakra"] == "Root Chakra")["raag_eligible"] is True


def test_one_sentence_is_a_minor_sign_not_an_imbalance(tmp_path):
    """Pooja never mentions cold hands or skipped meals in the session: Root has one grounded sentence only."""
    llm = FakeReasoningLLM(root_from_form=False, invent=False)
    svc, sid, view = _pooja_session(llm, tmp_path / "log.jsonl")
    script = {}

    def answer(q):
        if q["purpose"] == "opening":
            a = "I feel tired most days and sometimes dizzy when I stand up quickly."
            script[a] = [C("I feel tired most days", "Fatigue", intensity="Moderate"), C("dizzy", "Dizziness", intensity="Moderate")]
            return a
        if q["purpose"] == "intensity":
            return "Moderate"
        if q["purpose"] == "clarify":
            opts = re.findall(r"“([^”]+)”", q["text"])
            pick = opts[0] if opts else "Mostly physical tiredness."
            script.setdefault(pick, [])
            return pick
        if q.get("target_terms"):
            term = q["target_terms"][0]
            if term in ("Fatigue", "Chronic Fatigue"):
                a = f"Yes, I do get that ({term.lower()})."
                script[a] = [C(a, term, intensity="Moderate")]
                return a
            a = "No, I don't have that."
            script[a] = []
            return a
        a = "Nothing in particular to add."
        script[a] = []
        return a

    out, _ = _finish(svc, sid, view, script, answer)
    root = {c["chakra"]: c for c in out["final_result"]["chakras"]}["Root Chakra"]
    assert root["status"] != "IMBALANCED_AI" and root.get("ai_reasoning", {}).get("status") == "minor_sign"
    assert any(m.get("source") == "ai" for m in root["minor_signals"])
    assert "Root Chakra" in out["final_result"]["summary"]["ai_minor_signs"]
    assert out["raga"]["ai_only_chakras"] == []


def test_kb_result_is_never_changed_when_the_model_is_down(tmp_path):
    class DownLLM(FakeReasoningLLM):
        def available(self):
            return False
    svc, sid, view = _pooja_session(DownLLM(), tmp_path / "log.jsonl")
    script, asked = {}, []
    out, asked = _finish(svc, sid, view, script, _simulated_pooja(svc, sid, script, asked))
    res = out["final_result"]
    assert res["ai_reasoning"]["ran"] is False
    assert not any(q["purpose"] == "ai_confirm" for q in asked)
    by = {c["chakra"]: c for c in res["chakras"]}
    assert is_imbalanced(by["Solar Plexus Chakra"]["status"]) and by["Root Chakra"]["status"] != "IMBALANCED_AI"
    assert res["summary"]["ai_imbalanced"] == []
