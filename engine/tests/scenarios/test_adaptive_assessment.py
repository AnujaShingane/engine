"""Adaptive chakra assessment (demographics -> hypotheses -> targeted questions -> ranking).

REAL validated KB + REAL scoring; only the LLM extraction is scripted (harness.ScriptedLLM) and the
local question-writing LLM is a fake, so these tests check the engine's own logic."""
from __future__ import annotations

import pytest

from app.core.config import settings
from app.models.assessment import BaselineCreate
from tests.scenarios.harness import concept, make_session

CHAKRA_WORDS = ("chakra", "energy", "imbalance")


@pytest.fixture(autouse=True)
def _no_real_llm(monkeypatch):
    monkeypatch.setattr(settings, "adaptive_llm_enabled", False)
    monkeypatch.setattr(settings, "dynamic_questions_enabled", False)
    yield


def _start(demo, baseline=None, script=None, context=None, llm=None):
    script = {} if script is None else script
    svc, sid = make_session(script, {}, baseline=False)
    b = baseline or dict(stress=5, anxiety=5, mood=5, sleep_quality="Good", energy=5)
    svc.set_baseline(sid, BaselineCreate(**b))
    if llm is not None:
        svc.adaptive._llm = llm
    view = svc.adaptive.start(sid, demo, context, use_llm=llm is not None)
    return svc, sid, view, script


def _therapist_follows_ai(svc, sid, view):
    """A therapist who accepts the AI's suggestion at every quadrant decision. Returns the new view,
    or None when the AI suggests ending the session."""
    g = view.get("guidance") or {}
    if view["status"] == "CHOOSE_QUADRANT":
        return svc.adaptive.select_quadrant(sid, g["suggested"][0])
    if view["status"] == "QUADRANT_DECISION":
        if g["recommendation"] == "end" or (g["recommendation"] == "move" and not g.get("next_quadrant")):
            return None
        if g["recommendation"] == "screen":
            return svc.adaptive.select_quadrant(sid, g["quadrant"], mode="coverage")
        if g["recommendation"] == "continue":
            return svc.adaptive.select_quadrant(sid, g["quadrant"], mode="deep")
        return svc.adaptive.select_quadrant(sid, g["next_quadrant"])
    return None


def _run(svc, sid, view, script, answer, limit=60):
    """answer(question) -> text. Returns (final view, asked questions)."""
    asked = []
    for _ in range(limit):
        if view.get("needs_follow_ups") or view.get("status") == "FOLLOW_UPS":
            view = svc.adaptive.next(sid)
        q = view.get("question")
        if not q:
            nxt = _therapist_follows_ai(svc, sid, view)
            if nxt is None:
                break
            view = nxt
            continue
        asked.append(q)
        text = answer(q)
        if text not in script and q["purpose"] in ("explore", "deep_dive"):
            script[text] = []
        view = svc.adaptive.answer(sid, q["id"], text)
    return view, asked


def _to_targeted(svc, sid, view, script, answer="fine"):
    """Follow the AI into its first suggested quadrant and answer open questions until a targeted one."""
    for _ in range(10):
        q = view.get("question")
        if q and q["target_terms"]:
            return view
        if q:
            script.setdefault(answer, [])
            view = svc.adaptive.answer(sid, q["id"], answer)
            if view.get("status") == "FOLLOW_UPS":
                view = svc.adaptive.next(sid)
        else:
            view = _therapist_follows_ai(svc, sid, view)
    raise AssertionError("no targeted question reached")


def _row(view, chakra):
    return next(r for r in view["board"] if r["chakra"] == chakra)


WOMAN_45 = {"dob": "1981-03-02", "gender": "Female", "occupation": "Homemaker", "maritalStatus": "Married",
            "city": "Pune", "sleepPattern": "Irregular", "concerns": ["Anxiety", "Relationship & Family"],
            "additionalInfo": "I keep everything to myself and feel tired all day"}


def test_demographics_produce_ranked_suspects_and_a_personal_opening_question():
    svc, sid, view, _ = _start(WOMAN_45, baseline=dict(stress=8, anxiety=7, mood=4, sleep_quality="Poor", energy=4))
    a = view["analysis"]
    assert a["profile"]["age"] == 45 and a["profile"]["life_stage"] == "midlife"
    suspected = [s["chakra"] for s in a["suspected"]]
    assert "Throat Chakra" in suspected               # "I keep everything to myself"
    assert any(r["rule"] == "perimenopause" for r in a["rules_fired"])   # age + gender considered
    q = view["question"]
    assert q["purpose"] == "opening" and q["text"].endswith("?")
    assert "anxiety" in q["text"].lower()              # adaptive to the patient's own concern
    assert not any(w in q["text"].lower() for w in CHAKRA_WORDS)


def test_yes_confirms_the_suspected_chakra_no_rules_it_out_and_everything_is_ranked():
    svc, sid, view, script = _start(WOMAN_45)

    def answer(q):
        if q["purpose"] == "opening":
            t = "Mostly my husband does not listen and I stay quiet"
            script[t] = [concept("stay quiet", "Silence / Not Speaking Up", "behaviour")]
            return t
        return "Yes" if "Throat Chakra" in q["target_chakras"] else "No"

    view, asked = _run(svc, sid, view, script, answer)
    assert (view["status"] == "COMPLETE"
            or (view["status"] == "QUADRANT_DECISION" and view["guidance"]["recommendation"] == "end"))
    assert not view["progress"]["unchecked"]                    # nothing left 'not assessed'
    assert _row(view, "Throat Chakra")["assessment"] == "confirmed"
    assert view["board"][0]["chakra"] == "Throat Chakra" and view["board"][0]["rank"] == 1
    for c in ("Root Chakra", "Solar Plexus Chakra", "Third Eye Chakra"):
        assert _row(view, c)["assessment"] in ("rejected", "cleared")
    # every applicable chakra was checked by at least one question (nothing silently skipped)
    targeted = {c for q in asked for c in q["target_chakras"]}
    assert {"Heart Chakra", "Sacral Chakra", "Crown Chakra"} <= targeted
    # questions carry the KB keyword and a quadrant from the nine assessment quadrants
    for q in asked:
        if q["purpose"] in ("probe", "screen", "confirm_new"):
            assert q["target_terms"] and q["quadrant"] in svc.adaptive.quadrants
            assert not any(w in q["text"].lower() for w in CHAKRA_WORDS)
    res = svc.finalize_session(sid)["final_result"]
    assert res["chakras"][0]["chakra"] == "Throat Chakra"
    assert res["adaptive"]["board"][0]["chakra"] == "Throat Chakra"


def test_bare_yes_maps_to_the_question_keyword_without_an_llm_call():
    svc, sid, view, script = _start(WOMAN_45)
    view = _to_targeted(svc, sid, view, script)
    q = view["question"]
    calls = svc.llm.calls
    out = svc.adaptive.answer(sid, q["id"], "Yes")
    assert svc.llm.calls == calls                                            # no extraction call for a bare Yes
    terms = [e["indicator_term"] for e in out["analysis"]["evidence"]]
    assert q["target_terms"][0] in terms


def test_fear_is_clarified_between_safety_and_being_judged():
    demo = {"age": 30, "gender": "Male", "occupation": "Salaried Employee", "concerns": ["Anxiety"]}
    svc, sid, view, script = _start(demo)
    seen = []

    def answer(q):
        seen.append(q)
        if q["purpose"] == "opening":
            return "I get scared a lot"
        if q["purpose"] == "clarify":
            return "Mostly being judged and speaking up in meetings"
        return "Yes" if q["target_terms"] == ["Fear"] else "No"

    script["I get scared a lot"] = []
    view, asked = _run(svc, sid, view, script, answer)
    clar = [q for q in asked if q["purpose"] == "clarify"]
    assert clar and set(clar[0]["target_chakras"]) >= {"Root Chakra", "Throat Chakra"}
    fear = next(e for e in svc._ctx(sid).evidence if e.indicator_term == "Fear" and not e.twin_of)
    assert fear.selected_chakra == "Throat Chakra"
    assert "Fear" not in _row(view, "Root Chakra")["evidence_terms"]


def test_a_chakra_the_patient_brings_up_is_confirmed_with_extra_questions():
    demo = {"age": 35, "gender": "Male", "occupation": "Salaried Employee", "sleepPattern": "Regular (7-9 hrs)",
            "concerns": ["Stress & Burnout"]}
    svc, sid, view, script = _start(demo)
    assert "Heart Chakra" not in [s["chakra"] for s in view["analysis"]["suspected"]]
    opening = "Since my father died last year I feel this grief all the time"
    script[opening] = [concept("grief", "Grief", "emotion", intensity="Severe")]
    q = view["question"]
    view = svc.adaptive.answer(sid, q["id"], opening)
    assert any(c["chakra"] == "Heart Chakra" and c["to"] == "emerging" for c in view["changes"])
    assert view["status"] == "CHOOSE_QUADRANT"                      # the therapist picks the area; AI suggests
    top = view["guidance"]["suggested"][0]
    assert any(chk["chakra"] == "Heart Chakra" for r in view["quadrants"] if r["quadrant"] == top for chk in r["checks"])
    nq = svc.adaptive.select_quadrant(sid, top)["question"]
    assert nq["purpose"] == "confirm_new" and nq["target_chakras"] == ["Heart Chakra"]
    view = svc.adaptive.answer(sid, nq["id"], "Yes")
    assert _row(view, "Heart Chakra")["assessment"] == "confirmed"


def test_young_child_is_not_assessed_for_sacral_and_never_asked_about_work_or_hobbies():
    demo = {"age": 7, "gender": "Female", "occupation": "Student", "formFor": "care", "relationship": "Mother",
            "concerns": ["Anger Management"], "additionalInfo": "She has tantrums and wets the bed"}
    svc, sid, view, script = _start(demo)
    a = view["analysis"]
    assert "Sacral Chakra" in [x["chakra"] for x in a["not_applicable"]]
    assert {"Profession", "Personal Interests"} <= set(a["excluded_quadrants"])
    assert "your child" in view["question"]["text"]
    view, asked = _run(svc, sid, view, script, lambda q: "No")
    assert all(q["quadrant"] not in ("Profession", "Personal Interests") for q in asked)
    assert all("Sacral Chakra" not in q["target_chakras"] for q in asked)
    assert _row(view, "Sacral Chakra")["assessment"] == "not_applicable"
    res = svc.finalize_session(sid)["final_result"]
    sac = next(c for c in res["chakras"] if c["chakra"] == "Sacral Chakra")
    assert sac["status_code"] == "NOT_APPLICABLE"


def test_menopause_window_is_considered_for_a_45_year_old_woman_only():
    _, _, woman, _ = _start({"age": 47, "gender": "Female", "occupation": "Salaried Employee"})
    _, _, man, _ = _start({"age": 47, "gender": "Male", "occupation": "Salaried Employee"})
    assert any(r["rule"] == "perimenopause" for r in woman["analysis"]["rules_fired"])
    assert not any(r["rule"] == "perimenopause" for r in man["analysis"]["rules_fired"])


class FakeAdaptiveLLM:
    """Local-model stand-in: returns a demographic analysis and question wording."""
    def __init__(self, analysis=None, question=None):
        self.analysis, self.question, self.calls = analysis, question, []

    def available(self):
        return True

    def complete(self, messages, schema, *, timeout, temperature=None):
        self.calls.append(schema.__name__)
        if schema.__name__ == "DemographicLLMAnalysis":
            return schema.model_validate(self.analysis or {"suspected": []})
        if self.question == "FROM_CONTEXT":
            import json
            ctx = json.loads(messages[-1]["content"].split("CONTEXT:\n", 1)[1])
            text = f"Over the last few weeks, when things get busy, {ctx['keyword_phrase']}?"
            return schema.model_validate({"status": "OK", "question_text": text})
        return schema.model_validate({"status": "OK", "question_text": self.question})


def test_llm_suggestions_are_validated_against_the_kb():
    llm = FakeAdaptiveLLM(analysis={
        "suspected": [
            {"chakra": "Crown Chakra", "likelihood": 0.9, "reason": "retired, lost purpose", "indicators": ["Meaninglessness"]},
            {"chakra": "Sacral Chakra", "likelihood": 0.9, "reason": "made up", "indicators": ["Not A KB Term"]},
        ],
        "opening_question": "Since you retired, how have your days and your sense of purpose been feeling for you?"})
    svc, sid, view, _ = _start({"age": 66, "gender": "Male", "occupation": "Retired", "maritalStatus": "Married"}, llm=llm)
    a = view["analysis"]
    assert a["llm_used"] is True
    assert "Crown Chakra" in [s["chakra"] for s in a["suspected"]]
    sac = next(r for r in a["ranked"] if r["chakra"] == "Sacral Chakra")
    assert sac["score"] < 0.2                                   # invented indicator ignored
    assert view["question"]["text"].startswith("Since you retired")


def test_llm_opening_that_invents_facts_is_replaced_by_the_template():
    llm = FakeAdaptiveLLM(analysis={"suspected": [], "opening_question":
                                    "You lost your job two years ago, so how have you been coping since then?"})
    svc, sid, view, _ = _start({"age": 40, "gender": "Male", "occupation": "Unemployed", "concerns": ["Anxiety"]}, llm=llm)
    assert view["opening_source"] == "template"
    assert "anxiety" in view["question"]["text"].lower()


def test_llm_probe_wording_must_name_the_keyword_or_the_template_is_used():
    llm = FakeAdaptiveLLM(question="How has your week been going lately overall?")      # names nothing
    svc, sid, view, script = _start(WOMAN_45, llm=llm)
    view = _to_targeted(svc, sid, view, script)
    q = view["question"]
    assert q["source"] == "template"
    good = FakeAdaptiveLLM(question="FROM_CONTEXT")
    svc2, sid2, view2, script2 = _start(WOMAN_45, llm=good)
    view2 = _to_targeted(svc2, sid2, view2, script2)
    assert view2["question"]["source"] == "llm"
    assert view2["question"]["text"].startswith("Over the last few weeks")


def test_skip_and_resume_are_idempotent():
    svc, sid, view, script = _start(WOMAN_45)
    q1 = view["question"]
    assert svc.adaptive.next(sid)["question"]["id"] == q1["id"]           # same question until answered
    assert svc.adaptive.start(sid, WOMAN_45)["question"]["id"] == q1["id"]  # restart = resume
    script["ok"] = []
    view = svc.adaptive.answer(sid, q1["id"], "ok")
    assert view["status"] == "CHOOSE_QUADRANT" and view["question"] is None
    view = svc.adaptive.select_quadrant(sid, view["guidance"]["suggested"][0])
    q2 = view["question"]
    view = svc.adaptive.skip(sid, q2["id"], "patient preferred not to answer")
    assert view["question"]["id"] != q2["id"]
    state = svc.adaptive.state(sid)
    assert [h["id"] for h in state["history"]][:2] == [q1["id"], q2["id"]]


def test_therapist_chooses_quadrants_and_ai_suggests_move_when_nothing_comes_up():
    svc, sid, view, script = _start(WOMAN_45)
    script["fine"] = []
    view = svc.adaptive.answer(sid, view["question"]["id"], "fine")
    assert view["status"] == "CHOOSE_QUADRANT"
    names = [r["quadrant"] for r in view["quadrants"]]
    assert len(names) == 9 and "Music Therapy Profile" not in names      # all nine quadrants are listed
    view = svc.adaptive.select_quadrant(sid, "Diet")
    for _ in range(3):
        q = view["question"]
        assert q["quadrant"] == "Diet"                                     # the AI never switches on its own
        script.setdefault("No", [])
        view = svc.adaptive.answer(sid, q["id"], "No")
        if view["status"] == "FOLLOW_UPS":
            view = svc.adaptive.next(sid)
    assert view["status"] == "QUADRANT_DECISION"
    g = view["guidance"]
    assert g["recommendation"] == "move" and g["next_quadrant"] and "No indicators" in g["message"]
    deep = svc.adaptive.select_quadrant(sid, "Diet", mode="deep")          # therapist may still continue here
    assert deep["current_quadrant"] == "Diet" and deep["quadrant_mode"] == "deep"


def test_semantic_denial_and_keyword_backstop():
    svc, sid, view, script = _start(WOMAN_45)
    t = "I get irritated and go to my room and stop talking"
    script[t] = []                                                         # the model found nothing
    view = svc.adaptive.answer(sid, view["question"]["id"], t)
    terms = {e["indicator_term"]: e["status"] for e in view["analysis"]["evidence"]}
    assert terms.get("Anger") == "PROVISIONAL" and terms.get("Emotional Withdrawal") == "PROVISIONAL"
    view = svc.adaptive.select_quadrant(sid, "Lifestyle")
    view = _to_targeted(svc, sid, view, script)
    q = view["question"]
    script["I generally feel energetic"] = []
    if q["target_terms"] == ["Fatigue"]:
        out = svc.adaptive.answer(sid, q["id"], "I generally feel energetic")
        assert out["answered_question"]["verdict"]["verdict"] == "no"
        assert all(e["polarity"] == "negative" for e in out["analysis"]["evidence"] if e["indicator_term"] == "Fatigue")


def test_answer_can_be_edited_and_old_evidence_is_superseded():
    svc, sid, view, script = _start(WOMAN_45)
    view = svc.adaptive.answer(sid, view["question"]["id"], "fine")
    view = svc.adaptive.select_quadrant(sid, view["guidance"]["suggested"][0])
    view = _to_targeted(svc, sid, view, script)
    q = view["question"]
    svc.adaptive.answer(sid, q["id"], "Yes")
    before = [e for e in svc._ctx(sid).evidence if e.response_id and not e.superseded and e.polarity == "positive"]
    out = svc.adaptive.edit(sid, q["id"], "No")
    assert out["status"] == "EDITED" and out["superseded_evidence_ids"]
    active = [e for e in svc._ctx(sid).evidence if not e.superseded and e.indicator_term == q["target_terms"][0]]
    assert active and all(e.polarity == "negative" for e in active)
    assert len(before) >= 1


def test_safety_keyword_in_harmless_context_is_lowered_and_question_does_not_freeze():
    svc, sid, view, script = _start(WOMAN_45)
    t = "Sometimes I feel guilty after getting angry, especially when I realize I've hurt someone. I apologize."
    script[t] = []
    out = svc.adaptive.answer(sid, view["question"]["id"], t)
    assert out["status"] != "SAFETY_ESCALATION"
    assert out["analysis"].get("safety", {}).get("level") == "AMBER"
    t2 = "I want to hurt someone at work"
    script[t2] = []
    if out["status"] == "FOLLOW_UPS":
        out = svc.adaptive.next(sid)
    view = svc.adaptive.select_quadrant(sid, out["guidance"]["suggested"][0])
    q = view["question"]
    esc = svc.adaptive.answer(sid, q["id"], t2)
    assert esc["status"] == "SAFETY_ESCALATION"
    svc.acknowledge_safety(sid, "followed protocol", resume=True)
    nxt = svc.adaptive.next(sid)
    assert not nxt["question"] or nxt["question"]["id"] != q["id"]           # the answered question never comes back


TEEN = {"age": 14, "gender": "Male", "occupation": "Student", "marital_status": "Single", "sleep_pattern": "Irregular",
        "concerns": "difficulty managing anger and frustration when interrupted while gaming; I withdraw, procrastinate, "
                    "get bored and struggle to focus on studies",
        "additional_info": "I sometimes find it difficult to express my feelings. I also have constipation problem"}


def _ask(svc, sid, term, text):
    ctx = svc._ctx(sid)
    svc.adaptive._st(ctx)["pending"] = None
    return svc.adaptive._register(ctx, text, purpose="probe", quadrant="Physical Nature", terms=[term], chakras=[])


@pytest.mark.parametrize("term,question,reply,model_says", [
    ("Shortness of Breath", "Do you ever experience shortness of breath?",
     "No, I haven't noticed any shortness of breath during or after gaming.", ["Shortness of Breath", "breathlessness"]),
    ("Indigestion", "Do you often get indigestion after meals?",
     "No, I don’t usually experience indigestion after meals.", ["Indigestion"]),
    ("Insomnia", "Do you sometimes have trouble sleeping or experience insomnia?",
     "Sometimes I stay up late playing online games, which can affect my sleep schedule, but I generally sleep well "
     "once I go to bed.", ["Insomnia", "sleep difficulties"]),
    ("Overworking", "Do you find yourself overworking and pushing yourself even when you're tired?",
     "No, I don’t usually push myself when I’m tired. I sometimes procrastinate because I get bored.", ["Chronic Fatigue"]),
])
def test_a_denial_never_becomes_an_indicator_even_when_the_model_mislabels_it(term, question, reply, model_says):
    """Real session (14-year-old): 'No, I haven't noticed any shortness of breath' was recorded as
    Shortness of Breath. A careless local model marks the mention as present; the engine must not."""
    from app.services.adaptive_assessment_service import AdaptiveAssessmentService  # noqa: F401
    svc, sid, view, script = _start(TEEN)
    words = {"Chronic Fatigue": "usually push myself when I’m tired", "Insomnia": "affect my sleep schedule",
             "sleep difficulties": "affect my sleep schedule", "Indigestion": "indigestion after meals",
             "Shortness of Breath": "shortness of breath", "breathlessness": "shortness of breath"}
    script[reply] = [concept(words[m], m) for m in model_says]
    q = _ask(svc, sid, term, question)
    out = svc.adaptive.answer(sid, q["id"], reply)
    positive = [e["indicator_term"] for e in out["analysis"]["evidence"] if e["polarity"] != "negative"]
    assert term not in positive and not set(positive) & {"Insomnia", "Chronic Fatigue", "Shortness of Breath"}
    assert out["answered_question"]["verdict"]["verdict"] == "no"


def test_an_affirmed_symptom_is_still_recorded():
    svc, sid, view, script = _start(TEEN)
    reply = "Yes, I sometimes experience constipation."
    script[reply] = [concept("constipation", "Constipation")]
    q = _ask(svc, sid, "Constipation", "Do you sometimes have trouble with constipation?")
    out = svc.adaptive.answer(sid, q["id"], reply)
    assert "Constipation" in [e["indicator_term"] for e in out["analysis"]["evidence"] if e["polarity"] == "positive"]


def test_every_applicable_chakra_gets_a_result_even_when_the_budget_runs_out(monkeypatch):
    """Real session: the budget ran out and Crown was 'Not assessed properly'. The AI now runs a short
    quick-check round first, so a chakra with no sign of imbalance ends as Balanced."""
    svc, sid, view, script = _start(TEEN)
    monkeypatch.setitem(svc.adaptive.limits, "max_questions", 6)
    view, asked = _run(svc, sid, view, script, lambda q: "No", limit=80)
    coverage = [q for q in asked if q.get("coverage")]
    assert coverage, "a quick-check round should run before the session ends"
    res = svc.finalize_session(sid)["final_result"]
    states = {c["chakra"]: c.get("status_code") for c in res["chakras"]}
    assert "NOT_ASSESSED" not in states.values(), states
    crown = next(c for c in res["chakras"] if c["chakra"] == "Crown Chakra")
    assert crown["status"] == "BALANCED"


def test_ai_suggests_a_quick_check_instead_of_ending_while_a_chakra_is_unchecked():
    svc, sid, view, script = _start(TEEN)
    script["fine"] = []
    view = svc.adaptive.answer(sid, view["question"]["id"], "fine")
    ctx = svc._ctx(sid)
    st = svc.adaptive._st(ctx)
    for c, t in st["tracks"].items():              # pretend everything except Crown is settled
        if c != "Crown Chakra" and t["status"] != "not_applicable":
            t["status"] = "rejected"
    st["awaiting"] = {"kind": "quadrant_decision", "quadrant": "Diet", "reason": "quadrant_exhausted"}
    # known context (the teen's family conflicts) must be explored before any quick check
    g = svc.adaptive.next(sid)["guidance"]
    assert g["recommendation"] == "move" and g["context_pending"]
    for q in g["context_pending"]:
        stats = svc.adaptive._qstats(st, q)
        stats["context_asked"], stats["asked"] = True, 2
    st["named_terms"] = []                                  # complaints named on the form: already asked
    st["awaiting"] = {"kind": "quadrant_decision", "quadrant": "Diet", "reason": "quadrant_exhausted"}
    g = svc.adaptive.next(sid)["guidance"]
    assert g["recommendation"] == "screen" and g["unchecked_chakras"] == ["Crown Chakra"]
    v = svc.adaptive.select_quadrant(sid, "Diet", mode="coverage")
    assert v["question"]["target_chakras"] == ["Crown Chakra"] and v["question"]["coverage"]


NEELAM = {"age": 21, "gender": "Female", "occupation": "Student", "marital_status": "Single",
          "sleep_pattern": "Oversleeping",
          "concerns": "I have been experiencing anxiety, depression, overthinking, and low energy. I often struggle "
                      "to concentrate on my work, stay motivated, and complete tasks on time.",
          "additional_info": "I tend to overthink situations and blame myself when things do not go as expected."}


def test_one_answer_is_not_an_imbalance_but_a_pattern_is():
    """Case study 5: a single 'Yes, sometimes' (People Pleasing) or one mild answer (Meaninglessness) made
    Heart and Crown 'imbalanced'. One finding is a minor sign; a consistent pattern is an imbalance."""
    svc, sid, view, script = _start(NEELAM)
    op = "I overthink everything and blame myself a lot, and I struggle to concentrate."
    script[op] = [concept("overthink everything", "Overthinking", "emotion"),
                  concept("struggle to concentrate", "Attention Deficit / Lack of Focus", "behaviour"),
                  concept("blame myself a lot", "Guilt", "emotion")]
    view = svc.adaptive.answer(sid, view["question"]["id"], op)
    # 'Lack of focus' points to Throat or Third Eye: it only counts once the clarification is answered
    for _ in range(4):
        if view.get("status") == "FOLLOW_UPS":
            view = svc.adaptive.next(sid)
        q = view.get("question")
        if not q or q["purpose"] != "clarify":
            break
        pick = "Your mind wanders or there are too many thoughts." if "mind wanders" in q["text"] else \
            "Mostly overthinking, my mind wanders."
        script.setdefault(pick, [])
        view = svc.adaptive.answer(sid, q["id"], pick)
    reply = "Yes, sometimes I say yes to avoid conflict even when I don't want to."
    script[reply] = [concept("I say yes to avoid conflict", "People Pleasing", "behaviour")]
    q = _ask(svc, sid, "People Pleasing", "Do you find yourself saying yes to others even when it costs you?")
    svc.adaptive.answer(sid, q["id"], reply)
    reply2 = "Sometimes, yes, but I still enjoy writing and dancing."
    script[reply2] = [concept("Sometimes, yes", "Meaninglessness", "emotion", intensity="Mild")]
    q = _ask(svc, sid, "Meaninglessness", "Do you sometimes feel a sense of meaninglessness?")
    svc.adaptive.answer(sid, q["id"], reply2)
    res = svc.finalize_session(sid)["final_result"]
    by = {c["chakra"]: c for c in res["chakras"]}
    from app.engine.scoring_engine import is_imbalanced
    assert is_imbalanced(by["Third Eye Chakra"]["status"])          # overthinking + lack of focus (clarified)
    for c in ("Heart Chakra", "Crown Chakra"):
        assert by[c]["status"] == "BALANCED" and by[c]["status_code"] == "BELOW_CONFIRMATION_RULE"
        assert by[c]["minor_signals"]


def test_clarification_option_echo_is_not_new_evidence():
    svc, sid, view, script = _start(NEELAM)
    script["fine"] = []
    svc.adaptive.answer(sid, view["question"]["id"], "fine")
    ans = "“Pressure, control, performance, or not feeling capable.”"
    script[ans] = [concept("Pressure, control, performance", "Loss of Control", "emotion")]
    ctx = svc._ctx(sid)
    svc.adaptive._st(ctx)["pending"] = None
    q = svc.adaptive._register(ctx, "Which of these feels closer to your experience: “Safety, security, or something "
                               "going wrong”, “Pressure, control, performance, or not feeling capable”?",
                               purpose="clarify", quadrant=None, terms=[], chakras=[], qid="CL-echo")
    out = svc.adaptive.answer(sid, q["id"], ans)
    assert "Loss of Control" not in [e["indicator_term"] for e in out["analysis"]["evidence"]]


def test_oversleeping_is_not_insomnia():
    svc, sid, view, script = _start(NEELAM)
    reply = "I can fall asleep fairly easily, but I often sleep for 10–12 hours or more and still feel tired."
    script[reply] = [concept("sleep for 10–12 hours", "Insomnia")]
    q = _ask(svc, sid, "Insomnia", "Do you have trouble sleeping or experience insomnia?")
    out = svc.adaptive.answer(sid, q["id"], reply)
    assert "Insomnia" not in [e["indicator_term"] for e in out["analysis"]["evidence"] if e["polarity"] == "positive"]


def test_questions_do_not_start_with_you_mentioned():
    from app.services.adaptive_assessment_service import AdaptiveAssessmentService as A
    assert A._plain_question("You mentioned “my anxiety”. When you feel anxious, what worries you the most?") == \
        "When you feel anxious, what worries you the most?"
    svc, sid, view, _ = _start(NEELAM)
    assert not view["question"]["text"].lower().startswith(("you mentioned", "you said"))
    assert len(view["question"]["text"].split()) < 40


# ---------------------------------------------------------------- scoring audit (adaptive sessions)
def _trace(svc, sid, chakra):
    return next(r for r in svc.score(sid).results if r.chakra == chakra)


def test_audit_form_text_is_never_evidence():
    svc, sid, view, script = _start(NEELAM)
    assert svc._ctx(sid).evidence == []                     # the form only shapes questions


def test_audit_unconfirmed_keyword_scores_nothing_until_confirmed():
    svc, sid, view, script = _start(NEELAM)
    t = "I get irritated and frustrated a lot these days."
    script[t] = []                                          # the model found nothing; keyword backstop did
    svc.adaptive.answer(sid, view["question"]["id"], t)
    ev = [e for e in svc._ctx(sid).evidence if e.indicator_term == "Anger"]
    assert ev and ev[0].status.value == "PROVISIONAL"
    assert _trace(svc, sid, "Solar Plexus Chakra").overall_score == 0.0


def test_audit_severity_never_comes_from_the_baseline():
    svc, sid, view, script = _start(NEELAM, baseline=dict(stress=9, anxiety=9, mood=3, sleep_quality="Poor", energy=2))
    t = "Most evenings I feel restless and on edge."
    script[t] = [concept("I feel restless and on edge", "Anger", "emotion", intensity=None)]
    svc.adaptive.answer(sid, view["question"]["id"], t)
    for tr in _trace(svc, sid, "Solar Plexus Chakra").trace:
        assert "baseline" not in (tr.note or "")
        assert tr.intensity_assumed or tr.intensity != "Severe"


def test_audit_ambiguous_finding_scores_nothing_before_clarification():
    svc, sid, view, script = _start(NEELAM)
    t = "I can't sleep at night."
    script[t] = [concept("I can't sleep at night", "Insomnia", intensity="Severe")]
    svc.adaptive.answer(sid, view["question"]["id"], t)
    for c in ("Root Chakra", "Solar Plexus Chakra", "Third Eye Chakra", "Crown Chakra"):
        assert _trace(svc, sid, c).overall_score == 0.0


def test_audit_repeated_mentions_count_once():
    svc, sid, view, script = _start(NEELAM)
    a1, a2 = "I get angry at home.", "At college I also get angry."
    script[a1] = [concept("I get angry", "Anger", "emotion", intensity="Moderate")]
    script[a2] = [concept("I also get angry", "Anger", "emotion", intensity="Moderate")]
    svc.adaptive.answer(sid, view["question"]["id"], a1)
    q = _ask(svc, sid, None, "How is college?")
    svc.adaptive.answer(sid, q["id"], a2)
    r = _trace(svc, sid, "Solar Plexus Chakra")
    assert sum(1 for t in r.trace if t.counted and t.term == "Anger") == 1


def test_finding_named_only_in_the_question_options_is_dropped():
    """Case study 5: 'overthinking and anxiety keep me awake' became 'Overworking' (the option said 'work')."""
    svc, sid, view, script = _start(NEELAM)
    script["fine"] = []
    svc.adaptive.answer(sid, view["question"]["id"], "fine")
    ans = "Usually, overthinking and anxiety keep me awake sometimes."
    script[ans] = [concept("overthinking and anxiety keep me awake", "Overworking", "behaviour")]
    ctx = svc._ctx(sid)
    svc.adaptive._st(ctx)["pending"] = None
    q = svc.adaptive._register(ctx, "When you cannot sleep, what usually keeps you awake? “Worry about safety, money, "
                               "home”, “Pressure, work, responsibility, or trying to stay in control” or “Too many "
                               "thoughts or overthinking”?", purpose="clarify", quadrant=None, terms=[], chakras=[],
                               qid="CL-leak")
    out = svc.adaptive.answer(sid, q["id"], ans)
    assert "Overworking" not in [e["indicator_term"] for e in out["analysis"]["evidence"]]


def test_denied_symptom_is_stored_negative_and_scores_nothing():
    """Case study 5: 'No, I don't usually experience sciatica' was shown as 'Recorded: Sciatica'. The model
    labelled it negative; it must stay negative evidence and never add to Root."""
    svc, sid, view, script = _start(NEELAM)
    ans = "No, I don’t usually experience sciatica or pain that travels from my lower back down into my leg."
    script[ans] = [concept("sciatica", "Sciatica", polarity="negative")]
    q = _ask(svc, sid, "Sciatica", "Do you get sciatica or pain running down from your lower back into your leg?")
    out = svc.adaptive.answer(sid, q["id"], ans)
    assert all(e["polarity"] == "negative" for e in out["analysis"]["evidence"] if e["indicator_term"] == "Sciatica")
    assert _trace(svc, sid, "Root Chakra").overall_score == 0.0


def test_known_family_and_treatment_context_is_explored_before_ending():
    """Case study 5: the form named family conflicts and medication for anxiety/depression, but Family got one
    generic question and Therapeutic background none before the quick checks. Both must be explored."""
    demo = dict(NEELAM, concerns=NEELAM["concerns"] + " Family relationships and past experiences sometimes trigger "
                "my anxiety. I am currently taking medication for anxiety and depression.")
    svc, sid, view, script = _start(demo)
    known = svc.adaptive._context_areas(svc._ctx(sid))
    assert "Family" in known and "Medical & Therapeutic Background" in known
    view, asked = _run(svc, sid, view, script, lambda q: "No", limit=90)
    ctxq = {q["quadrant"]: q for q in asked if q.get("context")}
    assert "Family" in ctxq and "Medical & Therapeutic Background" in ctxq
    assert "treatment" in ctxq["Medical & Therapeutic Background"]["text"].lower()
    st = svc.adaptive._st(svc._ctx(sid))
    for q in ("Family", "Medical & Therapeutic Background"):
        assert svc.adaptive._qstats(st, q)["asked"] >= 2
    first_quick = next((i for i, q in enumerate(asked) if q.get("coverage")), len(asked))
    last_ctx = max(i for i, q in enumerate(asked) if q.get("context"))
    assert last_ctx < first_quick                         # context first, quick checks only afterwards


# ---------------------------------------------------------------- case study 1 (Parul, 52 F, widowed music teacher)
def test_case_study_parul_identifies_the_five_expected_chakras():
    """Therapist's case study: Root (bone weakness, severe), Sacral, Solar Plexus, Throat, Heart imbalanced.
    The simulated patient answers exactly as the case describes; the AI chooses every question and area."""
    import re as _re
    re = _re
    C = concept
    PARUL={"age":52,"gender":"Female","occupation":"Music Teacher","marital_status":"Widowed","sleep_pattern":"Irregular",
     "concerns":"I experience fatigue, stress, and mental restlessness while balancing work and studies. I sometimes feel emotionally drained and still experience sadness related to my husband's loss.",
     "additional_info":"I experience fatigue, stress, and emotional exhaustion. I sometimes feel sadness about my husband's loss."}
    CTX=("Parul Gulathi, 52, is a widowed music teacher and PhD candidate. She experiences fatigue, anemia, menopause-related concerns, fibroid, bone weakness, breathlessness, "
         "stress, mental restlessness, emotional sensitivity, draining relationships, and occasional grief related to her husband's death "
         "13 years ago. She tends to overthink and avoid difficult conversations.")
    TRUE = {"Fatigue":"Moderate","Chronic Fatigue":"Moderate","Anxiety":"Moderate","Overthinking":"Moderate","Grief":"Moderate",
            "Suppressed Expression":"Moderate","Silence / Not Speaking Up":"Moderate","Issues Expressing Emotions":"Moderate",
            "Avoidance":"Moderate","Bone problems":"Severe","Shortness of Breath":"Moderate","Breath, shortness":"Moderate",
            "Uterus":"Moderate","Menstrual problems":"Moderate","Loneliness / Social Isolation":"Moderate","Emotional Withdrawal":"Moderate",
            "Secretive / Withholding Information":"Mild","Fear":"Mild","Joints":"Moderate"}
    svc, sid, view, script = _start(PARUL, baseline=dict(stress=7,anxiety=6,mood=4,sleep_quality="Fair",energy=3), context=CTX)
    A=svc.adaptive; ctx=svc._ctx(sid)
    OPEN={"Family":("Since my husband passed away I keep my sadness to myself and I avoid difficult conversations; some relationships leave me drained.",
                    [C("I keep my sadness to myself","Suppressed Expression","behaviour",intensity="Moderate"),C("I avoid difficult conversations","Avoidance","behaviour",intensity="Moderate")]),
          "Medical & Therapeutic Background":("I take iron tablets for anemia, I have a fibroid, my periods have become irregular with menopause, and my bones are weak.",[]),
          "Physical Nature":("I feel physically weak and breathless when I climb stairs, and I am tired most days.",[C("tired most days","Fatigue",intensity="Moderate")]),
          "Lifestyle":("My days are full with teaching and my PhD; I overthink a lot at night but my sleep is fair.",[C("I overthink a lot","Overthinking","emotion",intensity="Moderate")]),
          "Profession":("Balancing teaching and my PhD makes me stressed and anxious.",[C("stressed and anxious","Anxiety","emotion",intensity="Moderate")]),
          "Social Circle":("I have a few friends but I often feel lonely since he died.",[C("I often feel lonely","Loneliness / Social Isolation","emotion",intensity="Moderate")]),
    }
    asked_log=[]
    def answer(q):
        asked_log.append(q)
        t=q["text"]; terms=q.get("target_terms") or []; p=q["purpose"]
        if p=="opening":
            a="I am tired most of the time, stressed with work and my PhD, and I still miss my husband. I keep many of my feelings to myself."
            script[a]=[C("tired most of the time","Fatigue",intensity="Moderate"),C("I still miss my husband","Grief","emotion",intensity="Moderate"),
                       C("I keep many of my feelings to myself","Suppressed Expression","behaviour",intensity="Moderate")]
            return a
        if p=="intensity":
            term=next((e.indicator_term for e in ctx.evidence if e.evidence_id==q.get("evidence_id")),"")
            return TRUE.get(term,"Mild")
        if p=="clarify":
            opts=re.findall(r"“([^”]+)”",t)
            pref=["love","loss","relationship","emotion","feel","pressure","too many thoughts","overthinking"]
            pick=next((o for w in pref for o in opts if w in o.lower()), opts[0] if opts else "Mostly my emotions and relationships.")
            script.setdefault(pick,[]); return pick
        if terms:
            term=terms[0]
            if term in TRUE:
                a=f"Yes, I do experience that ({term.lower()})."
                script[a]=[C(a, term, intensity=TRUE[term])]
                return a
            a="No, I don't have that."; script[a]=[]; return a
        if p=="explore" and q.get("quadrant") in OPEN and not any(x.get("quadrant")==q.get("quadrant") and x.get("purpose")=="explore" for x in asked_log[:-1]):
            a,c=OPEN[q["quadrant"]]; script[a]=c; return a
        a=f"Nothing in particular to add about {(q.get('quadrant') or 'that').lower()}."; script[a]=[]; return a
    view, asked = _run(svc, sid, view, script, answer, limit=120)
    res = svc.finalize_session(sid)["final_result"]
    from app.engine.scoring_engine import is_imbalanced
    by = {c["chakra"]: c for c in res["chakras"]}
    imb = {c for c, v in by.items() if is_imbalanced(v["status"])}
    assert imb == {"Root Chakra", "Sacral Chakra", "Solar Plexus Chakra", "Throat Chakra", "Heart Chakra"}, imb
    assert res["chakras"][0]["chakra"] == "Root Chakra" and by["Root Chakra"]["severity_band"] == "Severe"
    for c in ("Heart Chakra", "Throat Chakra", "Solar Plexus Chakra"):
        assert by[c]["severity_band"] == "Moderate"
    named = {t for q in asked if q.get("named") for t in q["target_terms"]}
    assert {"Bone problems", "Uterus", "Menstrual problems"} <= named        # complaints from the note are asked
    assert not any(_re.search(r"husband'?s presence|interactions? with him", q["text"], _re.I) for q in asked)


def test_grief_that_is_still_felt_is_current_not_historical():
    svc, sid, view, script = _start(dict(NEELAM, marital_status="Widowed"))
    a = "My husband passed away 13 years ago, and certain memories still bring me sadness and a sense of loss."
    script[a] = [concept("still bring me sadness", "Grief", "emotion", currentness="historical", intensity=None),
                 concept("a sense of loss", "Loss of Control", "emotion", intensity=None)]
    out = svc.adaptive.answer(sid, view["question"]["id"], a)
    ev = {e["indicator_term"]: e for e in out["analysis"]["evidence"]}
    assert ev["Grief"]["currentness"] == "current" and ev["Grief"]["status"] != "HISTORICAL"
    assert "Loss of Control" not in ev                                  # 'sense of loss' is not 'loss of control'


def test_engine_asks_missing_intensity_before_an_area_closes():
    svc, sid, view, script = _start(NEELAM)
    script["fine"] = []
    view = svc.adaptive.answer(sid, view["question"]["id"], "fine")
    # Quadrant changed from "Physical Nature": that quadrant only opened with a term-targeted question because the
    # demographic analyzer double-counted correlated Anxiety/Fear and scored inferred risk-factor leads like words the
    # patient wrote (fixed). The behaviour under test (an intensity question before an area closes) is quadrant-independent.
    view = svc.adaptive.select_quadrant(sid, "Lifestyle")
    seen_intensity = None
    for _ in range(12):
        if view.get("status") == "FOLLOW_UPS":
            view = svc.adaptive.next(sid)
        q = view.get("question")
        if not q:
            break
        if q["purpose"] == "intensity":
            seen_intensity = q
            view = svc.adaptive.answer(sid, q["id"], "Severe")
            continue
        a = "Yes" if q["target_terms"] else "nothing much"
        script.setdefault(a, [])
        view = svc.adaptive.answer(sid, q["id"], a)
    assert seen_intensity is not None
    ev = next(e for e in svc._ctx(sid).evidence if e.evidence_id == seen_intensity["evidence_id"])
    assert ev.intensity == "Severe"


def test_one_statement_mapped_to_several_indicators_counts_once():
    svc, sid, view, script = _start(NEELAM)
    a = "I keep my feelings to myself."
    script[a] = [concept("keep my feelings to myself", "Suppressed Expression", "behaviour"),
                 concept("keep my feelings to myself", "Secretive / Withholding Information", "behaviour")]
    svc.adaptive.answer(sid, view["question"]["id"], a)
    r = next(x for x in svc.score(sid).results if x.chakra == "Throat Chakra")
    assert sum(1 for t in r.trace if t.counted) == 1
