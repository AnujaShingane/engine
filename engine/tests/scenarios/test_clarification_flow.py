"""Chakra clarification asked like an assessment question: one question at a time, answered through the
normal response route, new wording until the finding is clarified, therapist decides only after repeated
unclear answers. Real KB + real service; only the LLM and the vector search are scripted."""
import re

from app.core.enums import EvidenceStatus
from tests.scenarios.harness import card, concept, cover_all_quadrants, make_session, say

ATTENTION, DEJECTED, LONELY, ISOLATED = "BEH-011", "BEH-018", "EMO-013", "BEH-009"
T_FOCUS = "I find it very hard to focus on my studies lately."
T_NEG = "I have become quite pessimistic these days."
T_ALONE = "Sometimes I feel alone when I stay in my room."


def _session():
    script = {
        T_FOCUS: [concept("hard to focus on my studies", "difficulty concentrating", "behaviour", intensity="Moderate")],
        T_NEG: [concept("quite pessimistic", "pessimistic", "behaviour", intensity="Moderate")],
        T_ALONE: [concept("feel alone", "feeling alone", "emotion", intensity="Moderate")],
    }
    table = {"difficulty concentrating": [(ATTENTION, .9)], "pessimistic": [(DEJECTED, .9)],
             "feeling alone": [(LONELY, .9), (ISOLATED, .85)]}
    svc, sid = make_session(script, table)
    for t in (T_FOCUS, T_NEG, T_ALONE):
        say(svc, sid, t, confirm=False)
    cover_all_quadrants(svc, sid)
    return svc, sid


def _answer(svc, sid, q, text):
    return svc.process_response(sid, text, q["question_id"], None)


def _ev(svc, sid, iid):
    return next(e for e in svc._ctx(sid).evidence if e.canonical_indicator_id == iid)


def test_ambiguous_findings_start_unresolved_and_balanced_is_not_shown_as_plain_balanced():
    svc, sid = _session()
    assert {e.status for e in svc._ctx(sid).evidence} == {EvidenceStatus.UNRESOLVED}
    res = svc.final_result(sid)
    throat = card(res, "Throat Chakra")
    assert throat["status"] == "BALANCED" and "awaiting clarification" in throat["status_label"]
    assert res["open_items"]["clarification"]["pending"] == 3          # one question per KB pattern, not per term


def test_one_question_per_pattern_even_when_two_terms_share_it():
    svc, sid = _session()
    seen = []
    for _ in range(3):
        q = svc.clarification_next(sid)
        assert q["status"] == "QUESTION"
        seen.append(q["key"])
        if q["key"] == "RCD-32":
            assert set(q["terms"]) == {"Loneliness / Social Isolation", "Feeling Isolated"}
        # resolve it with a clear answer so the queue advances
        answers = {"RCD-34": "My mind wanders and there are too many thoughts.",
                   "RCD-38": "Everything feels flat and heavy and hard to enjoy.",
                   "RCD-32": "I want to connect but it is hard to speak up and reach out."}
        _answer(svc, sid, q, answers[q["key"]])
    assert sorted(seen) == ["RCD-32", "RCD-34", "RCD-38"] and svc.clarification_next(sid)["status"] == "NONE"


def test_question_is_asked_like_an_assessment_question_in_the_patients_context():
    svc, sid = _session()
    q = svc.clarification_next(sid)
    assert q["status"] == "QUESTION" and q["question"].endswith("?")
    assert not q["question"].startswith(("You mentioned", "You said"))   # stands on its own (therapist request)
    assert not re.search(r"chakra", q["question"], re.I)                 # never chakra words to the patient
    again = svc.clarification_next(sid)                                  # idempotent until answered
    assert again["question_id"] == q["question_id"]
    ctx = svc._ctx(sid)
    assert ctx.patient_state["question_text_by_id"][q["question_id"]] == q["question"]
    assert ctx.patient_state["question_mode_by_id"][q["question_id"]] == "clarification"


def test_unclear_answer_generates_a_new_differently_worded_question_until_clarified():
    svc, sid = _session()
    asked = []
    q = svc.clarification_next(sid)
    key = q["key"]
    asked.append(q["question"])
    for attempt in (1, 2):                                               # two unclear answers in a row
        r = _answer(svc, sid, q, "I don't know")
        assert r["clarification"]["status"] == "UNCLEAR" and r["clarification"]["will_ask_again"]
        assert _ev(svc, sid, ATTENTION).status == EvidenceStatus.UNRESOLVED     # nothing guessed
        q = svc.clarification_next(sid)
        assert q["status"] == "QUESTION" and q["key"] == key and q["attempt"] == attempt + 1
        assert q["question"] not in asked                                # fresh wording every time
        asked.append(q["question"])
    assert any("Which of these feels closer" in a for a in asked)        # the contrast question is part of the ladder
    r = _answer(svc, sid, q, "My mind wanders and there are too many thoughts in my head.")
    assert r["clarification"]["status"] == "RESOLVED"
    ev = _ev(svc, sid, ATTENTION)
    assert ev.status == EvidenceStatus.RESOLVED_AFTER_CLARIFICATION and ev.selected_chakra == "Third Eye Chakra"


def test_answer_is_matched_only_to_kb_options_and_ties_stay_unresolved():
    svc, sid = _session()
    pattern = next(i for i in svc.clarification.pending(svc._ctx(sid)) if i["key"] == "RCD-34")["pattern"]
    assert svc.clarification.map_answer(pattern, "I lose focus when I have to speak or explain things")[0] == "Throat Chakra"
    assert svc.clarification.map_answer(pattern, "Too many thoughts, my mind wanders")[0] == "Third Eye Chakra"
    assert svc.clarification.map_answer(pattern, "I like football")[0] is None
    assert svc.clarification.map_answer(pattern, "not sure")[0] is None


def test_clarification_answer_is_a_side_step_and_does_not_touch_the_stage_or_quadrants():
    svc, sid = _session()
    ctx = svc._ctx(sid)
    stage, before = ctx.stage, {k: list(v.get("answered_question_ids", [])) for k, v in ctx.quadrants.items()}
    q = svc.clarification_next(sid)
    r = _answer(svc, sid, q, "I don't know")
    assert ctx.stage == stage and r.get("therapist_question") is True
    assert {k: list(v.get("answered_question_ids", [])) for k, v in ctx.quadrants.items()} == before
    assert any(resp.question_id == q["question_id"] for resp in ctx.responses)    # answer stays in the transcript


def test_after_max_attempts_the_therapist_chooses_and_the_finding_resolves():
    svc, sid = _session()
    q = svc.clarification_next(sid)
    key = q["key"]
    for _ in range(4):
        _answer(svc, sid, q, "I'm not sure")
        q = svc.clarification_next(sid)
        if q["status"] != "QUESTION":
            break
    assert q["status"] == "THERAPIST_CHOICE" and q["key"] == key
    assert {o["chakra"] for o in q["options"]} == {"Throat Chakra", "Third Eye Chakra"}
    out = svc.clarification_choose(sid, key, "Throat Chakra", "therapist judgement")
    assert out["status"] == "RESOLVED" and _ev(svc, sid, ATTENTION).selected_chakra == "Throat Chakra"
    try:
        svc.clarification_choose(sid, "RCD-38", "Heart Chakra")
        raise AssertionError("a chakra outside the KB options must be rejected")
    except ValueError:
        pass


def test_therapist_can_leave_a_finding_unresolved_on_the_record():
    svc, sid = _session()
    q = svc.clarification_next(sid)
    out = svc.clarification_choose(sid, q["key"], None, "patient could not say")
    assert out["status"] == "LEFT_UNRESOLVED"
    assert q["key"] not in [i["key"] for i in svc.clarification.pending(svc._ctx(sid))]
    assert any(a["event"] == "CLARIFICATION_LEFT_UNRESOLVED" for a in svc._ctx(sid).audit_events)


def test_when_everything_is_clarified_the_result_reflects_the_clarified_chakras():
    svc, sid = _session()
    before = svc.final_result(sid)
    assert card(before, "Throat Chakra")["status"] == "BALANCED"
    answers = {"RCD-34": "I lose focus when I need to speak, explain or communicate.",
               "RCD-38": "Everything feels flat and heavy and hard to enjoy.",
               "RCD-32": "I want to connect but it is hard to speak up and reach out."}
    while True:
        q = svc.clarification_next(sid)
        if q["status"] == "NONE":
            break
        _answer(svc, sid, q, answers[q["key"]])
    after = svc.final_result(sid)
    assert after["open_items"]["clarification"]["pending"] == 0
    assert card(after, "Throat Chakra")["status"].startswith("IMBALANCED")           # focus + isolation clarified to Throat
    assert card(after, "Sacral Chakra")["overall_score"] > card(before, "Sacral Chakra")["overall_score"]
    ranks = [c["rank"] for c in after["chakras"] if c["rank"]]
    assert ranks == sorted(ranks) and ranks[0] == 1
