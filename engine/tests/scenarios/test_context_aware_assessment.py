"""The context-aware assessment architecture:
patient form -> context analyser -> chakra HYPOTHESES (never scored) -> adaptive questions ->
answer (semantic extraction | yes/no handler) -> evidence -> score -> ambiguous? -> clarification loop.
Real KB + real service; only the LLM and the vector search are scripted."""
import hashlib
import re

from app.core.config import settings
from app.core.enums import EvidenceStatus
from app.engine.patient_profile import adapt_question, parse_intake, quadrant_applicable
from tests.scenarios.harness import card, concept, cover_all_quadrants, make_session, say

ISSUE = """PATIENT ASSESSMENT INFORMATION

Age: 14
Gender: Male
Occupation: Student
MAIN CONCERNS: Addiction Recovery, Anger Management
SLEEP PATTERN: Regular (7-9 hrs)
PATIENT FORM NOTES: I get very angry when someone stops me from playing games. I cry after arguments with my mom. I find it hard to focus on studies and I go to my room and avoid talking.
"""
ATTENTION = "BEH-011"


def _started(issue=ISSUE, script=None, table=None):
    svc, sid = make_session(script or {}, table or {})
    svc.skip_opening(sid)
    svc.recommend_quadrants(sid, current_issue=issue)
    return svc, sid


def _ask(svc, sid, text, mode="normal"):
    """Register a question the way the RAG selector does (id + text), so its answer has context."""
    qid = "Q-" + hashlib.sha256(text.encode()).hexdigest()[:10]
    st = svc._ctx(sid).patient_state
    st.setdefault("question_text_by_id", {})[qid] = text
    st.setdefault("question_mode_by_id", {})[qid] = mode
    return qid


def _terms(svc, sid):
    return [(e.indicator_term, e.status, e.polarity) for e in svc._ctx(sid).evidence if not e.superseded]


# ============================================================ patient context + hypotheses
def test_intake_is_parsed_without_any_api_change():
    p = parse_intake(ISSUE)
    assert (p.age, p.life_stage, p.role) == (14, "adolescent", "student")
    assert p.concerns == ["Addiction Recovery", "Anger Management"] and p.sleep.startswith("Regular")


def test_initial_hypotheses_come_from_the_patients_own_words_and_are_capped():
    svc, sid = _started()
    view = svc.hypotheses_view(sid)
    assert view["uses_demographics_for_scoring"] is False and "NOT findings" in view["label"]
    rows = {r["chakra"]: r for r in view["hypotheses"]}
    assert all(r["status"] == "hypothesis" and r["prior"] <= 0.60 for r in rows.values())
    assert max(r["score"] for r in rows.values()) > 0.4                          # something to explore ...
    assert {f["factor"] for f in view["risk_factors"]} >= {"anger_irritability", "poor_concentration", "habit_or_addiction"}
    assert rows[view["hypotheses"][0]["chakra"]]["reasons"]                       # every number is explained


def test_age_and_gender_never_change_a_hypothesis():
    a = _started(ISSUE)
    b = _started(ISSUE.replace("Age: 14", "Age: 45").replace("Gender: Male", "Gender: Female"))
    pri = lambda s: {r["chakra"]: r["prior"] for r in s[0].hypotheses_view(s[1])["hypotheses"]}
    assert pri(a) == pri(b)                         # KB rule: demographics carry direct_chakra_weight = 0


def test_hypothesis_is_not_a_diagnosis_priors_alone_never_make_a_chakra_imbalanced():
    svc, sid = _started()
    cover_all_quadrants(svc, sid)
    res = svc.final_result(sid)
    assert res["hypotheses"] and res["hypotheses"]["hypotheses"][0]["score"] > 0.4
    assert not [c for c in res["chakras"] if c["status"].startswith("IMBALANCED") or c["status"] == "CONFLICTED"]
    assert all(c["overall_score"] == 0 for c in res["chakras"])                   # score comes from evidence only


def test_answers_update_hypotheses_confirmed_evidence_raises_and_a_denial_lowers():
    svc, sid = _started()
    base = {r["chakra"]: r["score"] for r in svc.hypotheses_view(sid)["hypotheses"]}
    t = "I get so angry whenever my sister teases me."
    svc.llm.script[t] = [concept("so angry", "anger", "emotion", intensity="Severe")]
    svc.retriever.table["anger"] = [("EMO-004", .9)]
    say(svc, sid, t, quadrant="Nature", confirm=False)
    after = {r["chakra"]: r["score"] for r in svc.hypotheses_view(sid)["hypotheses"]}
    assert after["Solar Plexus Chakra"] > base["Solar Plexus Chakra"]
    qid = _ask(svc, sid, "Do you feel anxious?")
    say(svc, sid, "No, not really", quadrant="Nature", question_id=qid, confirm=False)
    denied = {r["chakra"]: r["score"] for r in svc.hypotheses_view(sid)["hypotheses"]}
    assert denied["Root Chakra"] < after["Root Chakra"]


# ============================================================ question context + reply = evidence
def test_yes_to_a_polar_question_naming_an_indicator_is_evidence_of_that_indicator():
    svc, sid = _started()
    qid = _ask(svc, sid, "Do you feel anxious?")
    out, _ = say(svc, sid, "Yes, a lot", quadrant="Nature", question_id=qid, confirm=False)
    assert out["answer_context"]["form"] == "yes" and out["answer_context"]["recorded"] == ["Anxiety"]
    ev = next(e for e in svc._ctx(sid).evidence if e.indicator_term == "Anxiety")
    assert ev.polarity == "positive" and ev.quote == "Yes, a lot"                 # the patient's own word is kept
    assert ev.status in (EvidenceStatus.CONFIRMED, EvidenceStatus.UNRESOLVED)    # normal gating (Anxiety is chakra-ambiguous)


def test_no_is_recorded_as_absence_and_never_scores():
    svc, sid = _started()
    qid = _ask(svc, sid, "Do you feel anxious?")
    say(svc, sid, "No", quadrant="Nature", question_id=qid, confirm=False)
    assert ("Anxiety", EvidenceStatus.NEGATIVE, "negative") in _terms(svc, sid)
    cover_all_quadrants(svc, sid)
    svc.finalize_session(sid)
    assert all(c["overall_score"] == 0 for c in svc.final_result(sid)["chakras"])


def test_unsure_and_long_answers_are_left_to_normal_extraction():
    svc, sid = _started()
    qid = _ask(svc, sid, "Do you feel anxious?")
    out, _ = say(svc, sid, "I don't know", quadrant="Nature", question_id=qid, confirm=False)
    assert "Anxiety" not in [t for t, *_ in _terms(svc, sid)] and not out.get("answer_context")


def test_yes_to_a_question_naming_several_things_records_nothing_and_asks_which_one():
    svc, sid = _started()
    q = "Do you have any ongoing medical conditions such as diabetes, thyroid, or heart problems?"
    qid = _ask(svc, sid, q)
    out, _ = say(svc, sid, "Yes", quadrant="Nature", question_id=qid, confirm=False)
    assert out["answer_context"]["note"] and not _terms(svc, sid)                 # nothing invented
    nxt = svc.next_questions(sid, "Nature")["questions"][0]
    assert nxt["clarification"] is True and nxt["question"].startswith("You said yes. Which of these")
    assert "Diabetes" in nxt["question"] and "Thyroid" in nxt["question"]
    counted = svc._ctx(sid).quadrants["Nature"]["normal_question_count"]
    svc.process_response(sid, "the thyroid", nxt["id"], "Nature")
    assert svc._ctx(sid).quadrants["Nature"]["normal_question_count"] == counted  # a side step, not a normal question
    assert svc.next_questions(sid, "Nature")["questions"][0].get("clarification") is not True


def test_the_question_is_given_to_extraction_for_every_known_question():
    svc, sid = _started()
    seen = []
    original = svc.llm.extract_semantics
    svc.llm.extract_semantics = lambda text, context=None: seen.append(context) or original(text, context=context)
    qid = _ask(svc, sid, "Is it more about money or about family?")
    say(svc, sid, "money", quadrant="Nature", question_id=qid, confirm=False)
    assert seen and seen[-1].get("question") == "Is it more about money or about family?"


# ============================================================ in-flow clarification loop
def _ambiguous_session():
    t1, t2, t3 = ("I find it hard to focus on my studies.", "I have become quite pessimistic.", "I feel alone in my room.")
    script = {t1: [concept("hard to focus", "difficulty concentrating", "behaviour")],
              t2: [concept("quite pessimistic", "pessimistic", "behaviour")],
              t3: [concept("feel alone", "feeling alone", "emotion")]}
    table = {"difficulty concentrating": [(ATTENTION, .9)], "pessimistic": [("BEH-018", .9)],
             "feeling alone": [("EMO-013", .9)]}
    svc, sid = _started(script=script, table=table)
    for t in (t1, t2, t3):
        say(svc, sid, t, quadrant="Nature", confirm=False)
    return svc, sid


def test_ambiguous_finding_is_clarified_inside_the_normal_question_flow():
    svc, sid = _ambiguous_session()
    nxt = svc.next_questions(sid, "Nature")["questions"][0]
    assert nxt["clarification"] is True and "You mentioned" in nxt["question"]
    assert not re.search("chakra", nxt["question"], re.I)
    before = svc._ctx(sid).quadrants["Nature"]["normal_question_count"]
    r = svc.process_response(sid, "I don't know", nxt["id"], "Nature")
    assert r["clarification"]["status"] == "UNCLEAR"
    assert svc._ctx(sid).quadrants["Nature"]["normal_question_count"] == before       # never one of the 3 normal questions
    assert [e for e in svc._ctx(sid).evidence if e.status == EvidenceStatus.UNRESOLVED]   # still unresolved: nothing guessed


def test_at_most_two_clarifications_in_a_row_then_a_normal_question_then_clarification_again():
    svc, sid = _ambiguous_session()
    kinds = []
    for _ in range(4):
        q = svc.next_questions(sid, "Nature")["questions"][0]
        kinds.append(bool(q.get("clarification")))
        if q.get("clarification"):
            svc.process_response(sid, "I don't know", q["id"], "Nature")
        else:
            break
    assert kinds[:2] == [True, True] and kinds[2] is False                          # the flow never gets swamped
    after = svc.next_questions(sid, "Nature")["questions"][0]
    assert after.get("clarification") is True                                        # and the loop continues


def test_refetching_the_same_clarification_does_not_use_up_the_allowance_or_change_the_question():
    svc, sid = _ambiguous_session()
    first = svc.next_questions(sid, "Nature")["questions"][0]
    again = svc.next_questions(sid, "Nature")["questions"][0]
    third = svc.next_questions(sid, "Nature")["questions"][0]
    assert first["id"] == again["id"] == third["id"]


def test_clarification_runs_until_clarified_then_the_chakra_ranking_reflects_it():
    svc, sid = _ambiguous_session()
    answers = {"RCD-34": "I lose focus when I need to speak, explain or communicate.",
               "RCD-38": "Everything feels flat and heavy and hard to enjoy.",
               "RCD-32": "I want to connect but it is hard to speak up and reach out."}
    guard = 0
    while guard < 12:
        guard += 1
        q = svc.clarification_next(sid)
        if q["status"] == "NONE":
            break
        svc.process_response(sid, answers[q["key"]], q["question_id"], None)
    assert guard < 12 and svc.clarification.summary(svc._ctx(sid))["pending"] == 0
    cover_all_quadrants(svc, sid)
    svc.finalize_session(sid)
    res = svc.final_result(sid)
    assert card(res, "Throat Chakra")["status"].startswith("IMBALANCED")


# ============================================================ applicability + wording
def test_profession_is_removed_for_a_young_child_and_kept_for_a_teenager():
    child = parse_intake("Age: 7\nOccupation: Student")
    teen = parse_intake("Age: 14\nOccupation: Student")
    assert quadrant_applicable(child, "Profession")[0] is False and quadrant_applicable(teen, "Profession")[0] is True
    assert quadrant_applicable(child, "Family")[0] is True
    svc, sid = _started("Age: 7\nOccupation: Student\nMAIN CONCERNS: Anger")
    svc._recommend_quadrants_raw = lambda *a, **k: [{"quadrant": "Profession"}, {"quadrant": "Family"}]
    rec = svc.recommend_quadrants(sid)
    assert [r["quadrant"] for r in rec] == ["Family"]
    assert "Profession" in svc._ctx(sid).patient_state["inapplicable_quadrants"]


def test_question_wording_is_adapted_to_the_patients_role_without_changing_its_meaning():
    teen = parse_intake("Age: 14\nOccupation: Student")
    assert adapt_question("When work gets stressful, what do you usually do to cope?", teen, "Profession") == \
        "When studies get stressful, what do you usually do to cope?"
    assert "work" not in adapt_question("How would you rate your work-life balance right now?", teen, "Profession")
    assert adapt_question("When work gets stressful, what do you do?", teen, "Family") == "When work gets stressful, what do you do?"
    retired = parse_intake("Age: 68\nOccupation: Retired")
    assert "career" not in adapt_question("Are you satisfied with your career?", retired, "Profession").lower()
    adult = parse_intake("Age: 35\nOccupation: Engineer")
    assert adapt_question("When work gets stressful, what do you do?", adult, "Profession") == "When work gets stressful, what do you do?"


def test_the_served_question_text_is_the_adapted_text_so_the_answer_is_read_in_that_context():
    svc, sid = _started()
    page = svc.select_quadrant(sid, "Profession")
    q = page["questions"][0]
    stored = svc._ctx(sid).patient_state["question_text_by_id"][q["id"]]
    assert stored == q["question"]
    if "original_question" in q:
        assert q["original_question"] != q["question"] and not re.search(r"\bwork\b", q["question"], re.I)


def test_the_quote_gate_still_rejects_a_two_letter_fragment_of_a_longer_answer():
    from app.services.assessment_service import quote_is_verbatim
    assert quote_is_verbatim("No", "No") and quote_is_verbatim("Yes, a lot", "Yes, a lot")
    assert not quote_is_verbatim("I have no idea what to do", "no")      # fragment of a longer answer
    assert not quote_is_verbatim("It is not so bad", "so")


def test_the_waiting_adaptive_question_resumes_after_a_clarification(monkeypatch):
    from tests.unit.test_dynamic_questions import BROTHER, ANXIOUS, FakeGenerator, ok
    from tests.unit.test_therapist_question_and_intensity import ANSWER, Q, unheard
    monkeypatch.setattr(settings, "dynamic_questions_enabled", True)
    svc, sid = make_session({BROTHER: [ANXIOUS], ANSWER: [unheard("Severe")]}, {})
    svc.dynamic._generator = FakeGenerator(ok())
    svc.submit_opening_response(sid, BROTHER)
    waiting = svc.select_quadrant(sid, "Family")["questions"][0]
    tq = svc.register_therapist_question(sid, Q, "Family")
    svc.process_response(sid, ANSWER, tq["id"], "Family")           # an ambiguous finding appears
    served = []
    for _ in range(4):
        q = svc.next_questions(sid, "Family")["questions"][0]
        served.append(bool(q.get("clarification")))
        if not q.get("clarification"):
            break
        svc.process_response(sid, "I don't know", q["id"], "Family")
    assert served[0] is True and served[-1] is False       # clarified first (at most twice in a row) ...
    assert q["id"] == waiting["id"]                         # ... then the waiting adaptive question is back, unchanged
