"""Unit tests for the AI reasoning lane's grounding rules, the KB text index, the additive merge, and the
vocabulary / opening-question fixes from case study 20 (Pooja)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.engine.kb_text_index import KBTextIndex
from app.engine.llm_reasoning import AIReasoningLane

KB = "knowledge_base/ANAHAT_KnowledgeBase_v3"
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def cfg():
    return json.loads((ROOT / "config" / "llm_reasoning.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def lane(cfg):
    kb = SimpleNamespace(chakra_names=["Root Chakra", "Sacral Chakra", "Solar Plexus Chakra", "Heart Chakra", "Throat Chakra",
                                       "Third Eye Chakra", "Crown Chakra"],
                         quadrant_names=["Nature", "Lifestyle", "Diet", "Physical Nature"])
    return AIReasoningLane(kb, None, cfg, ROOT / KB)


def _ctx(answers, questions=None):
    responses = [SimpleNamespace(response_id=f"R{i}", question_id=f"Q{i}", raw_text=a) for i, a in enumerate(answers)]
    return SimpleNamespace(responses=responses, patient_state={"question_text_by_id": questions or {}}, audit=lambda *a, **k: None)


def _raw(chakra, quotes, conf=0.8, direction="Deficient", cites=None, intensity=None, iq=None):
    return {"chakras": [{"chakra": chakra, "direction": direction, "confidence": conf, "reason": "test",
                         "signs": [{"sign": f"sign {i}", "patient_quote": q, "life_area": None} for i, q in enumerate(quotes)],
                         "kb_text_support": cites or [], "intensity": intensity, "intensity_quote": iq}],
            "not_indicated": []}


# ---------------------------------------------------------------- KB text index
def test_kb_text_index_reads_the_prose_signs_the_table_does_not_have(cfg):
    ix = KBTextIndex(ROOT / KB)
    root = {e["phrase"] for e in ix.entries["Root Chakra"]}
    assert {"Cold extremities", "Chronic fatigue"} <= root
    assert not any("?" in e["phrase"] or '"' in e["phrase"] for es in ix.entries.values() for e in es)   # no question scripts
    assert not any("|" in e["phrase"] for es in ix.entries.values() for e in es)                        # no element/colour header
    syn = {k: v for k, v in cfg["sign_synonyms"].items() if not k.startswith("_")}
    assert "Cold extremities" in {s["phrase"] for s in ix.support("Root Chakra", ["cold hands"], syn)}
    assert ix.verify_citation("Root Chakra", "cold extremities")["file"].endswith("root_chakra_reasoning.md")
    assert ix.verify_citation("Root Chakra", "flying unicorns") is None
    # one shared generic word is not support
    assert not any(s["phrase"] == "blood sugar" for s in ix.support("Solar Plexus Chakra", ["low blood pressure"], {}))


# ---------------------------------------------------------------- grounding
def test_two_different_sentences_make_an_imbalance_one_is_a_minor_sign(lane):
    ctx = _ctx(["My hands are often cold. I feel dizzy when I stand up."])
    t = lane.transcript(ctx)
    two = lane.ground(_raw("Root Chakra", ["My hands are often cold", "I feel dizzy when I stand up"]), t, [])
    assert two["chakras"][0]["status"] == "imbalanced" and len(two["chakras"][0]["signs"]) == 2
    same = lane.ground(_raw("Root Chakra", ["My hands are often cold", "hands are often cold"]), t, [])
    assert same["chakras"][0]["status"] == "minor_sign"
    assert any("same sentence" in r["why"] for r in same["chakras"][0]["rejected_signs"])


def test_invented_quotes_and_denials_never_count(lane):
    ctx = _ctx(["I don't feel very anxious generally. I feel tired most days."])
    t = lane.transcript(ctx)
    out = lane.ground(_raw("Root Chakra", ["I feel unsafe and ungrounded", "I don't feel very anxious generally", "I feel tired most days"]), t, [])
    c = out["chakras"][0]
    assert c["status"] == "minor_sign" and [s["quote"] for s in c["signs"]] == ["I feel tired most days."]
    whys = {r["why"] for r in c["rejected_signs"]}
    assert any(w.startswith("quote not found") for w in whys) and any("denies" in w for w in whys)
    nothing = lane.ground(_raw("Heart Chakra", ["I feel unsafe"]), t, [])
    assert nothing["chakras"] == [] and nothing["dropped"][0]["chakra"] == "Heart Chakra"


def test_low_confidence_is_dropped_and_a_follow_up_yes_counts_as_a_sign(lane):
    ctx = _ctx(["I feel dizzy when I stand up."])
    t = lane.transcript(ctx)
    low = lane.ground(_raw("Root Chakra", ["I feel dizzy when I stand up"], conf=0.1), t, [])
    assert low["chakras"] == [] and "confidence" in low["dropped"][0]["why"]
    conf = [{"chakra": "Root Chakra", "sign": "cold hands", "verdict": "yes", "answer": "Yes, often", "quadrant": "Physical Nature"}]
    out = lane.ground(_raw("Root Chakra", ["I feel dizzy when I stand up"]), t, conf)
    assert out["chakras"][0]["status"] == "imbalanced"
    assert any(s["via"].startswith("follow-up") for s in out["chakras"][0]["signs"])
    no = [{"chakra": "Root Chakra", "sign": "cold hands", "verdict": "no", "answer": "No", "quadrant": None}]
    assert lane.ground(_raw("Root Chakra", ["I feel dizzy when I stand up"]), t, no)["chakras"][0]["status"] == "minor_sign"


def test_severity_comes_from_the_patients_words_not_the_model(lane):
    ctx = _ctx(["I feel extremely tired all the time. My hands are cold."])
    t = lane.transcript(ctx)
    out = lane.ground(_raw("Root Chakra", ["I feel extremely tired all the time", "My hands are cold"], intensity="Mild"), t, [])
    assert out["chakras"][0]["intensity"] in ("Moderate", "Severe")          # "extremely ... all the time" decides, not "Mild"
    ctx2 = _ctx(["I feel tired. My hands are cold."])
    out2 = lane.ground(_raw("Root Chakra", ["I feel tired", "My hands are cold"], intensity="Severe"), lane.transcript(ctx2), [])
    assert out2["chakras"][0]["intensity"] == "Mild"                        # nothing stated -> default, never the model's label


def test_kb_text_citations_are_verified_and_synonym_support_is_added(lane):
    ctx = _ctx(["My hands are often cold. I feel tired most days."])
    out = lane.ground(_raw("Root Chakra", ["My hands are often cold", "I feel tired most days"], cites=["Cold extremities", "made up line"]),
                      lane.transcript(ctx), [])
    phrases = {s["phrase"] for s in out["chakras"][0]["kb_text_support"]}
    assert "Cold extremities" in phrases and "made up line" not in phrases
    assert out["chakras"][0]["kb_text_supported"] is True


# ---------------------------------------------------------------- additive merge
def _card(chakra, status="BALANCED", rank=None):
    return {"chakra": chakra, "status": status, "status_label": "Balanced", "severity_band": "Balanced", "rank": rank,
            "direction_label": "", "reasons": [], "reason": "", "trace": [], "evidence": [], "minor_signals": []}


def test_merge_is_additive_kb_results_are_never_changed(lane):
    cards = [_card("Solar Plexus Chakra", "IMBALANCED_DEFICIENT", 1), _card("Root Chakra"), _card("Heart Chakra")]
    lane_result = {"chakras": [
        {"chakra": "Solar Plexus Chakra", "status": "imbalanced", "direction": "Excess", "confidence": 0.9, "reason": "r",
         "signs": [{"sign": "a", "quote": "q1"}, {"sign": "b", "quote": "q2"}], "rejected_signs": [], "kb_text_support": [],
         "kb_text_supported": False, "intensity": "Severe", "intensity_basis": []},
        {"chakra": "Root Chakra", "status": "imbalanced", "direction": "Deficient", "confidence": 0.8, "reason": "root",
         "signs": [{"sign": "cold hands", "quote": "q1"}, {"sign": "dizzy", "quote": "q2"}], "rejected_signs": [],
         "kb_text_support": [{"phrase": "Cold extremities"}], "kb_text_supported": True, "intensity": "Mild", "intensity_basis": []},
        {"chakra": "Heart Chakra", "status": "minor_sign", "direction": "Unclear", "confidence": 0.6, "reason": "h",
         "signs": [{"sign": "lonely", "quote": "q3"}], "rejected_signs": [], "kb_text_support": [], "kb_text_supported": False,
         "intensity": "Mild", "intensity_basis": []}]}
    merged = lane.merge_into_cards(cards, lane_result, {"Solar Plexus Chakra"})
    by = {c["chakra"]: c for c in cards}
    sp, root, heart = by["Solar Plexus Chakra"], by["Root Chakra"], by["Heart Chakra"]
    assert sp["status"] == "IMBALANCED_DEFICIENT" and sp["rank"] == 1 and sp["source"] == "kb+ai"      # KB wins, AI noted
    assert sp["severity_band"] == "Balanced" or sp["severity_band"] != "Severe"                        # AI never re-scores
    assert root["status"] == "IMBALANCED_AI" and root["rank"] == 2 and root["source"] == "ai"
    assert root["severity_band"] == "Mild" and root["direction_label"] == "Deficient (AI)"
    assert [t["term"] for t in root["trace"]] == ["cold hands (AI)", "dizzy (AI)"]
    assert heart["status"] == "BALANCED" and heart["minor_signals"][0]["source"] == "ai"
    assert merged == {"ai_imbalanced": ["Root Chakra"], "kb_and_ai": ["Solar Plexus Chakra"], "ai_minor": ["Heart Chakra"]}


# ---------------------------------------------------------------- case-20 vocabulary / opening fixes
def _service():
    from app.core.config import settings
    settings.adaptive_llm_enabled = False
    from app.engine import semantic_matcher
    semantic_matcher.configure(enabled=False)
    from tests.scenarios.harness import make_session
    svc, sid = make_session({}, {}, baseline=False)
    return svc


def test_skipping_meals_because_busy_is_not_anorexia_and_cold_hands_is_not_the_hands_entry():
    svc = _service()
    ac, rules = svc.answer_context, svc.adaptive.cfg["not_a_symptom"]
    assert not ac.expected_indicators("I sometimes skip meals because I get busy practicing")       # no Anorexia cue any more
    assert ac.not_a_symptom("Anorexia", "skip meals", "I sometimes skip meals because I get busy practicing.", rules)
    assert ac.not_a_symptom("Anorexia", "skip meals", "I skip meals because I am afraid of gaining weight.", rules) is None
    assert ac.not_a_symptom("Hands", "my hands are often cold", "I feel tired and my hands are often cold.", rules)
    assert ac.not_a_symptom("Hands", "my hands hurt", "My hands hurt when I write.", rules) is None
    assert [h["term"] for h in ac.expected_indicators("my hands are often cold")] == ["Hands"]      # 'cold' no longer = Colds


def test_opening_question_uses_the_patients_own_words_never_a_diagnosis_label():
    svc = _service()
    from app.engine.demographic_analyzer import build_profile
    from tests.scenarios.test_ai_reasoning_lane import POOJA, POOJA_CTX
    p = build_profile(POOJA, {}, POOJA_CTX + " Baseline: Stress 3/10, Anxiety 2/10, Mood 7/10, Energy 4/10.",
                      stages=svc.adaptive.rules.get("life_stages") or [])
    topics = svc.adaptive._concern_topics(p, 4)
    assert topics[0] == "dizziness" and "fatigue" in topics                 # in the order Pooja wrote them
    assert not {"anorexia", "anxiety", "hands"} & set(topics)
    q = svc.adaptive._opening_template(p, {"stress": 3})
    assert q.startswith("How have dizziness and fatigue been affecting your days lately")
