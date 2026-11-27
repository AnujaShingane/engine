"""Regression tests for the IVF / condition-recognition audit (see docs/ANAHAT_ROOT_CAUSE_AUDIT.md).

Deterministic unit tests: real KB, real config, real analyzer. No LLM, embedding model or Qdrant server is used here.
Tests in the last section use an IN-MEMORY Qdrant with a toy hashing embedder to exercise payload/id/idempotency only;
they are NOT a BGE-M3 semantic-retrieval test."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

from app.core.config import settings
from app.engine import condition_concepts
from app.engine.answer_context import AnswerContext
from app.engine.demographic_analyzer import DemographicAnalyzer, _load_json, build_profile
from app.engine.grounding import CONFIRMED, PROVISIONAL, REJECTED, ground_candidate, is_phrase_cue, phrase_cue_hits
from app.engine.hypothesis_engine import HypothesisEngine
from app.knowledge.indicator_repository import IndicatorRepository
from app.knowledge.loader import KnowledgeBase

ROOT = Path(__file__).resolve().parents[2]
IVF = "I am going through IVF and feel anxious and tired"
ANX = "I feel anxious and tired"
INF = "I cannot conceive, infertility, very stressed"


@pytest.fixture(scope="module")
def world():
    kb = KnowledgeBase().load_directory(settings.kb_path)
    ind = IndicatorRepository(kb)
    ac = AnswerContext(kb, ind)
    he = HypothesisEngine(kb, ind)
    rules = _load_json(settings.demographic_rules_path, {})
    cfg = _load_json(settings.adaptive_config_path, {})
    return kb, ind, ac, he, rules, cfg


def _analyze(world, text, cfg_override=None):
    kb, ind, ac, he, rules, cfg = world
    cfg = json.loads(json.dumps(cfg))
    for k, v in (cfg_override or {}).items():
        cfg.setdefault("hypothesis", {})[k] = v
    an = DemographicAnalyzer(kb, ind, ac, he, rules=rules, cfg=cfg)
    return an.analyze(build_profile({"other_concern": text}, stages=rules.get("life_stages")))


def _terms(res, chakra):
    return res["hypotheses"][chakra]["terms"]


# ---- 1-4 condition recognition ------------------------------------------------------------------------------
def test_infertility_wording_reaches_the_supported_sacral_mapping(world):
    res = _analyze(world, INF)
    assert res["ranked"][0]["chakra"] == "Sacral Chakra"
    assert _terms(res, "Sacral Chakra") == ["Sterility"]
    kb = world[0]
    ster = [i for i in kb.indicators if i.term == "Sterility"]
    assert ster and {i.chakra for i in ster} == {"Sacral Chakra"} and {i.state_raw for i in ster} == {"Deficient"}


def test_ivf_wording_resolves_to_the_fertility_concept_as_a_related_condition(world):
    leads = _analyze(world, IVF)["patient_word_leads"]
    ivf = [l for l in leads if l["term"] == "Sterility"]
    assert ivf and ivf[0]["matched"] == "ivf" and ivf[0]["condition_concept"] == "fertility_treatment"


@pytest.mark.parametrize("phrase", ["I am infertile", "we have infertility", "I can't conceive", "I cannot conceive",
                                    "unable to conceive", "difficulty conceiving", "trouble conceiving"])
def test_direct_infertility_phrasings_normalise_to_sterility(world, phrase):
    ac = world[2]
    assert [n["term"] for n in ac.expected_indicators(phrase)] == ["Sterility"]


@pytest.mark.parametrize("concept", ["infertility", "Infertile", "unable to conceive", "difficulty conceiving"])
def test_live_concept_normalisation_reaches_sterility(world, concept):
    matches, how = world[1].find_for_concept(concept)
    assert {m.term for m in matches} == {"Sterility"} and how == "kb_grounded_alias"


@pytest.mark.parametrize("concept", ["IVF", "in vitro fertilization", "pregnancy", "miscarriage", "trying to conceive",
                                     "fertility treatment"])
def test_related_but_not_equivalent_wording_is_not_silently_mapped(world, concept):
    assert world[1].find_for_concept(concept)[0] == []


@pytest.mark.parametrize("text", ["I had a miscarriage last year", "we are trying to conceive", "I am pregnant and worried"])
def test_ambiguous_reproductive_wording_creates_no_lead_but_is_reported_for_clarification(world, text):
    res = _analyze(world, text)
    assert all(l["term"] != "Sterility" for l in res["patient_word_leads"])
    assert _terms(res, "Sacral Chakra") == []
    assert res["clarification_needed"] and res["clarification_needed"][0]["concept"] == "reproductive_history_ambiguous"


def test_negated_condition_wording_is_not_a_lead(world):
    res = _analyze(world, "I am not going through IVF, just anxious")
    assert all(l["term"] != "Sterility" for l in res["patient_word_leads"])


# ---- 5-9 ranking / hypotheses --------------------------------------------------------------------------------
def test_ivf_changes_the_hypotheses_compared_with_anxiety_and_fatigue_alone(world):
    a, b = _analyze(world, IVF), _analyze(world, ANX)
    assert [s["chakra"] for s in a["suspected"]] != [s["chakra"] for s in b["suspected"]]
    assert "Sacral Chakra" in [s["chakra"] for s in a["suspected"]]
    assert "Sacral Chakra" not in [s["chakra"] for s in b["suspected"]]


def test_sacral_ranks_first_for_ivf_under_the_primary_concern_policy(world):
    res = _analyze(world, IVF)
    assert res["ranked"][0]["chakra"] == "Sacral Chakra" and res["suspected"][0]["chakra"] == "Sacral Chakra"
    assert res["primary_concern_chakras"] == ["Sacral Chakra"]


def test_policy_changes_order_only_never_a_score(world):
    on = _analyze(world, IVF, {"primary_concern_priority": True})
    off = _analyze(world, IVF, {"primary_concern_priority": False})
    assert {c: h["prior"] for c, h in on["hypotheses"].items()} == {c: h["prior"] for c, h in off["hypotheses"].items()}
    assert off["ranked"][0]["chakra"] == "Solar Plexus Chakra"            # honest score order without the policy
    assert off["primary_concern_chakras"] == []


def test_anxiety_alone_never_generates_a_fertility_hypothesis(world):
    res = _analyze(world, ANX)
    assert _terms(res, "Sacral Chakra") == [] and all(l["term"] != "Sterility" for l in res["patient_word_leads"])
    assert res["primary_concern_chakras"] == []


def test_root_and_heart_get_no_fertility_specific_hypothesis(world):
    res = _analyze(world, "I am going through IVF")
    assert _terms(res, "Root Chakra") == [] and _terms(res, "Heart Chakra") == []
    assert res["hypotheses"]["Heart Chakra"]["prior"] == res["hypotheses"]["Root Chakra"]["prior"] == 0.08  # baseline


def test_a_condition_is_a_hypothesis_not_evidence(world):
    res = _analyze(world, IVF)
    assert res["hypotheses"]["Sacral Chakra"]["evidence_boost"] == 0.0
    assert not res.get("evidence")


def test_primary_concern_survives_generic_emotions(world):
    for text in (IVF, "I am anxious, tired, overthinking, worried about money and IVF"):
        assert _analyze(world, text)["suspected"][0]["chakra"] == "Sacral Chakra"


# ---- confirmed defects (regressions) -------------------------------------------------------------------------
def test_low_libido_reaches_the_sacral_indicator_not_blood_pressure(world):
    got = {n["term"] for n in world[2].expected_indicators("low libido")}
    assert "Frigidity" in got and "Blood Pressure, Low" not in got


@pytest.mark.parametrize("text", ["I have low mood", "I am low on money", "I have lots of energy", "I have friends"])
def test_phrase_cues_no_longer_collapse_into_generic_words(world, text):
    assert world[2].expected_indicators(text) == []


@pytest.mark.parametrize("text,term", [("my bp is low", "Blood Pressure, Low"), ("I have no energy", "Fatigue"),
                                       ("I have no friends", "Loneliness / Social Isolation")])
def test_phrase_cues_still_match_the_whole_phrase(world, text, term):
    assert term in {n["term"] for n in world[2].expected_indicators(text)}


def test_grounding_uses_phrase_cues_as_phrases():
    assert is_phrase_cue("low bp") and not is_phrase_cue("low blood pressure")
    assert phrase_cue_hits("my bp is low", "Blood Pressure, Low") == ["bp is low"]
    assert phrase_cue_hits("I feel low", "Blood Pressure, Low") == []


def test_inferred_risk_factor_leads_do_not_outweigh_words_the_patient_wrote(world):
    inferred = _analyze(world, ANX)["hypotheses"]["Third Eye Chakra"]["prior"]      # Overthinking inferred from "anxious"
    named = _analyze(world, "I overthink everything")["hypotheses"]["Third Eye Chakra"]["prior"]
    assert inferred < named


def test_correlated_terms_count_once(world):
    res = _analyze(world, "I feel tired")
    h = res["hypotheses"]["Solar Plexus Chakra"]
    assert set(h["terms"]) == {"Fatigue", "Chronic Fatigue"}
    cfg = world[5]["hypothesis"]
    single = cfg["baseline_prior"] + (cfg["prior_cap"] - cfg["baseline_prior"]) * (1 - math.exp(-1.2 * cfg["patient_words_weight"]))
    assert h["prior"] == round(single, 3)


# ---- grounding: a related condition can never confirm ---------------------------------------------------------
def _g(quote, concept, domain, match):
    return ground_candidate(concept={"evidence_quote": quote, "concept": concept, "domain": domain}, term="Sterility",
                            indicator_domain="symptom", validator_match=match, similarity=0.8)


def test_ivf_alone_is_provisional_never_confirmed_even_if_the_validator_says_exact():
    assert _g("I am going through IVF", "IVF", "context", "exact").verdict == PROVISIONAL


def test_validator_none_still_rejects_ivf():
    assert _g("I am going through IVF", "IVF", "context", "none").verdict == REJECTED


def test_stated_infertility_can_be_confirmed():
    assert _g("we have been told we have infertility", "infertility", "symptom", "exact").verdict == CONFIRMED


def test_ivf_does_not_make_unrelated_indicators_provisional():
    d = ground_candidate(concept={"evidence_quote": "going through IVF", "concept": "IVF", "domain": "context"},
                         term="Fatigue", indicator_domain="symptom", validator_match="exact", similarity=0.8)
    assert d.verdict == REJECTED


# ---- knowledge / config integrity -----------------------------------------------------------------------------
@pytest.mark.parametrize("term,chakra,state", [("Sterility", "Sacral Chakra", "Deficient"),
                                               ("Frigidity", "Sacral Chakra", "Deficient"),
                                               ("Menstrual problems", "Sacral Chakra", None),
                                               ("Uterus", "Sacral Chakra", None),
                                               ("Anxiety", "Root Chakra", "Deficient")])
def test_selected_source_mappings_are_reachable_in_the_kb(world, term, chakra, state):
    rows = [i for i in world[0].indicators if i.term == term]
    assert rows and chakra in {r.chakra for r in rows}
    if state:
        assert state in {r.state_raw for r in rows if r.chakra == chakra}


def test_condition_concepts_reference_real_kb_terms_and_never_invent_chakras(world):
    cfg = json.loads((ROOT / "config/condition_concepts.json").read_text("utf-8"))
    kb_terms = {i.term for i in world[0].indicators}
    for cid, c in cfg["concepts"].items():
        assert set(c["indicators"]) <= kb_terms, cid
        assert "chakra" not in c and "chakras" not in c, f"{cid}: chakra links must come from the KB only"
        if c["relationship"] == "ambiguous_related":
            assert c["indicators"] == []


def test_vocabulary_audit_reports_gaps_and_the_known_orphan():
    sys.path.insert(0, str(ROOT / "scripts"))
    import audit_vocabulary_coverage as a
    rep = a.audit()
    assert rep["kb_terms"] > 100 and rep["terms_without_vocabulary"]          # missing coverage is REPORTED
    assert rep["orphan_vocabulary_keys"] == ["depression"]                   # open item: needs therapist mapping decision
    assert "Sterility" not in rep["terms_without_vocabulary"]


def test_all_seven_chakra_identifiers_are_correct(world):
    master = json.loads((ROOT / "knowledge_base/ANAHAT_KnowledgeBase_v3/structured/chakra_master.json").read_text("utf-8"))["chakras"]
    expected = [(1, "Root Chakra", "Muladhara"), (2, "Sacral Chakra", "Swadhisthana"), (3, "Solar Plexus Chakra", "Manipura"),
                (4, "Heart Chakra", "Anahata"), (5, "Throat Chakra", "Vishuddha"), (6, "Third Eye Chakra", "Ajna"),
                (7, "Crown Chakra", "Sahasrara")]
    got = [(c["chakra_id"], c["name"], c["sanskrit"].split("(")[0].strip()) for c in master]
    assert [(i, n) for i, n, _ in got] == [(i, n) for i, n, _ in expected]
    assert [n for _, n, _ in expected] == list(world[0].chakra_names)
    named = {i.chakra for i in world[0].indicators} & set(world[0].chakra_names)
    assert named == set(world[0].chakra_names)        # every chakra is reachable; non-chakra labels (e.g. "varies") are source data


def test_scoring_constants_match_the_documented_specification():
    r = json.loads((ROOT / "config/scoring_rules.json").read_text("utf-8"))
    flat = json.dumps(r)
    for needle in ('"Strong": 1.0', '"Medium": 0.6', '"Weak": 0.3', '"Mild": 0.4', '"Moderate": 0.7', '"Severe": 1.0'):
        assert needle in flat.replace(": ", ": "), needle


# ---- index / ingestion (toy embedder, in-memory Qdrant: NOT BGE-M3) -------------------------------------------
def _toy_embed(text, dim=4096):
    import hashlib
    import re as _re
    v = [0.0] * dim
    for w in _re.findall(r"[a-z]+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


@pytest.fixture(scope="module")
def built_index():
    pytest.importorskip("qdrant_client")
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_indicator_qdrant as b
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams
    _, entries = b.load_indicator_kb()
    b.validate_entries(entries)
    client = QdrantClient(":memory:")
    client.create_collection("t", vectors_config=VectorParams(size=4096, distance=Distance.COSINE))

    def ingest():
        client.upsert("t", points=[PointStruct(id=b.qdrant_point_id(e["id"]), vector=_toy_embed(b.build_retrieval_text(e)),
                                               payload=b.build_payload(e, b.build_retrieval_text(e))) for e in entries])
    ingest()
    return b, client, entries, ingest


def test_repeated_ingestion_creates_no_duplicates(built_index):
    b, client, entries, ingest = built_index
    n = client.count("t").count
    ingest(); ingest()
    assert client.count("t").count == n == len({b.qdrant_point_id(e["id"]) for e in entries})


def test_one_indicator_record_keeps_condition_chakra_state_and_source_together(built_index):
    b, client, entries, _ = built_index
    e = next(x for x in entries if x["id"] == "SYM-117")
    p = b.build_payload(e, b.build_retrieval_text(e))
    assert p["term"] == "Sterility" and p["chakra"] == ["Sacral Chakra"] and p["state"] == "Deficient" and p["source"]


@pytest.mark.parametrize("query", ["infertility", "can't conceive, infertile", "IVF fertility treatment"])
def test_toy_lexical_retrieval_returns_the_sterility_record(built_index, query):
    """Lexical toy embedder: proves the record text/payload path, not semantic quality (needs live BGE-M3)."""
    _, client, _, _ = built_index
    hits = client.query_points("t", query=_toy_embed(query), limit=3).points
    assert "Sterility" in [h.payload["term"] for h in hits]


def test_ingestion_does_not_write_to_the_canonical_kb():
    import subprocess
    kb = ROOT / "knowledge_base"
    before = {p: p.stat().st_mtime_ns for p in kb.rglob("*") if p.is_file()}
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_indicator_qdrant as b
    b.build_retrieval_text(b.load_indicator_kb()[1][0])
    assert before == {p: p.stat().st_mtime_ns for p in kb.rglob("*") if p.is_file()}
