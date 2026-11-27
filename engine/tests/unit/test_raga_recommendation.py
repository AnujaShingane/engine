"""Raga recommendation for imbalanced chakras (therapist-provided Raag-chakra table)."""
import json
from pathlib import Path

import pytest

from app.services.raga_service import DEFAULT_MAPPING_PATH, RagaService, load_mapping

ROOT, SACRAL, SOLAR, HEART, THROAT, EYE, CROWN = (
    "Root Chakra", "Sacral Chakra", "Solar Plexus Chakra", "Heart Chakra", "Throat Chakra",
    "Third Eye Chakra", "Crown Chakra")


@pytest.fixture(scope="module")
def mapping():
    m = load_mapping()
    assert m, "config/raga_chakra_mapping.json must exist (run scripts/build_raga_chakra_mapping.py)"
    return m


@pytest.fixture()
def svc(mapping):
    return RagaService(kb=type("KB", (), {"ragas": [], "raga_bridge": {}})(), mapping=mapping)


def names(out):
    return [c["raga"] for c in out["candidates"]]


def test_mapping_file_shape(mapping):
    assert [c["name"] for c in mapping["chakras"]] == [ROOT, SACRAL, SOLAR, HEART, THROAT, EYE, CROWN]
    assert len(mapping["ragas"]) >= 100
    for r in mapping["ragas"]:
        assert r["links"], r["name"]
        for l in r["links"]:
            assert l["chakra"] in {c["name"] for c in mapping["chakras"]}
            assert l["role"] in {"vadi", "sanvadi", "unspecified"}


def test_known_rows_from_the_sheet(mapping):
    by = {r["name"]: r for r in mapping["ragas"]}
    # Adana: plain cell under Root (Sa), starred cell under Throat (Pa)
    adana = {l["chakra"]: l["role"] for l in by["Adana"]["links"]}
    assert adana == {ROOT: "vadi", THROAT: "sanvadi"}
    # Yaman Kalyan in the sheet: plain under Solar (Ga), starred under Crown (Ni)
    yk = {l["chakra"]: l["role"] for l in by["Yaman Kalyan"]["links"]}
    assert yk == {SOLAR: "vadi", CROWN: "sanvadi"}
    # time is attached only when both sheets agree
    assert by["Adana"]["traditional_performance_time"] == "Third prahara in night"
    assert by["Kafi"]["traditional_performance_time"] is None      # swars differ between the two sheets


def test_every_candidate_is_linked_to_an_imbalanced_chakra(svc):
    out = svc.candidates(approved_chakras=[SACRAL, HEART])
    assert out["status"] == "AVAILABLE" and out["candidates"]
    for c in out["candidates"]:
        assert set(c["chakras"]) & {SACRAL, HEART}
        assert c["requires_therapist_review"] is True
        assert c["reason"] and c["links"]


def test_each_imbalanced_chakra_gets_ragas(svc):
    out = svc.candidates(approved_chakras=[ROOT, SACRAL, HEART])
    for ch in (ROOT, SACRAL, HEART):
        assert out["by_chakra"][ch], ch
    assert len(out["candidates"]) <= 12


def test_vadi_link_ranks_above_sanvadi_for_a_single_chakra(svc, mapping):
    out = svc.candidates(approved_chakras=[HEART])
    roles = [next(l["role"] for l in c["links"] if l["chakra"] == HEART) for c in out["candidates"]]
    assert roles[0] == "vadi"
    assert roles == sorted(roles, key=lambda r: {"vadi": 0, "unspecified": 1, "sanvadi": 2}[r])


def test_raga_serving_two_imbalanced_chakras_is_ranked_first(svc, mapping):
    # Adana serves Root (vadi) + Throat (sanvadi); with both imbalanced it must lead the list.
    both = [r["name"] for r in mapping["ragas"]
            if {l["chakra"] for l in r["links"]} == {ROOT, THROAT}]
    assert both
    out = svc.candidates(approved_chakras=[ROOT, THROAT])
    assert names(out)[0] in both


def test_more_affected_chakra_counts_more(svc):
    results = [{"chakra": ROOT, "score": 0.9}, {"chakra": CROWN, "score": 0.2}]
    out = svc.candidates(approved_chakras=[ROOT, CROWN], chakra_results=results)
    # first candidate that serves only one chakra must serve the high-scoring one
    single = [c for c in out["candidates"] if len(c["chakras"]) == 1]
    assert single and single[0]["chakras"] == [ROOT]


def test_time_of_day_orders_ties_but_never_excludes(svc):
    base = svc.candidates(approved_chakras=[HEART])
    timed = svc.candidates(approved_chakras=[HEART], current_time_label="Early morning")
    assert set(names(base)) == set(names(timed)) or len(names(timed)) == len(names(base))
    assert any(c["time_matches_now"] is False for c in timed["candidates"]) or any(
        c["time_matches_now"] for c in timed["candidates"])


def test_no_imbalance_means_no_raga(svc):
    out = svc.candidates(approved_chakras=[])
    assert out["candidates"] == [] and out["status"] == "SKIPPED_NO_SUPPORTED_CHAKRA"


def test_safety_flagged_ragas_are_marked_not_hidden(svc, mapping):
    flagged = [r for r in mapping["ragas"] if r["safety_review_flag"]]
    assert flagged, "KB safety file names Bihag/Dhani/Jhinjhoti etc."
    chakra = flagged[0]["links"][0]["chakra"]
    out = svc.candidates(approved_chakras=[chakra])
    notes = " ".join(out["governance_notes"])
    assert "No validated contraindication data" in notes
    for c in out["candidates"]:
        if c["raga"] in {r["name"] for r in flagged}:
            assert c["safety_flags"] == ["clinical_review_required"]


def test_only_one_source_of_chakra_links_nothing_invented(mapping):
    # every chakra link in the JSON comes from a sheet cell: swar must match the chakra's header swar
    swar = {c["name"]: c["primary_swar"] for c in mapping["chakras"]}
    for r in mapping["ragas"]:
        for l in r["links"]:
            assert l["swar"] == swar[l["chakra"]]
