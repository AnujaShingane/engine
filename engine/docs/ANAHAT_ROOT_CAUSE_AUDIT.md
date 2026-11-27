# ANAHAT root-cause audit: condition recognition (IVF) and related defects

Scope: demographic hypothesis analyzer, live grounding gate, vocabulary, indicator index. Decision support only:
therapist approval, safety escalation and the read-only canonical KB are unchanged.

## 1. Baseline and result
| | failed | passed | skipped |
|---|---|---|---|
| Before (verified) | 16 | 431 | 2 |
| After | 16 (**identical set**, `docs/audit/baseline_failures.txt`) | 501 (+70 new tests) | 3 (one is the live-model test) |

The 16 pre-existing failures (13 in `test_dynamic_questions.py`, 3 scenario tests) were not investigated or changed.
Environment: no BGE-M3, Qdrant server or Ollama was available, so **no live retrieval or live LLM test was run**.

## 2. Confirmed defects and fixes
| # | Defect | Layers | Fix |
|---|---|---|---|
| D1 | No IVF / fertility wording anywhere; "infertility" worked only via vocabulary | demographic, grounding, keyword backstop, index text | `config/indicator_vocabulary.json` (direct infertility cues); `config/condition_concepts.json` (IVF = related condition) |
| D2 | `find_for_concept` ignored the vocabulary: "infertility" did not normalise to Sterility | live | six justified aliases in `indicator_repository._CONCEPT_ALIASES` |
| D3 | Multi-word cues collapsed to a generic word ("low bp" -> `low`; 31 cues). "I have low mood" matched *Blood Pressure, Low* | demographic, backstop, grounding | `answer_context.py`, `grounding.is_phrase_cue/phrase_cue_hits` |
| D4 | Risk-factor leads' configured weight dropped; inferred Overthinking scored like a word the patient wrote | demographic | `demographic_analyzer._patient_word_leads/analyze` |
| D5 | `correlation_groups.json` ignored by the analyzer (Fatigue + Chronic Fatigue counted twice) | demographic | group collapse in `analyze` |
| D6 | A named condition could be outranked by generic emotions | demographic, probing | primary-concern **ordering** (policy P1) |

Not defects (verified): chakra numbering (IDs 1-7 correct in `chakra_master.json`, loader order matches); scoring constants
(match the documentation); weights (not changed).

Findings the diagnostic PDF did not mention: its absolute scores (0.36 / 0.546) were produced with no config loaded
(code default `prior_cap` 0.75; production is 0.85). Conclusions are unchanged.

## 3. Before / after (form containing only the free-text concern; production config)
| Input | Before | After |
|---|---|---|
| A `I cannot conceive, infertility, very stressed` | Sacral 0.401 first | unchanged |
| B `I am going through IVF and feel anxious and tired` | Solar Plexus 0.615, Third Eye 0.401, Root 0.359, Throat 0.322 (IVF invisible) | **Sacral first** (prior 0.401, primary concern), Solar Plexus 0.447, Third Eye 0.280, Root 0.231 |
| C `I feel anxious and tired` | identical to B | Solar Plexus 0.447, Third Eye 0.280, Root 0.231 (no fertility hypothesis) |
Details: `docs/audit/ivf_before.json`, `ivf_after.json`. In B Sacral's score (0.401) is below Solar Plexus (0.447); it is listed
first only because of policy P1. With `hypothesis.primary_concern_priority=false` the order follows scores.

## 4. Design (what is and is not mapped)
* A condition is a **hypothesis lead**, never evidence (`evidence_boost` stays 0). Chakra links come only from KB indicators.
* Direct wording (infertility, cannot conceive, ...): vocabulary cues -> KB `Sterility` (SYM-117, Sacral, Deficient).
* IVF / fertility treatment: *related condition* -> Sterility lead; in the live pipeline it can only be PROVISIONAL, never CONFIRMED.
* Pregnancy, miscarriage, trying to conceive, failed cycle: **not mapped**; reported in `analysis["clarification_needed"]`.
* Root / Heart receive no fertility-specific hypothesis; they appear only through the patient's own words.

## 5. Knowledge integration audit
* Judith ailment chart: 100 chakra-bearing prose records, 98 identical to KB, 0 mismatches, 2 sub-records (`docs/audit/ailment_crosscheck.json`).
* `Chakra_Mapping.xlsx` (one sheet, 7 rows, no formulas, no numeric IDs, typos such as "Vishyddha"), COMPREHENSIVE CHAKRA GUIDE and the two TXT
  files are chakra-*profile* descriptors. 547 items traced in `docs/audit/source_reachability.csv`: many have **no rated KB indicator**
  (dementia, hallucinations, gynecological problems ...). They are not invented as indicators.
* 46 items reach a KB term mapped to a different chakra (cross-source disagreement). Kept, not resolved.
* `advanced_chakra_therapy.txt` is truncated after Root and Sacral.
* Vocabulary: KB terms without vocabulary 80 -> 74. Orphan vocabulary key: `depression`. Re-run `python scripts/audit_vocabulary_coverage.py`.

## 6. Decisions needed from the owner / therapist
1. **P1** primary-concern ordering (`config/adaptive_assessment.json` -> `hypothesis.primary_concern_priority`, currently true, order only).
2. Approve IVF/fertility-treatment cues as a *related* link to Sterility (`condition_concepts.json`, status `draft_requires_therapist_approval`).
3. Miscarriage / pregnancy / trying to conceive: leave unmapped (current) or define a source-backed concept.
4. Map `depression` (orphan) to a KB indicator, or retire it. 5. Which KB terms need lay-wording cues (74 have none).
6. `high_priority_single` uses `contribution >= 0.70`, so Strong+Moderate+Confirmed (0.70) qualifies; `scoring_config.json` says Strong+Severe. Severity bands also differ (KB 0.20/0.45/0.70 vs engine 0.40/0.55/0.75). Neither changed.
7. Whether chakra-profile descriptors (section 5) should become rated indicators.

## 7. Changed existing test
`tests/scenarios/test_adaptive_assessment.py::test_engine_asks_missing_intensity_before_an_area_closes` now uses the "Lifestyle" quadrant.
It passed before only because the double-counting (D4/D5) made Throat "suspected" in "Physical Nature". The behaviour under test
(an intensity question is asked) is intact and verified in Lifestyle, Family and Nature.

## 8. Run it
```
pip install -r requirements.txt
python -m pytest -q                                   # expect 16 pre-existing failures, 501 passed
python -m pytest -q tests/unit/test_condition_recognition_and_hypotheses.py
python scripts/repro_ivf_analyzer.py                  # three IVF inputs with traces (BARE=1 for text-only form)
python scripts/audit_vocabulary_coverage.py
# REBUILD THE INDICATOR INDEX (required: vocabulary and condition cues are embedded in it; needs BGE-M3 + Qdrant)
python scripts/build_indicator_qdrant.py              # idempotent: deterministic uuid5 point ids; INDICATOR_EMBED_CONTEXT=0 to disable
uvicorn app.main:app --reload
```
Limits: live BGE-M3 retrieval and live LLM extraction are untested. The in-memory index tests use a toy lexical embedder and prove
payload/ID/idempotency only. Whether semantic retrieval connects "IVF" to Sterility is unverified until the index is rebuilt and tried.

## 9. General semantic matching (added after review: "not one case, all diseases")
The IVF change was a targeted vocabulary fix. The general fix is a semantic layer for **every** KB indicator:
* `app/engine/semantic_matcher.py` embeds each KB term (+ its everyday cues) with the project's BGE-M3, embeds the patient's
  phrases, and returns the closest indicators. Wired into the demographic analyzer as `origin="semantic"` hypothesis leads
  (weight 0.7 x patient-word weight; halved when close competitors with different chakras exist; never evidence).
* It embeds only indicator identity (term + cues), never chakra interpretation text. The chakra always comes from the KB association.
* If the model cannot load it switches itself off and the lexical path works unchanged. Config: `config/semantic_matching.json`.
* Everyday wording was added for all 74 uncovered KB terms (74 -> still-listed in the audit script for the remainder).
  On 56 held-out paraphrases (`tests/data/semantic_paraphrases.json`, not copies of the cues) word-list coverage rose **24/56 -> 36/56**
  with 0 false leads on 8 neutral sentences. The other 20 need the semantic layer.

**Not verified here:** semantic QUALITY. BGE-M3 could not be loaded in the build environment. A static-word-vector stand-in
(spaCy) gave false leads on neutral sentences, so it was rejected as a test vehicle. The default threshold (0.55 = the project's
own provisional threshold) is UNCALIBRATED. Before relying on it, on a machine with BGE-M3:
```
python scripts/calibrate_semantic_matching.py          # prints hit-rate and false leads per threshold, recommends min_similarity
RUN_LIVE_SEMANTIC=1 python -m pytest tests/unit/test_semantic_matching.py -k live   # asserts top-3 >= 80% and zero false leads
```
then set `profiles.default.min_similarity` in `config/semantic_matching.json`. Set `"enabled": false` to switch the layer off.
The legacy test suite runs with the layer off (tests/conftest.py) so it stays deterministic.
