# AI reasoning lane (Update 7)

## Why

The deterministic engine can only name a chakra that the **structured KB table**
(`structured/symptom_to_chakra.json`, `emotion_to_chakra.json`, `behaviour_to_chakra.json`) maps an
indicator to. Case study 20 (Pooja, 22, dancer: dizzy on standing, tired, cold hands, skipped meals, low
blood pressure) showed the limit:

| Pooja's words | KB table says | A therapist / a large model says |
|---|---|---|
| tired, cold hands, low blood pressure | Solar Plexus (Fatigue, Chills, Low BP) | Solar Plexus **and Root** |
| dizzy on standing, skipping meals | Dizziness → Third Eye/Crown; "skip meals" → nothing (was Anorexia) | Root (grounding, nourishment) |

The KB's own prose documents (`rag/chakra_reasoning/root_chakra_reasoning.md`: *"Chronic fatigue, Cold
extremities"*; `rag/symptom_detection/physical_symptom_checklist_by_chakra.md`: Root = *"chronic fatigue …
How's your relationship with food and eating?"*) agree with the therapist, but the scorer never reads them.

The AI reasoning lane lets the **local model** (Ollama, same privacy rule as every other adaptive step: patient
words never leave the machine) propose chakras from its own chakra knowledge **plus** those KB text documents,
and reports them as a **second, labelled source** next to the KB result.

## What the report shows

```
#1 Solar Plexus  Imbalanced · Deficient · Moderate     source: kb       (Chronic Fatigue, Chills, Blood Pressure Low)
#2 Root          Imbalanced · Deficient (AI) · Mild     source: ai       status IMBALANCED_AI
                 Based on: "my hands are often cold", "dizzy when I stand up", "I skip meals during rehearsals"
                 KB text support: Cold extremities, Chronic fatigue (root_chakra_reasoning.md)
```

Per chakra card (`final_result.chakras[]`): `source` = `kb` | `ai` | `kb+ai` | `ai_minor` | null, `ai_reasoning`
= {status, direction, confidence, reason, signs[{sign, quote, via, life_area}], rejected_signs, kb_text_support,
intensity, intensity_basis, kb_track_status, follow_ups}. AI-only cards use `status = "IMBALANCED_AI"`,
`status_code = "AI_REASONING"`, `status_label = "Imbalanced — AI reasoning (not in KB table)"`, a `rank` after
every KB-confirmed chakra, `severity_band` from the patient's stated intensity (default Mild), and trace items
`"<sign> (AI)"` so the existing "Evidence:" line shows the signs. `is_imbalanced()` stays **false** for them: the
KB scorer, confirmation rule and raag governance never see them as KB imbalances.

`final_result.summary` gains `kb_imbalanced`, `ai_imbalanced`, `kb_and_ai_agree`, `ai_minor_signs`;
`summary.imbalanced` lists KB first, then AI. `final_result.ai_reasoning` holds the whole lane output
(chakras, dropped proposals with the reason, not_indicated, model, stage).

## The guards (all enforced in `app/engine/llm_reasoning.py`)

1. **Every quote is verified** against the patient's recorded answers (verbatim after normalisation, or ≥ 80 %
   of the quote's words inside one sentence). A quote that is not there is dropped and listed in
   `rejected_signs`.
2. **Two different sentences** are needed for an AI imbalance; one sentence is a *minor sign*
   (`grounding.min_signs_for_imbalance`). Two signs quoting the same sentence count once.
3. **Denials never count** ("I don't feel very anxious", "No, not really …").
4. **A Yes to an AI follow-up question** counts as one sign of that chakra; a No does not.
5. **Severity comes from the patient's words** (`infer_intensity` on the quoted sentences: "extremely …
   all the time" → Severe), otherwise the configured default. The model's own intensity label is ignored.
6. **Additive only**: a KB-confirmed chakra keeps its status and score and is tagged `kb+ai` when the model
   agrees; the model can never remove or re-score a KB result.
7. **KB text citations are verified**: the model may cite `knowledge_base_text` lines; only lines that exist
   in that chakra's documents are kept, and the engine adds its own matches (`sign_synonyms`).
8. **Deterministic settings**: temperature 0, fixed prompt, schema-constrained JSON (Ollama `format`), the
   same client as the adaptive assessment (`AdaptiveLLM`, local providers only).
9. **Model down / disabled** → the KB result is returned unchanged; `final_result.ai_reasoning.ran = false`.

## When it runs

| Stage | What happens |
|---|---|
| `start` (demographic form) | The existing analysis call now returns `signs` for chakras with no fitting KB indicator. Signs whose quote is really in the form are kept as **AI leads** (`analysis.ai_leads`), the chakra track gets `origin = "ai"`. |
| During the session | Up to `follow_up.confirm_questions_per_chakra` (2) **follow-up questions about the model's own signs** ("Physically, do you often experience cold hands?"), purpose `ai_confirm`, asked in the sign's life area (or in the current area after its own first question). Signs the KB table can ask itself ("low blood pressure", "tired") are left to the KB lane. The answer still goes through the normal pipeline, so a KB indicator in the reply is recorded by the KB lane too. |
| `quadrant_decision` | Each time an area pass closes (max `max_mid_session_runs`), the transcript is re-read; a chakra the model now sees (without KB evidence) gets AI signs and follow-up questions in the next pass. |
| `end` (End Session) | The final reasoning pass over the whole transcript. This is what produces the AI chakras on the report. |

## Prescription policy (`result.prescription_policy`)

* `report_only` (default): AI-only chakras appear on the report and in the prescription findings
  (`chakra_imbalances[].source = "ai"`, `raag_eligible = false`), but raag / activity candidates are chosen for
  KB-confirmed chakras only. `raga.ai_only_chakras` and `raga.note` say so.
* `include`: AI-only chakras also get raag / activity candidates (`raga.approved_chakras` includes them).

Switch to `include` once the case-study comparison shows the local model's AI-only findings agree with the
therapist most of the time.

## The KB owner's feedback loop

Every AI finding is appended to `logs/ai_findings.jsonl` (no names): chakra, status, signs, quotes, KB text
support, whether the KB agreed. A sign that keeps appearing ("cold hands → Root") is the signal to add it to
the structured table (via the therapist's strength-rating workbook); from then on the KB lane finds it
deterministically and the AI lane only confirms.

## Configuration

`config/llm_reasoning.json` (all keys documented inline), `.env`: `LLM_REASONING_ENABLED`,
`LLM_REASONING_CONFIG_PATH`. The lane uses `ADAPTIVE_LLM_ENABLED` / `LOCAL_LLM_MODEL` for the model.

## Files

* `app/engine/llm_reasoning.py` — the lane: transcript, model call, grounding, merge, findings log
* `app/engine/kb_text_index.py` — read-only index of the KB prose documents (signs per chakra)
* `app/llm/reasoning_prompts.py` — prompt + `ChakraReasoning` output schema
* `app/llm/adaptive_prompts.py` — `SuggestedChakra.signs` (form leads)
* `app/engine/demographic_analyzer.py` — keeps non-KB chakra leads with grounded form quotes (`ai_leads`)
* `app/services/adaptive_assessment_service.py` — `ai_confirm` questions, mid-session re-reads, verdict recording
* `app/services/assessment_service.py` — final pass at End Session, additive merge, prescription policy
* `tests/scenarios/test_ai_reasoning_lane.py`, `tests/unit/test_ai_reasoning_lane_unit.py`

## Evaluating it

Run the case studies three ways and count agreement with the therapist per chakra: current KB lane
(`LLM_REASONING_ENABLED=false`), the hybrid (default), and — for comparison only — what the model says on its
own (`final_result.ai_reasoning.chakras`). `scripts/run_test_cases.py` and `tests/cases/` are the place to
build on. Expect the hybrid to win on recall and the model-only reading to lose on false positives.
