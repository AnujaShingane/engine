# Adaptive chakra assessment

Demographic form + baseline → suspected chakras → one targeted question at a time → every chakra
confirmed, ruled out or not applicable → ranked result. The knowledge base is untouched; every
chakra link still comes from the KB association of an indicator.

## Flow

1. **Start** — `POST /assessment/sessions/{id}/adaptive/start` with the demographic form
   (`age`/`dob`, `gender`, `city`, `occupation`, `maritalStatus`, `sleepPattern`, `concerns`,
   `otherConcern`, `additionalInfo`, `formFor`, …) and the therapist context.
   * `app/engine/demographic_analyzer.py` derives the life stage and role, then:
     * **applicability** (`config/demographic_chakra_rules.json → applicability`): for example, a 7-year-old
       is not assessed for the Sacral chakra, and Profession / Personal Interests are never used for a
       young child. Sexual or reproductive indicators are never asked about for children, and menstrual
       or menopause indicators are never asked about for men.
     * **rules** name KB indicators worth checking (a woman of 40–55 → menopause-related sleep, mood,
       irritability, energy and joint changes; widowed → grief and loneliness; homemaker → people pleasing
       and suppressed expression; insomnia on the form → insomnia and overthinking; concerns and
       baseline ratings, …);
     * the patient's **own words** on the form (KB terms they named, negations ignored);
     * an optional **local-LLM analysis** (Mistral through Ollama, `adaptive_prompts.py`). It is
       validated: the chakra must be one of the seven, and every indicator must be a KB term that
       really belongs to that chakra, otherwise it is dropped.
   * The result is a set of working hypotheses per chakra (saturating sum, capped). The top ones become
     **suspected**. Hypotheses only order the questions; they never enter the evidence score.
   * The **opening question** is adaptive: it names the patient's concern, sleep or baseline. An LLM
     version is used only if it passes validation and invents no facts; otherwise a template is used.
2. **Next** — `GET …/adaptive/next` (idempotent: the same question until it is answered). Planner order:
   1. **Clarification** of an indicator that maps to more than one chakra, using the KB disambiguation
      question (RCD-xx). Example: *Fear* → Root ("something bad may happen / not safe") vs Throat
      ("being judged / speaking up").
   2. **Emerging** chakras: a chakra that came up in the patient's answers without being suspected gets
      confirmation questions (purpose `confirm_new`).
   3. **Suspected** chakras, highest hypothesis first (purpose `probe`).
   4. A one-question **screen** of every remaining applicable chakra, so nothing is skipped.

   Each question targets ONE KB indicator and contains its keyword (`config/adaptive_assessment.json
   → terms[].ask`). It is placed in one of the nine assessment quadrants that fits the indicator and
   the patient, with per-quadrant caps. Wording is adapted to the patient's role ("At work" becomes
   "At school" for a student).
3. **Answer** — `POST …/adaptive/answer {question_id, text}`. The answer goes through the normal
   pipeline (safety → extraction → KB matching → ambiguity → deterministic scoring).
   * A bare **Yes / No** to a targeted question is evidence for or against exactly that indicator,
     with no LLM call (`AnswerContext.concepts_for(..., targets=...)`). A longer reply that starts with
     yes or no works the same way, and its other content is still extracted.
   * After every answer each chakra is re-decided from the live evidence score:
     * **confirmed** — the scorer marks it imbalanced, and a targeted question supported it (or there are
       at least 2 independent findings);
     * **rejected** — at least 2 targeted questions found no support and the score is below the band;
     * **cleared** — the screening question found nothing;
     * still **open** — a clarification is pending, or it is undecided.

     Support is recounted from the current evidence, so a "Yes" that a clarification moved to another
     chakra no longer supports the first one.
4. **End** — `POST …/end` (unchanged). The final result has the scorer's ranked chakras (most imbalanced
   first), plus `adaptive` (board, questions, outcomes). A chakra is only shown as "Balanced" when a
   question actually checked it; otherwise it shows "Not assessed properly", or "Not applicable" for the
   patient's age.

Also available: `POST …/adaptive/skip {question_id}` and `GET …/adaptive/state` (analysis, board, history).

## Configuration

* `config/demographic_chakra_rules.json`: life stages, applicability, and demographic rules (indicator terms only).
* `config/adaptive_assessment.json`: limits, decision thresholds, question phrases, quadrant leads and per-chakra probe banks.
* `.env`:

  | Setting | Purpose |
  | --- | --- |
  | `ADAPTIVE_ASSESSMENT_ENABLED` | turns the adaptive assessment on or off |
  | `ADAPTIVE_LLM_ENABLED` | uses the local LLM for the demographic analysis and question wording |
  | `ADAPTIVE_LLM_*_TIMEOUT_SECONDS` | how long the local LLM may take |
  | `ADAPTIVE_SKIP_EXTRACTION_FOR_SHORT_YES_NO` | maps a bare Yes / No straight to the question's indicator, without an LLM call |
  | `ADAPTIVE_INTAKE_EVIDENCE` | also scores the free-text form answers as evidence |

  The LLM uses only the providers in `DYNAMIC_QUESTION_PROVIDERS` (default `local`), so patient data
  stays on the machine.

All numbers are engineering starting points and need domain review.

## Tests

`tests/scenarios/test_adaptive_assessment.py` uses the real KB and scorer with a scripted LLM. It covers:

* demographic suspects;
* yes / no confirm and reject, with a ranked result;
* bare Yes with no LLM call;
* Fear clarified to Throat;
* an emerging chakra being confirmed;
* child applicability;
* the menopause rule;
* LLM validation, and rejection of invented facts;
* skip and resume.
