# ANAHAT – changes in this update

## AI engine (knowledge base unchanged: all 149 files are byte-identical)

The assessment is now adaptive:

1. **Demographic form + baseline → suspected chakras.**
   * Inputs: age/DOB, gender, location, occupation, marital status, sleep pattern, main concerns, additional information and therapist context.
   * The engine considers life stage and gender. Examples:
     * A 7-year-old is not assessed for the Sacral chakra, and Profession / Personal Interests questions are never used.
     * A woman of 40–55 gets menopause-related checks (sleep, mood, irritability, energy, joints).
     * Widowed → grief and loneliness; homemaker → people pleasing and suppressed expression; insomnia → overthinking.
   * Rules live in `config/demographic_chakra_rules.json`. The local Mistral model adds its own analysis, which is checked against the KB.
2. **Adaptive opening question** built from the patient's own concern, sleep or baseline.
3. **One targeted question at a time** to confirm or reject each suspected chakra.
   * Every question carries the KB keyword (for example "do you hold back and **suppress** what you want to say?").
   * A plain **Yes / No** maps straight to that KB indicator.
   * Each question is placed in the fitting quadrant out of the 9.
4. **New chakras from answers.** If the patient mentions something that points to a chakra nobody suspected (for example grief → Heart), confirmation questions are asked for it.
5. **One indicator, several chakras → clarification question.** Example: Fear is either Root (unsafe / something bad may happen) or Throat (being judged / speaking up). The answer decides which chakra the finding belongs to.
6. **Decision and ranking.**
   * After every answer each chakra is marked confirmed, ruled out, not applicable or still open.
   * The remaining chakras get a quick check so nothing is skipped.
   * The final result ranks the chakras from most to least imbalanced, using the existing deterministic scorer.

**API.** New routes under `/assessment/sessions/{id}/adaptive/`: `start`, `next`, `answer`, `skip` and `state`. Docs are in `docs/ADAPTIVE_CHAKRA_ASSESSMENT.md`; tests are in `tests/scenarios/test_adaptive_assessment.py`.

**Fixes found along the way:**
* A clarification is no longer asked twice for same-term twins (Anxiety SYM-009 / EMO-008).
* The service no longer crashes when it runs without the hypothesis engine. This fixed 11 previously failing tests.

**`.env`:** `LLM_PROVIDER=local` and `LOCAL_LLM_MODEL=mistral:latest`, plus the new `ADAPTIVE_*` settings.

## Backend

* **Session chats are saved and can be resumed.**
  * Cause: opening a session always started a new empty assessment, and some chat cards failed to save without any error.
  * Now the open assessment is resumed with its saved chat.
  * New endpoints: `GET /api/anahat/patients/:id/sessions` (session history) and `GET /api/anahat/assessments/:id/chat`.
  * Only the assigned therapist (and admin) can read a session chat.
* **Adaptive assessment gateway.**
  * New endpoints: `/api/anahat/assessments/:id/adaptive/*` and `GET /api/anahat/patients/:id/demographics`.
  * The demographic form is read on the server, using the sign-up email and the DOB from the form.
  * Name, email and phone are never sent to the AI engine.
* **500-word limit** for "main concerns" and "additional information".
  * The database column is now unlimited text (it was 255 characters).
  * The server checks the word count, and the form shows a live word counter.
* **Same user id** keys every Postgres and Mongo record. The patient record crash after the first user is fixed, and payments now all live in Postgres.
* **Security.** Patient data, chats, files, bookings and reports are limited to the owner, the assigned therapist and admins. Each route checks the role and that the record belongs to the user.
* **Slots.**
  * Today's slots that have already started are hidden.
  * Only slots the therapist published are shown.
  * A booked slot is hidden from other patients, and two patients can't book the same slot at once (database lock plus a unique-slot rule).
* **Prescriptions.** The therapist's edits and notes now reach the final prescription the patient sees.
* **Profile changes** (photo, phone, details) now show for both the patient and the therapist.

## Frontend

* **Nadika assessment** (same chat format):
  * The demographic form is shown as a table before the opening question.
  * A starting-hypotheses card explains what is suspected and why.
  * One adaptive question at a time, with a "why this question" note for the therapist and a "Skip this question" button.
  * A live "chakra picture" in the side panel.
  * A **Back** button in the header (progress is saved and can be resumed).
* "Music Therapy Profile" is now shown as **Music Profile**.
* **Relaxation raag.**
  * Playback is full screen with no side panel.
  * During a paid session, navigation is locked until the raag finishes. If the audio fails, the lock is released.
* The patient **Full record** is shown as structured tables.
* The **WhatsApp button** no longer overlaps footers, toasts, modals or the player.
* **Email** and **DOB** are pre-filled from the sign-up and demographic form.

## Update 2 – therapist feedback round

1. **Book appointment** – "Baby" removed from the title dropdown (Mr., Master, Mrs., Ms., Dr.).
2. **Edit answer** – every recorded patient answer has an "Edit answer" link. The old evidence is superseded (kept for audit, never scored), the corrected text is re-analysed, and the chat entry is updated in MongoDB (`PATCH /api/anahat/assessments/:id/chat/:entryId`). Nadika reports what changed ("now recorded: …" / "the patient does not experience: …").
3. **Start new / Resume** – when an open session exists the therapist sees two separate buttons: *Resume this session* (shows the waiting question with its answer box) and *Start a new session* (old one is closed as abandoned).
4. **Quadrant step after the hypothesis** – after the demographic analysis and the opening answer, Nadika suggests the top quadrants with reasons; inside a quadrant it asks a KB question-bank question, then targeted keyword checks, and offers a *deep dive* on what the patient said.
5. **Semantic mapping** – each reply is judged for the keyword asked (local Mistral judge + healthy-opposite lexicon): "I generally feel energetic" is a denial of tiredness/insomnia, not evidence. Phrase-level KB cues (e.g. "go to my room and stop talking" → withdrawal) are added as *provisional* evidence and must be confirmed before they count.
6. **Frozen question card** – fixed: only the latest card for a question is answerable, safety escalations no longer leave the question faded, resume restores the answer box.
7. **Quadrant side panel** – all 9 quadrants (age-appropriate ones enabled) are listed with score, reason and "Suggested #N" for the AI's top 3. The therapist chooses; after each pass Nadika offers *Continue here (deep dive)* / *Move to …* / *End session*.
8. **No indicators** – when a quadrant pass finds nothing Nadika recommends moving to the next best quadrant, or ending the session when coverage is sufficient.
9. **Semantic safety check** – keyword hits are checked in context (negation, remorse such as "I've hurt someone and apologised", third person / media) plus a local-LLM second opinion. Such cases become an AMBER note and the assessment continues; genuine intent still triggers RED and the safety protocol. A RED flag is never cleared automatically.

## Update 3 – false indicators and "Not assessed" chakras

**1. A "No" is never mapped as an indicator**
- Each answer is judged for the keyword that was asked, in this order: a leading "No" → contrast words for the keyword ("…but I generally sleep well" means no insomnia, even if the answer starts with "Sometimes") → the local model (prompt now has these rules) → leading "Yes".
- If the answer is a denial, the keyword is blocked on the *resolved* KB indicator, not only on the model's wording ("breathlessness" → Shortness of Breath is blocked too).
- Anything the model extracts from a negated clause is dropped ("No, I don't usually push myself when I'm tired" is no longer Chronic Fatigue). Negations that describe a problem still count ("I can't sleep", "I don't talk to anyone", "I don't have energy").
- New `not_a_symptom` list in `config/adaptive_assessment.json`: an everyday cause is not the indicator ("I stay up late playing games" is not insomnia unless the patient also says they can't sleep).
- More healthy-opposite phrases (sleep well, have friends, digestion is fine, …).

**2. Every applicable chakra gets a result**
- Before the session ends (question budget used up, or nothing left to explore), the AI runs a short **quick-check round**: 1–2 questions for each chakra nobody has asked about yet, plus a second check for suspected chakras that had only one answer. Each question is asked in the life area where it fits naturally.
- Instead of recommending "End session", the decision card now recommends **Quick check: <chakras>** and lists what is not checked yet. The End Session dialog warns about unchecked chakras and has a "Quick check first" button.
- At the end, a chakra that was questioned and showed nothing is reported as **Balanced** (with the number of questions asked). It is shown as "Not assessed properly" only if the therapist ends the session before any question checked it.
- API: `POST /adaptive/{id}/quadrant` with `mode: "coverage"`. The backend passes the mode through.

## Update 4 – therapist review (changes.pdf, case study 5)

**Error "No matching document found for id … version N"**
- Cause: two requests changed the same session at the same moment, e.g. three quick clicks on three areas. Each request loaded the session, and the second save was rejected by Mongoose's version check.
- Fix: the backend now queues requests per assessment, so each request sees the previous one's result. Chat writes are atomic and never wait. The frontend also ignores a second click on a card while the first is still running. If two browser tabs ever conflict, the therapist gets a clear "reload" message.

**1. Quadrants** – the area grid shows only the titles (plus the AI's "Suggested #1–3" marks). The descriptions and what was found in each area are gone.

**2. Questions stand on their own**
- No "You mentioned …" / "You said …" lead in any question: clarifications, deep dives and model-written questions. Any such lead is removed before a question is shown.
- "Why this question (for you only)" is no longer displayed.
- The opening question no longer repeats the patient's whole concern paragraph. It names one or two keywords, e.g. "How has anger been affecting your days lately, and what has been weighing on you the most?"
- Question labels are now neutral: Focused question, Follow-up question, Clarifying question, Quick check, Exploring this area, Deep dive.

**3. Accepting and rejecting chakras** (`app/engine/confirmation_rule.py`, config `confirmation_rule` in `config/adaptive_assessment.json`)
- The scorer used to call a chakra imbalanced from one answer: one People-Pleasing "yes" gave Moderate, one mild Meaninglessness answer gave Mild. Now an imbalance needs either:
  - a **pattern**: at least 2 independent findings, at least one confirmed, at least one specific to that chakra (findings shared by 3+ chakras, such as Anxiety or Insomnia, cannot carry a chakra alone), and at least one the patient described as moderate or severe; or
  - **one strong sign**: a confirmed, specific, Strong finding the patient described as severe.
- Otherwise the chakra is **Balanced — minor signs only**, and the signs are listed for the therapist. A chakra with only one sign is asked about further during the session to look for a pattern.
- Case study 5 replay: Solar Plexus, Sacral and Third Eye are imbalanced. Heart (one People-Pleasing answer), Crown (one mild Meaninglessness answer) and Throat (findings still ambiguous) are Balanced with minor signs.
- Fixes to wrong mappings from the same case:
  - A clarification answer that only repeats the offered option ("Pressure, control, performance, or not feeling capable") resolves the ambiguity and is not mined for new indicators. It produced "Loss of Control" and "Feeling Unheard" before.
  - Oversleeping ("I can fall asleep fairly easily, but I sleep for 10–12 hours") is no longer Insomnia.
  - Opposite phrases now tolerate filler words ("fall asleep fairly easily").

**4. Name in the demographic form** – prefilled from sign-up (first + last name) and locked, like the email.

**5. Book appointment** – the sentence under date of birth ("From your demographic form. Update it in Settings…") is removed.

**6. Starting hypotheses are internal**
- The hypothesis table, the "areas worth checking first" message, the chakra statuses during the session ("looks imbalanced / ruled out / came up") and the side-panel "Chakra picture so far" are no longer shown.
- The quick-check button no longer names chakras.
- The therapist sees only the questions and, at the end, the chakra result.

**7. Stop and edit** (like editing a prompt in a chat app)
- While an answer is being analysed, **Stop** halts it and opens that answer for editing. **Save & re-analyse** analyses the corrected text instead.
- This works whether or not the stopped request had already reached the engine. Either way, the session then continues with the next question.
- Recorded answers can still be edited at any time with "Edit answer".

## Update 5 – negation, mapping, scoring audit, context coverage

### 1. "No, I don't usually experience sciatica" showed "Recorded: Sciatica"
- **Finding:** the engine handled it correctly. The answer was judged "no", and the model's Sciatica concept was stored as negative evidence (status NEGATIVE, score 0; Root was not affected and was ruled out). The bug was in the chat line: it listed every evidence term, denied ones included, under "Recorded:".
- **Fix:**
  - The chat now says "Recorded: …" only for findings the patient affirms, and "The patient does not experience: …" for denials. Superseded findings are hidden.
  - The final result card already listed only counted, positive evidence.
- **Engine safeguards** (already in place, now covered by tests):
  - A "no" verdict blocks the asked keyword, including when the model names it differently.
  - Findings from negated clauses are dropped.
  - Denied evidence scores 0.

### 2. Insomnia, Overworking, Loss of Control
- **Insomnia** from "I can fall asleep fairly easily, but I often sleep for 10–12 hours":
  - The model mapped "sleep" to Insomnia (positive, ambiguous across Root / Solar Plexus / Third Eye / Crown).
  - The opposite phrase "fall asleep easily" did not match because of the word "fairly".
  - The clarification "what keeps you awake?" then resolved it to Third Eye.
  - Fixed in Update 4 (opposite phrases tolerate filler words; oversleeping is listed as "not insomnia"). It now also scores nothing until the clarification is answered (see 3).
- **KB check:**
  - Overworking = BEH-003, Solar Plexus, Excess, Strong ("control-driven action").
  - Loss of Control = EMO-014, Solar Plexus, Deficient, Strong ("powerlessness").
  - Both mappings are correct, and neither can be reached from the patient's words through the KB terms or their variants.
- **How they were attached anyway:**
  - Both words come from the KB clarification options: RCD-19 "Pressure, **work**, responsibility, or trying to stay in **control**" and RCD-04 "Pressure, **control**, performance…".
  - Loss of Control: the answer simply repeated the option (fixed in Update 4: echoed options are not mined for indicators).
  - Overworking: the patient said "overthinking and anxiety keep me awake", and the model labelled it with the option's word "work".
- **Fix (new grounding rule):** a finding whose key words appear only in the question / its options, never in the patient's answer, is dropped and logged (`QUESTION_WORDING_LEAK_DROPPED`). The keyword a targeted question asks about is exempt, so a "Yes" still maps to it.

### 3. Scoring audit (what may change a chakra's score or severity)

| Evidence | Before | Now (adaptive sessions) |
|---|---|---|
| Model quote not found in the patient's words | rejected | rejected |
| Denied / historical | 0 | 0 |
| Same indicator in several answers | counted once | counted once |
| Twin KB entries (e.g. Anxiety SYM-009/EMO-008) | counted once | counted once |
| Keyword hit / partial match, not yet confirmed (PROVISIONAL) | 40 % weight | **0 until a question confirms it** |
| Ambiguous finding before its clarification (UNRESOLVED) | 10 % to every candidate chakra | **0 until clarified** |
| Intensity not stated | severity taken from the baseline (anxiety 9/10 → Severe) | **counted as Mild and the therapist is asked; baseline never sets severity** |
| Form / demographic text | never evidence | never evidence |
| One finding only | Mild–Moderate imbalance | minor sign (confirmation rule, Update 4) |

Configured in `config/adaptive_assessment.json → evidence_policy`. The KB and `scoring_rules.json` are unchanged; legacy (non-adaptive) sessions keep the old weights.

### 4. Known context is explored, quick checks are not an assessment
- `context_areas` in `config/adaptive_assessment.json`: the AI reads the form, the therapist's note and the answers for life-area cues. For example "family relationships", "medication", "bullying", "body image" point to Family, Medical & Therapeutic Background, Social Circle and Physical Nature (top 4 areas).
- Each such area opens with a question about that context, written by the local model or from a template. Examples: "How are things at home with your family at the moment? When there is tension or conflict, what usually happens and how does it affect you?" and "Tell me about the treatment you are receiving now…". The area then continues with focused questions; it needs at least 2 answers.
- Until every context area has been explored, the AI suggests moving there, not "quick check" or "End session". If the question budget runs out, unexplored context areas still come before any quick check.
- A chakra settled only by a quick check is shown as **"Balanced — quick check only"**, not plain Balanced.
- Case study 5 replay: treatment, family, body image and bullying are each explored with 3 questions before the 3 quick checks.

## Update 6 – case study 1 (Parul, 52 F): why the chakras were wrong, and the fixes

**Expected (therapist):** Root Severe, Sacral Severe, Solar Plexus / Throat / Heart Moderate, all Deficient.
**Got:** Throat Severe #1, Solar Plexus Severe #2; Root and Third Eye "minor signs"; Heart and Sacral Balanced.
**Now (same answers, simulated patient, AI chooses every question):** #1 Root Severe, then Heart, Throat, Sacral, Solar Plexus Moderate. Third Eye is a minor sign (overthinking only), Crown is balanced. This is a permanent test (`test_case_study_parul_identifies_the_five_expected_chakras`).

| # | What went wrong | Cause | Fix |
|---|---|---|---|
| 1 | **Heart missed** although Grief → Heart (Strong) in the KB | "My husband passed away 13 years ago, and memories **still** bring me sadness" was stored as HISTORICAL (scores 0) because of "13 years ago" | The event is past but the feeling is current: "still / even now / sometimes / brings me …" in the same sentence makes it current |
| 2 | "Loss of Control" recorded | "a **sense of loss**" was matched to "**Loss** of Control" on one shared word | False-friend guard: a quote that contains only part of a multi-word KB term (and no full spelling of it) is dropped |
| 3 | Insomnia recorded | "My sleep is fair, but I sometimes feel mentally restless": the asked keyword was mapped without a yes | An asked keyword is recorded only if the patient says yes or names it; "sleep is fair / fine / okay" means no |
| 4 | Breathlessness (Heart) and the fibroid (Uterus → Sacral) missed | Plain-word physical complaints had no backup when the model returned nothing | `symptom_backstop` list (breathlessness → Shortness of Breath, bone weakness → Bone problems, fibroid → Uterus, irregular periods → Menstrual problems …), recorded as provisional and confirmed by one direct question |
| 5 | **Known complaints never asked**: the 40 questions went to "learning style", "creative outlets", eyes, sinus, thyroid, fitness | The planner didn't use the therapist's note as a checklist | Complaints named on the form or in the therapist's note are asked directly first in their life area and before any quick check or ending (`named_complaint_aliases`: menopause → Menstrual problems, fibroid → Uterus, …). Generic question-bank questions are capped at 2 per area |
| 6 | **Throat #1 Severe** | One phrase, "keep my feelings to myself", became Suppressed Expression + Secretive + Withholding + Emotional Withdrawal, each counted as an independent finding | One statement = one finding per chakra (`one_statement_one_finding`) |
| 7 | **Sacral Balanced** although the patient affirmed Uterus / Menstrual problems | Their KB *direction* is "Either" / "Excess or Deficient", so they were UNRESOLVED and (after Update 5) scored 0, with no clarification that could ever resolve them | The chakra is certain (one KB chakra), so they count fully for presence; only the direction stays open |
| 8 | Root "minor signs" despite bone weakness | Intensity was never asked, so it was assumed Mild, which fails the confirmation rule | The engine asks "How strong is it: mild, moderate or severe?" for every confirmed finding without a stated strength, before an area closes and before the session ends (max 8, outside the question budget) |
| 9 | Everything "Severe" | The scorer's bands make any two Moderate findings ≥ 0.75 = Severe | Severity of a confirmed imbalance comes from what the patient stated. Severe = a finding called severe, or ≥ 4 findings with ≥ 2 moderate+. Moderate = at least one moderate+. Ranking is severity first, then score |
| 10 | Questions about the late husband in the present ("your husband's presence… interactions with him") | The model wasn't given the patient's facts | Facts (widowed → spouse has died) are passed to every question-writing prompt, and questions that treat the spouse as alive are rejected |
| 11 | Opening question ignored the concerns ("how music can help you find balance") | No check that the model's opening names a concern | The opening must name one of the form's concerns, otherwise the template is used ("How have breathlessness and fatigue been affecting your days lately, …") |
| 12 | Same topic deep-dived 4 times (fatigue) | Fatigue / Chronic Fatigue / "physical fatigue" were treated as different topics | One deep dive per underlying problem (correlation cluster) |
| 13 | Emotional theme "confirmed" with throat soreness / neck pain questions | Confirmation questions were taken from any domain of that chakra | A feeling or behaviour is confirmed with feeling / behaviour questions |

**Limits of the knowledge base (unchanged, as required):**
- Anemia is not a KB indicator.
- Menopause has no chakra in the KB ("varies"). It is asked through Menstrual problems → Sacral.
- Fatigue maps to Solar Plexus in the KB (the therapist read "physical weakness" as Root). Root still comes first through bone weakness, joints and avoidance.
- "Emotional sensitivity" and "draining relationships" have no KB indicator, so Sacral rests on Uterus + Menstrual problems and comes out Moderate, not Severe.
- Sacral's direction stays "unclear" because the KB gives it as Either.
- Adding these to the KB (e.g. Anemia → Root, Emotional sensitivity → Sacral) is a decision for the KB owner.

## Update 7 – case study 20 (Pooja, 22 F, dancer, low blood pressure): the AI reasoning lane

**Expected (therapist / large model):** Root + Solar Plexus. **Got (KB lane only):** Solar Plexus Moderate Deficient (Chronic Fatigue, Chills, Blood Pressure Low); Root Balanced.
**Why:** the structured KB table (Anodea Judith's ailment chart) maps Fatigue, Chills and Low BP to Solar Plexus and has no Root entry for cold hands, dizziness on standing or skipped meals. The KB's own prose documents (`root_chakra_reasoning.md`: "Chronic fatigue, Cold extremities"; `physical_symptom_checklist_by_chakra.md`) do say Root, but the scorer never reads them. The engine was right by its table; the table and the KB text disagree.
**Now (same answers, simulated patient):** #1 Solar Plexus (KB), #2 Root — AI reasoning (not in KB table), grounded in "my hands are often cold", "dizzy when I stand up", "I skip meals during rehearsals", KB text support "Cold extremities, Chronic fatigue". Permanent tests: `tests/scenarios/test_ai_reasoning_lane.py`, `tests/unit/test_ai_reasoning_lane_unit.py`.

### 1. AI reasoning lane (`docs/AI_REASONING_LANE.md`)
- The LOCAL model proposes chakras from its own chakra knowledge + the KB prose documents, also when the structured table has no indicator for the patient's words. Reported as a second, labelled source (`source: "ai"`, status `IMBALANCED_AI`), ranked after every KB-confirmed chakra. **Additive only: no KB result is ever changed.**
- Guards: every quote verified against the transcript; two different sentences for an imbalance (one = minor sign); denials never count; a Yes to an AI follow-up counts as a sign; severity from the patient's words (default Mild), never the model's label; KB text citations verified; temperature 0, schema JSON; model down → KB result only.
- Runs at the start (form leads → `ai_confirm` follow-up questions during the session, e.g. "Physically, do you often experience cold hands?"), when an area pass closes (re-read, max 3), and at End Session (the final pass that produces the AI chakras).
- Prescription policy `report_only` (default): AI-only chakras are on the report and in the prescription findings but get no raag / activity until the KB owner adds their signs; `include` gives them candidates too. `logs/ai_findings.jsonl` collects every AI finding for the KB owner.
- Config: `config/llm_reasoning.json`, `.env` `LLM_REASONING_ENABLED` / `LLM_REASONING_CONFIG_PATH`.

### 2. Fixes from the same case
| # | What went wrong | Cause | Fix |
|---|---|---|---|
| 1 | "Recorded: Anorexia" for "I sometimes skip meals because I get busy", kept on the report after the patient denied any weight concern | `"skip meals"` was an everyday cue for Anorexia | Cue removed; `not_a_symptom.anorexia`: skipping / late meals because busy is not Anorexia unless weight / restriction wording |
| 2 | Opening question "How have **anorexia and anxiety** been affecting your days" | Topics were KB labels in KB (alphabetical) order; "Anxiety" came from the note's "Anxiety 2/10" | Topics are the patient's own words in the order they wrote them (`AnswerContext.earliest_mention`); diagnosis-sounding labels (`diagnosis_labels_never_in_questions`) never unless the patient typed them; a rated word ("Anxiety 2/10") is not a concern; body parts ("hands") are not topics. Now: "How have dizziness and fatigue been affecting your days lately…" |
| 3 | "cold hands" matched the KB term **Colds** (cue `"cold"`) and the body-part entry **Hands** | Generic cues | `colds` cues made specific ("a cold", "runny nose", …); `not_a_symptom.hands`: cold hands is Chills, not Hands; body-part entries never make an AI sign a "KB sign" |

### 3. Known, not changed
- Dizziness stays Third Eye / Crown (Excess) in the structured table; dizziness on standing with low BP is a Root sign only through the AI lane until the KB owner decides.
- A "neither" answer to a clarification is still mined by the extraction model (it produced "does not experience: Emotional Withdrawal" in this case); the denial is harmless for scoring.
- 16 tests of the previous update fail before and after this update (`tests/unit/test_dynamic_questions.py`, 3 scenario tests): they are unrelated to this change and listed in `docs/audit/baseline_failures_update7.txt`.

## Raga recommendation for imbalanced chakras (added to engine_updated_6)

After End Session the engine now proposes ragas for every chakra the assessment found imbalanced.

* **Source:** the therapist's *Raaga Connection* table (Musical Treat, Shreyas Joshi) turned into `config/raga_chakra_mapping.json` by `scripts/build_raga_chakra_mapping.py` (inputs in `config/raga_sources/`, build report in `docs/RAGA_MAPPING_REPORT.md`). 116 ragas; each is linked to the chakra of its Vadi swar and of its Sanvaadi swar. The canonical knowledge base is untouched.
* **Ranking (`app/services/raga_service.py`):** Vadi link > Sanvaadi link, weighted by how affected the chakra is; a raga that serves several imbalanced chakras gets a bonus; best 5 per chakra, 12 overall. Weights are in the JSON (`ranking`).
* **Time of day** comes from `Raga_List.xlsx`, attached only where both sheets agree on the raga's Vadi/Samvadi (60 of 116). It orders ties and is shown; it never excludes a raga.
* **Safety:** ragas named in `raga_safety_metadata.json` carry `clinical_review_required`; every candidate needs therapist approval; the table does not separate Deficient from Excess, so direction is left to the therapist.
* **Tests:** `tests/unit/test_raga_recommendation.py` (added to engine_updated_6), `test_raga_governance.py` and `test_spec_scenarios.py::test_19` updated for the mapping.
* New setting `raga_chakra_mapping_path` (default `./config/raga_chakra_mapping.json`). Removing the file restores "no candidates".
* **Chakra detection is untouched.** KB lane and AI reasoning lane work exactly as in engine_updated_6; raga ranking only reads the chakras the engine already approves for raag (`_approved_for_raag`). AI-only chakras stay report-only unless `prescription_policy` is `include` in `config/llm_reasoning.json`.

