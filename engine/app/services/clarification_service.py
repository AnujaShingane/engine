"""Chakra clarification, asked like an assessment question.

Some KB indicators belong to different chakras depending on how the patient experiences them
(KB disambiguation patterns RCD-xx). Until that is answered the finding is UNRESOLVED and the scorer
counts it at the 0.1 Unresolved weight. This service asks the patient a question about it in the
normal assessment flow, maps the answer to ONE KB answer option, and keeps asking - every time with
fresh wording - until the finding is clarified:

  attempt 1  an adaptive, neutral question (LLM, validated by the existing question validators;
             falls back to the KB question when no model is available)
  attempt 2  the KB's own question, led in with the patient's words
  attempt 3  a closed contrast built from the KB answer options
  attempt 4  one more open, simpler question
  after that the therapist picks the option (or leaves it unresolved) - never an endless loop

What the engine never does here: invent a chakra, infer from silence, or let the model decide. The
answer is matched only against the authoritative KB options; a tie or no match stays unresolved and
triggers the next question. Patient-facing wording never contains chakra names.
"""
from __future__ import annotations

import logging
import re
import uuid

from app.core.config import settings
from app.core.enums import EvidenceStatus

log = logging.getLogger("anahat.clarification")

_CHAKRA_WORDS = re.compile(r"\b(?:root|sacral|solar plexus|heart|throat|third eye|crown)\s+chakra\b|\bchakras?\b", re.I)
_UNCLEAR = re.compile(r"^\s*(?:i\s+(?:do\s*n[o']?t|dont)\s+know|not\s+sure|no\s+idea|nothing|none|neither|both|can'?t\s+say|"
                      r"cannot\s+say|maybe|i'?m\s+not\s+sure|idk)\b[.!\s]*$", re.I)
_STOP = {"that", "this", "with", "have", "when", "what", "your", "feel", "feels", "feeling", "more", "about", "from",
         "them", "they", "then", "there", "like", "just", "very", "much", "some", "also", "into", "been", "being",
         "know", "really", "sometimes", "usually", "mostly", "while", "because", "something", "anything"}


def _stems(text: str) -> set[str]:
    return {w[:4] for w in re.findall(r"[a-z]+", (text or "").lower()) if len(w) >= 4 and w not in _STOP}


def _theme(label: str) -> str:
    return " ".join(_CHAKRA_WORDS.sub("", label or "").split())


def _soft(label: str) -> str:
    """KB option label as a short quoted phrase for a spoken contrast question."""
    return (label or "").strip().rstrip(".")


class ClarificationService:
    def __init__(self, kb, indicators, ambiguity, dynamic=None, embedder=None):
        self.kb, self.indicators, self.ambiguity = kb, indicators, ambiguity
        self.dynamic, self.embedder = dynamic, embedder

    # ------------------------------------------------------------------ state
    @staticmethod
    def _state(ctx) -> dict:
        return ctx.patient_state.setdefault("clarification", {"items": {}, "unmappable": [], "left_open": []})

    # ------------------------------------------------------------------ what still needs asking
    def _members(self, ctx, ev):
        return [ev] + [e for e in ctx.evidence if e.twin_of == ev.evidence_id and not e.superseded]

    def pending(self, ctx) -> list[dict]:
        """Open clarification items, one per KB disambiguation pattern, oldest finding first."""
        st = self._state(ctx)
        skip = set(st["unmappable"]) | set(st["left_open"])
        items: dict[str, dict] = {}
        for ev in ctx.evidence:
            if ev.superseded or ev.twin_of or ev.status != EvidenceStatus.UNRESOLVED or ev.evidence_id in skip:
                continue
            members = self._members(ctx, ev)
            patterns = [q for m in members for q in self.ambiguity.for_indicator(m.canonical_indicator_id)]
            if not patterns:
                continue          # ambiguous only by its state: no KB question exists for it
            best = max(patterns, key=lambda q: len(q.get("candidate_chakras") or []))
            item = items.setdefault(best["id"], {"key": best["id"], "pattern": best, "evidence_ids": [],
                                                 "terms": [], "quote": None})
            item["evidence_ids"].append(ev.evidence_id)
            if ev.indicator_term and ev.indicator_term not in item["terms"]:
                item["terms"].append(ev.indicator_term)
            item["quote"] = (ev.quote or item["quote"] or "").strip() or None
        return list(items.values())

    def summary(self, ctx) -> dict:
        items = self.pending(ctx)
        return {"pending": len(items), "terms": [t for i in items for t in i["terms"]],
                "left_open": list(self._state(ctx)["left_open"])}

    # ------------------------------------------------------------------ the next question
    def add_followup(self, ctx, question: str, terms: list[str]) -> None:
        """"Yes" to a question that names several things: ask WHICH one (nothing was recorded)."""
        import hashlib
        key = "WHICH-" + hashlib.sha256(f"{question}|{'|'.join(terms)}".encode()).hexdigest()[:10]
        state = self._state(ctx)
        fl = state.setdefault("followups", [])
        if any(f["key"] == key for f in fl):
            return
        listed = ", ".join(terms[:-1]) + (f" or {terms[-1]}" if len(terms) > 1 else terms[0])
        fl.append({"key": key, "terms": list(terms), "done": False,
                   "text": f"Which of these is it for you: {listed}?"})

    def next_question(self, ctx, sid, chakra_scores=None, inflow=False, max_attempts=None) -> dict:
        max_attempts = int(max_attempts or settings.clarification_max_attempts)
        state = self._state(ctx)
        for f in state.get("followups", []):
            if f["done"]:
                continue
            if f.get("open"):
                return {"status": "QUESTION", "key": f["key"], "terms": f["terms"], "quote": None, "remaining": 1,
                        "attempt": 1, "max_attempts": 1, "source": "which_one", **f["open"]}
            qid = f"CL-{uuid.uuid4().hex[:8]}"
            f["open"] = {"question_id": qid, "question": f["text"], "attempt": 1, "source": "which_one"}
            ctx.patient_state.setdefault("question_text_by_id", {})[qid] = f["text"]
            ctx.patient_state.setdefault("question_mode_by_id", {})[qid] = "clarification"
            ctx.audit("CLARIFICATION_QUESTION", key=f["key"], attempt=1, source="which_one", question_id=qid)
            return {"status": "QUESTION", "key": f["key"], "terms": f["terms"], "quote": None, "remaining": 1,
                    "attempt": 1, "max_attempts": 1, "source": "which_one", **f["open"]}
        items = self.pending(ctx)
        if chakra_scores:
            # leading working hypotheses are clarified first (ordering only; no chakra is ever assigned here)
            items.sort(key=lambda i: -max([chakra_scores.get(c, 0.0) for c in i["pattern"].get("candidate_chakras") or []] or [0.0]))
        if inflow:                        # in the question flow only items that can still be re-asked
            items = [i for i in items
                     if state["items"].get(i["key"], {}).get("attempts", 0) < max_attempts]
        if not items:
            return {"status": "NONE", "remaining": 0}
        item = items[0]
        st = self._state(ctx)["items"].setdefault(item["key"], {"attempts": 0, "asked": [], "open": None})
        base = {"key": item["key"], "terms": item["terms"], "quote": item["quote"], "remaining": len(items),
                "max_attempts": settings.clarification_max_attempts}
        if st["open"]:                                             # idempotent: same question until answered
            return {"status": "QUESTION", **base, **st["open"]}
        if st["attempts"] >= settings.clarification_max_attempts:
            opts = [{"label": o.get("label"), "chakra": o.get("points_to_chakra")}
                    for o in item["pattern"].get("answer_options") or []]
            return {"status": "THERAPIST_CHOICE", **base, "attempts": st["attempts"], "options": opts,
                    "message": "The patient's answers did not point to one option. Choose the one that fits, "
                               "or leave this finding unresolved."}
        attempt = st["attempts"] + 1
        text, source = self._write(ctx, item, attempt, st)
        qid = f"CL-{uuid.uuid4().hex[:8]}"
        st["open"] = {"question_id": qid, "question": text, "attempt": attempt, "source": source}
        ctx.patient_state.setdefault("question_text_by_id", {})[qid] = text
        ctx.patient_state.setdefault("question_mode_by_id", {})[qid] = "clarification"
        ctx.audit("CLARIFICATION_QUESTION", key=item["key"], attempt=attempt, source=source, question_id=qid)
        return {"status": "QUESTION", **base, **st["open"]}

    # ------------------------------------------------------------------ wording (changes every attempt)
    def _write(self, ctx, item, attempt, st):
        """Fresh wording on every attempt: adaptive (LLM) -> KB question -> option contrast -> simple
        open question -> a final gentle open question. A style already used for this finding is skipped."""
        pattern = item["pattern"]
        quote = (item["quote"] or "").strip()
        quote = (quote[:90].rsplit(" ", 1)[0] + "…") if len(quote) > 95 else quote
        bare = bool(re.match(r"^\W*(?:yes|yeah|yep|no|nope|sometimes|often|a little|a lot|always|never|not really)\W*$",
                             quote, re.I)) if quote else False
        # The question stands on its own: no "You mentioned ..." lead (the therapist already knows
        # what the patient said; the finding being clarified is kept with the question internally).
        lead = ""
        _ = bare
        kb_q = (pattern.get("question") or "Could you tell me more about that?").strip()
        options = [_soft(o.get("label")) for o in pattern.get("answer_options") or [] if o.get("label")]
        used = set(st.setdefault("sources", []))
        asked = st["asked"]

        def contrast():
            if len(options) < 2:
                return None
            joined = ", ".join(f"“{o}”" for o in options[:-1]) + f" or “{options[-1]}”"
            return f"{lead}Which of these feels closer to your experience: {joined}?"

        builders = [
            ("adaptive", lambda: self._llm_question(ctx, item, asked)),
            ("kb", lambda: f"{lead}{kb_q}"),
            ("options", contrast),
            ("simple", lambda: f"{lead}Could you describe, in your own words, what that is like for you from day to day?"),
            ("gentle", lambda: f"{lead}Is there anything else you can tell me about how this shows up for you, "
                               f"even if it is hard to put into words?"),
        ]
        text, source = None, None
        for name, build in builders:
            if name in used and name != "adaptive":
                continue
            if name == "adaptive" and attempt not in (1, 4):
                continue
            candidate = build()
            if candidate and " ".join(candidate.lower().split()) not in {" ".join(a.lower().split()) for a in asked}:
                text, source = candidate, name
                break
        if not text:                                              # cannot happen with the builders above
            text, source = f"{lead}Could you tell me a little more about that?", "gentle"
        st["sources"].append(source)
        asked.append(text)
        return text, source

    def _llm_question(self, ctx, item, asked):
        """Adaptive, neutral question from the existing question generator, accepted only if the
        existing validators pass (no chakra words, not leading, not a duplicate, ...)."""
        dyn = self.dynamic
        if dyn is None or not settings.dynamic_questions_enabled:
            return None
        try:
            from app.services.question_validators import validate_generated_question
            labels = [o.get("label") for o in item["pattern"].get("answer_options") or []]
            interps = [{"id": f"S1-{chr(65 + i)}", "theme": _theme(l)} for i, l in enumerate(labels) if l]
            all_asked = [*(ctx.patient_state.get("asked_questions") or []), *asked]
            context = {
                "selected_area": None, "area_attributes": [], "unexplored_attributes": [],
                "latest_patient_answer": item["quote"], "question_that_was_answered": None,
                "current_concern": " ".join(ctx.patient_state.get("opening_responses") or [])[:600] or None,
                "recent_conversation": [],
                "signals": [{"signal_id": "S1", "patient_words": item["quote"] or item["terms"][0],
                             "recognised_as": item["terms"][0], "from_latest_answer": True,
                             "interpretations": interps, "open_details": ["distinguish_interpretations"]}],
                "recommended_focus": "S1: ask a neutral question whose answer shows which interpretation fits",
                "patient_background": None, "baseline_ratings_0_to_10": None, "session_memory": None,
                "approved_example_questions_for_this_area": [item["pattern"].get("question")],
                "already_asked": all_asked[-15:], "patient_language": "English", "selection_priority": [],
            }
            out = dyn.generator.generate_question(context)
            check, cleaned = validate_generated_question(
                out, guidance=dyn.guidance, quadrant_attributes=[], signal_ids={"S1"},
                interpretation_ids={i["id"]: "S1" for i in interps},
                interpretation_themes={i["id"]: i["theme"] for i in interps},
                asked_questions=all_asked, patient_corpus=dyn._patient_corpus(ctx),
                extra_chakra_terms=getattr(dyn, "_chakra_terms", []))
            if check.ok and not _CHAKRA_WORDS.search(cleaned):
                return cleaned
            log.info("clarification question rejected by validators: %s", check.errors)
        except Exception:  # noqa: BLE001 - the KB wording is always available
            log.exception("adaptive clarification question unavailable; using the KB question")
        return None

    # ------------------------------------------------------------------ the patient's answer
    def map_answer(self, pattern, text) -> tuple[str | None, str]:
        """One KB option's chakra, or (None, reason). Matches ONLY the authoritative KB options."""
        text = " ".join((text or "").split())
        options = [o for o in pattern.get("answer_options") or [] if o.get("label") and o.get("points_to_chakra")]
        if not text or not options:
            return None, "empty"
        if _UNCLEAR.match(text):
            return None, "unclear_answer"
        low = text.lower()
        for o in options:
            if _soft(o["label"]).lower() in low:
                return o["points_to_chakra"], "quoted_option"
        ans = _stems(text)
        scored = sorted(((len(ans & _stems(o["label"])), o["points_to_chakra"]) for o in options), reverse=True)
        if scored[0][0] >= 1 and (len(scored) == 1 or scored[0][0] > scored[1][0]):
            return scored[0][1], "word_overlap"
        if self.embedder is not None:
            try:
                import numpy as np
                q = np.asarray(self.embedder.encode_query(text))
                docs = np.asarray(self.embedder.encode_documents([_theme(o["label"]) for o in options]))
                sims = sorted(((float(q @ d), o["points_to_chakra"]) for d, o in zip(docs, options)), reverse=True)
                if sims[0][0] >= settings.clarification_embedding_min and (
                        len(sims) == 1 or sims[0][0] - sims[1][0] >= settings.clarification_embedding_margin):
                    return sims[0][1], f"semantic_similarity_{sims[0][0]:.2f}"
            except Exception:  # noqa: BLE001
                log.exception("semantic mapping of a clarification answer failed")
        return None, "no_single_option_identified"

    def handle_answer(self, svc, ctx, sid, question_id, text) -> dict:
        state = self._state(ctx)
        for f in state.get("followups", []):
            if (f.get("open") or {}).get("question_id") == question_id:
                f["open"], f["done"] = None, True        # the answer went through normal extraction with the question
                return {"status": "RECORDED", "key": f["key"]}
        key = next((k for k, v in state["items"].items() if (v.get("open") or {}).get("question_id") == question_id), None)
        if key is None:
            return {"status": "IGNORED"}
        st = state["items"][key]
        st["open"] = None
        st["attempts"] += 1
        item = next((i for i in self.pending(ctx) if i["key"] == key), None)
        if item is None:                      # nothing left to clarify for this pattern
            return {"status": "RESOLVED", "key": key}
        chakra, how = self.map_answer(item["pattern"], text)
        if chakra is None:
            ctx.audit("CLARIFICATION_UNCLEAR", key=key, attempts=st["attempts"], reason=how)
            return {"status": "UNCLEAR", "key": key, "attempts": st["attempts"], "reason": how,
                    "terms": item["terms"], "will_ask_again": st["attempts"] < settings.clarification_max_attempts}
        return self._apply(svc, ctx, sid, item, chakra, how, note="Mapped from the patient's answer to the KB clarification question.")

    def _apply(self, svc, ctx, sid, item, chakra, how, note) -> dict:
        state = self._state(ctx)
        resolved, unmappable = [], []
        for ev_id in item["evidence_ids"]:
            ev = next((e for e in ctx.evidence if e.evidence_id == ev_id), None)
            if ev is None:
                continue
            done = False
            for member in self._members(ctx, ev):
                valid = {i.chakra for i in self.indicators.get_by_id(member.canonical_indicator_id)}
                if chakra in valid:
                    svc.resolve_ambiguity(sid, member.evidence_id, chakra, therapist_note=note)
                    done = True
                    break
            (resolved if done else unmappable).append(ev.indicator_term or ev_id)
            if not done:
                state["unmappable"].append(ev_id)     # the chosen option does not apply to this indicator
        ctx.audit("CLARIFICATION_RESOLVED", key=item["key"], selected_chakra=chakra, how=how,
                  resolved=resolved, not_applicable=unmappable)
        changed = [m.model_dump() for ev_id in item["evidence_ids"]
                   for ev in ctx.evidence if ev.evidence_id == ev_id for m in self._members(ctx, ev)]
        return {"status": "RESOLVED", "key": item["key"], "selected_chakra": chakra, "how": how,
                "resolved": resolved, "not_applicable": unmappable, "updated_evidence": changed}

    # ------------------------------------------------------------------ therapist decides
    def choose(self, svc, ctx, sid, key, chakra, note=None) -> dict:
        item = next((i for i in self.pending(ctx) if i["key"] == key), None)
        if item is None:
            raise ValueError("There is nothing left to clarify for this item")
        if not chakra:                                   # leave it unresolved, on purpose and on the record
            state = self._state(ctx)
            state["left_open"].extend(item["evidence_ids"])
            ctx.audit("CLARIFICATION_LEFT_UNRESOLVED", key=key, note=note)
            return {"status": "LEFT_UNRESOLVED", "key": key, "terms": item["terms"]}
        allowed = {o.get("points_to_chakra") for o in item["pattern"].get("answer_options") or []}
        if chakra not in allowed:
            raise ValueError("That chakra is not one of the KB answer options for this question")
        return self._apply(svc, ctx, sid, item, chakra, "therapist_choice",
                           note=note or "Chosen by the therapist after the patient's answers were unclear.")
