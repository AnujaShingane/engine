"""Adaptive chakra assessment: demographics -> hypotheses -> targeted questions -> ranked chakras.

Flow (one question at a time, the therapist reads it aloud and records the answer)

  1. start()   demographic form + baseline + therapist context
               -> DemographicAnalyzer (rules + patient's own words + validated local-LLM analysis)
               -> suspected chakras, not-applicable chakras / quadrants / indicators
               -> an adaptive OPENING question about the patient's own situation
  2. next()    the planner picks the next question, in this order:
                 a. an open clarification (one indicator that maps to several chakras, e.g. Fear ->
                    Root "unsafe / insecure" vs Throat "afraid to speak / being judged"): the KB
                    disambiguation question, asked like any other question
                 b. a chakra that came up in the patient's answers but was NOT suspected
                    (emerging) -> confirmation questions
                 c. the suspected chakras, highest working hypothesis first -> confirm / rule out
                 d. a short screen of the remaining applicable chakras so nothing is skipped
               Each question targets ONE KB indicator, names its keyword (so a bare Yes / No maps
               to that indicator), and is placed in a quadrant that fits the indicator AND the
               patient (Profession / Personal Interests are never used for a young child, ...).
  3. answer()  goes through the normal evidence pipeline (safety -> extraction -> KB matching ->
               ambiguity -> deterministic scoring); a Yes / No to a targeted question is evidence
               for / against exactly its indicator. Every answer re-evaluates every chakra:
               confirmed / rejected / still open, and new chakras are picked up.
  4. ranking() all seven chakras, most imbalanced first, from the deterministic evidence score.

The working hypotheses only decide WHICH question comes next. A chakra is imbalanced only because
the evidence score says so (KB: demographics_not_evidence). Patient-facing text never names chakras.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
from pathlib import Path

from app.core.config import settings
from app.core.enums import AssessmentStage, EvidenceStatus
from app.engine.demographic_analyzer import DemographicAnalyzer, build_profile, _load_json
from app.engine.patient_profile import adapt_question
from app.engine.scoring_engine import is_imbalanced
from app.knowledge.indicator_repository import normalize_term

log = logging.getLogger("anahat.adaptive")

_CHAKRA_WORDS = re.compile(r"\bchakras?\b|\b(?:energy|imbalance[sd]?|blockages?|diagnos\w*|disorder|aura)\b", re.I)
PURPOSE_LABELS = {
    "opening": "Opening question",
    "probe": "Focused question",
    "confirm_new": "Follow-up question",
    "clarify": "Clarifying question",
    "screen": "Quick check",
    "follow_up": "Follow-up",
    "explore": "Exploring this area",
    "deep_dive": "Deep dive",
    "intensity": "How strong is it",
    "ai_confirm": "Follow-up question",
}
ACTIVE = ("suspected", "emerging", "screening")
DECIDED = ("confirmed", "rejected", "cleared")
# KB ailment-chart entries that are plain body parts: any mention of the word matches them ("cold hands" ->
# Hands). They are never an opening topic, and they do not make an AI sign a "KB sign".
_BODY_PART_TERMS = {"hands", "feet", "legs", "eyes", "ears", "skin", "throat", "breasts", "anus", "genitals", "bowels",
                    "joints", "liver", "lungs", "spleen", "thymus", "thyroid", "uterus", "toes big toe", "toes littlest",
                    "heart general", "heart problems general", "glands gonads", "glands pancreas", "glands pineal",
                    "glands pituitary", "glands thymus", "glands thyroid parathyroid", "glands adrenals"}


def _norm_q(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


class AdaptiveAssessmentService:
    def __init__(self, svc, llm=None):
        self.svc = svc
        self.kb, self.indicators = svc.kb, svc.indicators
        self.cfg = _load_json(settings.adaptive_config_path, {})
        self.rules = _load_json(settings.demographic_rules_path, {})
        # AI reasoning lane settings (follow-up questions for AI-suspected chakras, mid-session re-reads)
        self.ai_cfg = _load_json(settings.llm_reasoning_config_path, {}) if settings.llm_reasoning_enabled else {}
        self.limits = self.cfg.get("limits") or {}
        self.dcfg = self.cfg.get("decision") or {}
        self.analyzer = DemographicAnalyzer(self.kb, self.indicators, getattr(svc, "answer_context", None),
                                            getattr(svc, "hypotheses", None), rules=self.rules, cfg=self.cfg)
        self._llm = llm
        self.terms = {}
        for term, entry in (self.cfg.get("terms") or {}).items():
            kb = self.analyzer.kb_term(term)
            if kb:
                self.terms[normalize_term(kb)] = {**entry, "term": kb}
            else:
                log.warning("adaptive config term %r is not a KB indicator term; ignored", term)
        self.banks = {c: [t for t in (self.cfg.get("chakra_probe_banks") or {}).get(c, []) if self.analyzer.kb_term(t)]
                      for c in self.kb.chakra_names}
        self.quadrants = [q for q in self.cfg.get("assessment_quadrants") or [] if q in self.kb.quadrant_names]
        self.opposites = {normalize_term(k): [str(x).lower() for x in v]
                          for k, v in (self.cfg.get("healthy_opposites") or {}).items() if not k.startswith("_")}
        # semantic second opinion for RED safety keywords (context rules work without the model)
        if getattr(svc, "safety", None) is not None:
            svc.safety.semantic_check = settings.safety_semantic_check
            if settings.safety_semantic_check:
                svc.safety.verifier = self._safety_verifier

    def _safety_verifier(self, text):
        llm = self.llm
        if not llm or not llm.available():
            return None
        try:
            from app.llm.adaptive_prompts import SafetyJudgement, build_safety_messages
            out = llm.complete(build_safety_messages(text), SafetyJudgement, timeout=15, temperature=0.0)
            return out.model_dump()
        except Exception:  # noqa: BLE001 - keywords + context rules decide
            return None

    # ------------------------------------------------------------------ infra
    @property
    def llm(self):
        if self._llm is None and settings.adaptive_llm_enabled:
            try:
                from app.llm.adaptive_llm import AdaptiveLLM
                self._llm = AdaptiveLLM()
            except Exception:  # noqa: BLE001
                log.exception("adaptive LLM unavailable")
                self._llm = False
        return self._llm or None

    @staticmethod
    def _st(ctx) -> dict | None:
        return ctx.patient_state.get("adaptive")

    def _require(self, ctx) -> dict:
        st = self._st(ctx)
        if not st:
            raise ValueError("The adaptive assessment has not been started for this session")
        return st

    def _profile(self, ctx):
        st = self._st(ctx) or {}
        stages = self.rules.get("life_stages") or []
        p = build_profile(st.get("demographics"), ctx.baseline, st.get("therapist_context"), stages=stages)
        issue = p.intake_text()
        ctx.patient_state["current_issue"] = issue
        ctx.patient_state["_profile_cache"] = (issue, p)
        ctx.patient_state["patient_profile"] = p.as_dict()
        return p

    # ------------------------------------------------------------------ 1. start
    def start(self, sid, demographics: dict | None, therapist_context: str | None = None, *, use_llm: bool = True):
        ctx = self.svc._ctx(sid)
        guard = self.svc._guard_safety(ctx)
        if guard:
            return guard
        if ctx.patient_state.get("final_chakra_evaluated"):
            raise ValueError("The assessment has ended")
        st = self._st(ctx)
        if st:                                                    # idempotent: resume where it was
            return self._view(ctx, sid, self._plan(ctx, sid), include_analysis=True)
        st = {"version": 1, "demographics": copy.deepcopy(demographics or {}), "therapist_context": therapist_context,
              "questions": {}, "order": [], "pending": None, "answered": [], "quadrant_counts": {},
              "clar_run": 0, "seen_evidence": [], "complete": False, "screened": False, "messages": []}
        ctx.patient_state["adaptive"] = st
        profile = self._profile(ctx)
        llm_out = self._llm_analysis(profile) if use_llm else None
        analysis = self.analyzer.analyze(profile, llm_out)
        st["analysis"] = analysis
        st["llm_opening"] = (llm_out or {}).get("opening_question")
        if settings.chakra_hypotheses_enabled:
            ctx.patient_state["hypothesis_state"] = self.analyzer.hypothesis_state(analysis)
        na = {x["chakra"]: x["reason"] for x in analysis["not_applicable"]}
        suspected = {s["chakra"]: s for s in analysis["suspected"]}
        st["tracks"] = {}
        for c in self.kb.chakra_names:
            h = analysis["hypotheses"][c]
            st["tracks"][c] = {
                "chakra": c, "status": "not_applicable" if c in na else ("suspected" if c in suspected else "untested"),
                "origin": ("demographics" if c in suspected else None), "prior": h["prior"],
                "reasons": list(h["reasons"]), "probe_terms": list(h["terms"]), "asked_terms": [],
                "primary_concern": bool(h.get("primary_concern")),
                "probes": 0, "positive": 0, "negative": 0, "neutral": 0, "evidence_terms": [],
                "decision_reason": na.get(c), "reopened": False}
        # AI reasoning lane leads: chakras the model reads from the form that the KB table cannot reach.
        # They are checked with follow-up questions about the model's own signs; they never enter the
        # KB hypothesis score and are reported with source "ai" only if the answers support them.
        for lead in (analysis.get("ai_leads") or []) if self.ai_cfg.get("enabled", True) else []:
            t = st["tracks"].get(lead["chakra"])
            if not t or t["status"] == "not_applicable":
                continue
            if t["status"] == "untested":
                t["status"], t["origin"] = "suspected", "ai"
            t["ai_signs"] = list(lead["signs"])
            t["ai_likelihood"] = lead.get("likelihood", 0.0)
            t["ai_asked"], t["ai_asked_signs"] = 0, []
            t["reasons"].insert(0, "AI reasoning (not in the KB table): " + (lead.get("reason") or "fits the patient's words"))
        ctx.patient_state["inapplicable_quadrants"] = dict(analysis["excluded_quadrants"])
        ctx.stage = AssessmentStage.PERSONALIZED_QUESTIONS.value
        ctx.audit("ADAPTIVE_ASSESSMENT_STARTED", suspected=list(suspected), not_applicable=list(na),
                  rules=[r["rule"] for r in analysis["rules_fired"]], llm_used=analysis["llm_used"],
                  ai_leads=[x["chakra"] for x in analysis.get("ai_leads") or []])
        self._intake_evidence(sid, ctx, profile)
        self._sync(ctx, sid)
        return self._view(ctx, sid, self._plan(ctx, sid), include_analysis=True)

    def _intake_evidence(self, sid, ctx, profile):
        """The patient's / therapist's OWN free-text words on the form are evidence like any answer."""
        if not settings.adaptive_intake_evidence or ctx.patient_state.get("intake_analysed"):
            return
        text = profile.free_text()
        if len(text) < 20 or self.svc.llm is None or self.svc.retriever is None:
            return
        try:
            self.svc._analyse_intake(sid, ctx, text)
        except Exception:  # noqa: BLE001
            log.exception("intake evidence failed; continuing")
        ctx.stage = AssessmentStage.PERSONALIZED_QUESTIONS.value

    def _llm_analysis(self, profile) -> dict | None:
        llm = self.llm
        if not llm or not llm.available():
            return None
        try:
            from app.llm.adaptive_prompts import DemographicLLMAnalysis, build_analysis_messages
            chakra_kb = {}
            for c in self._chakra_master():
                chakra_kb[c["name"]] = {"themes": c.get("core_themes", [])[:5], "associated_with": c.get("associated_with", [])[:8],
                                        "deficiency": (c.get("deficiency_signs") or {}).get("emotional_behavioral", [])[:8]}
            na = {x for x in (self.analyzer.applicability(profile)["not_applicable_chakras"])}
            allowed = {}
            for ind in self.indicators.all():
                if ind.chakra in self.kb.chakra_names and ind.chakra not in na and ind.domain in {"emotion", "behaviour", "symptom"}:
                    allowed.setdefault(ind.chakra, [])
                    if ind.term not in allowed[ind.chakra] and (ind.domain != "symptom" or normalize_term(ind.term) in self.terms):
                        allowed[ind.chakra].append(ind.term)
            pre = self.analyzer.analyze(profile, None)
            leads = [{"rule": r["reason"], "indicators": r["indicators"]} for r in pre["rules_fired"]][:10]
            msgs = build_analysis_messages(profile.llm_view(), chakra_kb, allowed, leads, self._rag_snippets(profile))
            out = llm.complete(msgs, DemographicLLMAnalysis, timeout=settings.adaptive_llm_analysis_timeout_seconds)
            data = out.model_dump()
            log.info("ADAPTIVE LLM ANALYSIS | suspected=%s", [(s["chakra"], s["likelihood"]) for s in data["suspected"]])
            return data
        except Exception as exc:  # noqa: BLE001 - rules alone are enough
            log.warning("adaptive LLM analysis skipped: %s", type(exc).__name__)
            return None

    def _chakra_master(self) -> list[dict]:
        p = Path(settings.kb_path)
        if not p.is_absolute():
            p = Path(__file__).resolve().parents[2] / p
        try:
            return json.loads((p / "structured" / "chakra_master.json").read_text(encoding="utf-8")).get("chakras", [])
        except (OSError, ValueError):
            return []

    def _rag_snippets(self, profile, limit=4) -> list[str]:
        """KB passages (Qdrant knowledge collection) relevant to the patient's form, if retrieval is up."""
        retr = getattr(self.svc, "question_retriever", None) or None
        query = " ".join(x for x in [", ".join(profile.concerns or []), profile.additional_info or "",
                                       profile.sleep or "", profile.occupation or "", profile.stage_label] if x).strip()
        if retr is None or not query:
            return []
        try:
            out = []
            for r in retr.search(query)[: limit * 2]:
                payload = getattr(r, "payload", {}) or {}
                text = payload.get("text") or payload.get("content") or payload.get("chunk_text") or ""
                if text and payload.get("document_type") != "question_bank":
                    out.append(" ".join(text.split())[:500])
                if len(out) >= limit:
                    break
            return out
        except Exception:  # noqa: BLE001
            return []

    # ------------------------------------------------------------------ 2. next question
    def next(self, sid):
        ctx = self.svc._ctx(sid)
        self._require(ctx)
        guard = self.svc._guard_safety(ctx)
        if guard:
            return {**guard, "board": self.board(ctx, sid)}
        self._sync(ctx, sid)
        return self._view(ctx, sid, self._plan(ctx, sid))

    def _plan(self, ctx, sid) -> dict | None:
        """The next question, or None when the therapist has to decide (choose / continue / move a
        quadrant) or the session is complete. The AI only SUGGESTS quadrants; it never switches the
        quadrant on its own."""
        st = self._st(ctx)
        if st.get("pending"):
            return st["questions"][st["pending"]]
        if st.get("complete") or ctx.patient_state.get("final_chakra_evaluated"):
            return None
        if not st["order"]:
            return self._register(ctx, self._opening(ctx), purpose="opening", quadrant=None, terms=[], chakras=[])
        asked = len([q for q in st["questions"].values() if q["purpose"] not in ("clarify", "intensity")])
        # a. clarification of an ambiguous indicator (a side step in any quadrant, at most N in a row)
        if st.get("clar_run", 0) < int(self.limits.get("max_consecutive_clarifications", 2)):
            q = self._clarification(ctx, sid)
            if q:
                st["clar_run"] = st.get("clar_run", 0) + 1
                return q
        st["clar_run"] = 0
        budget = int(self.limits.get("max_questions", 30))
        if asked >= budget and not st.get("sweep"):
            if self._sweep_targets(ctx) or self._context_pending(ctx) or self._named_pending(ctx):
                # never end with a chakra nobody asked about: a short quick-check round comes first
                st["sweep"], st["awaiting"] = "budget", None
                ctx.audit("ADAPTIVE_COVERAGE_SWEEP", reason="budget", chakras=self._sweep_targets(ctx))
            else:
                missing = self._missing_intensity(ctx)
                if missing:
                    return self._intensity_question(ctx, missing[0], st.get("current_quadrant"))
                return self._finish(ctx, "The question budget for this session is used up.")
        if st.get("sweep"):
            if asked < budget + int(self.limits.get("coverage_extra_questions", 8)):
                q = self._coverage_question(ctx, sid)
                if q:
                    return q
            missing = self._missing_intensity(ctx)
            if missing:
                return self._intensity_question(ctx, missing[0], st.get("current_quadrant"))
            st["sweep"] = None
            self._settle_open(ctx, sid, "Quick-check round finished: decided from the answers given.")
            return self._finish(ctx, "Every applicable chakra has been checked."
                                + (" Some could not be checked further." if self._coverage_open(ctx) else ""))
        if st.get("awaiting"):
            return None                                   # waiting for the therapist's decision
        cq = st.get("current_quadrant")
        if not cq:
            st["awaiting"] = {"kind": "choose_quadrant"}
            return None
        stats = self._qstats(st, cq)
        mode = st.get("quadrant_mode", "normal")
        limit = int(self.limits.get("deep_questions_per_pass" if mode == "deep" else "questions_per_pass", 3))
        if stats["pass_count"] >= limit:
            missing = self._missing_intensity(ctx, cq)
            if missing:
                return self._intensity_question(ctx, missing[0], cq)
            st["awaiting"] = {"kind": "quadrant_decision", "quadrant": cq, "reason": "pass_complete"}
            self._ai_rerun(ctx, sid)
            return None
        q = self._question_in_quadrant(ctx, sid, cq, mode)
        if q:
            return q
        missing = self._missing_intensity(ctx, cq)
        if missing:
            return self._intensity_question(ctx, missing[0], cq)
        st["awaiting"] = {"kind": "quadrant_decision", "quadrant": cq, "reason": "quadrant_exhausted"}
        self._ai_rerun(ctx, sid)
        return None

    # ------------------------------------------------------------------ AI reasoning lane (follow-ups + re-reads)
    def _ai_lane(self):
        return getattr(self.svc, "ai_lane", None) if self.ai_cfg.get("enabled", True) else None

    def _ai_rerun(self, ctx, sid):
        """Re-read the transcript when an area pass closes: a chakra the model now sees (from its own
        knowledge / the KB text) that the KB lane has no evidence for gets AI follow-up questions in the
        next pass. Never changes any KB result."""
        lane = self._ai_lane()
        st = self._st(ctx)
        if lane is None or not (self.ai_cfg.get("run_at") or {}).get("quadrant_decision", True):
            return
        if st.get("ai_runs", 0) >= int(self.ai_cfg.get("max_mid_session_runs", 3)):
            return
        llm = self.llm
        if not llm or not llm.available():
            return
        st["ai_runs"] = st.get("ai_runs", 0) + 1
        profile = ctx.patient_state["_profile_cache"][1] if ctx.patient_state.get("_profile_cache") else self._profile(ctx)
        live = self._live(ctx, sid)
        kb_findings = [{"chakra": c, "indicators": v.get("terms") or []} for c, v in live.items() if is_imbalanced(v.get("status"))]
        result = lane.run(ctx, llm, stage="mid", profile_view=profile.llm_view(), kb_findings=kb_findings,
                          ai_confirmations=st.get("ai_confirmations") or [])
        if not result:
            return
        st["ai_reasoning_mid"] = result
        for item in result.get("chakras") or []:
            t = st["tracks"].get(item["chakra"])
            if not t or t["status"] == "not_applicable":
                continue
            if is_imbalanced((live.get(item["chakra"]) or {}).get("status")):
                continue                                   # the KB lane already has it
            known = {normalize_term(s["sign"]) for s in t.get("ai_signs") or []}
            for s in item["signs"]:
                if s.get("via", "").startswith("follow-up") or normalize_term(s["sign"]) in known:
                    continue
                t.setdefault("ai_signs", []).append({"sign": s["sign"], "quote": s["quote"], "life_area": s.get("life_area")})
                known.add(normalize_term(s["sign"]))
            if t.get("ai_signs") and t["status"] == "untested":
                t["status"], t["origin"] = "suspected", "ai"
            t.setdefault("ai_asked", 0)
            t.setdefault("ai_asked_signs", [])
            t["ai_likelihood"] = max(float(t.get("ai_likelihood") or 0.0), float(item.get("confidence") or 0.0))
            if not any(str(r).startswith("AI reasoning") for r in t["reasons"]):
                t["reasons"].insert(0, "AI reasoning (not in the KB table): " + (item.get("reason") or "indicated by the patient's words"))

    def _sign_is_kb(self, sign: str) -> bool:
        """A sign that names a KB indicator ('low blood pressure', 'tired') belongs to the KB lane, which asks
        about it with its own targeted question; AI follow-ups are only for signs the KB table cannot ask."""
        ac = getattr(self.svc, "answer_context", None)
        if ac is None or not sign:
            return False
        sign_words = {w for w in re.findall(r"[a-z']+", sign.lower()) if len(w) >= 3 and w not in ("and", "the", "when", "you", "my")}
        try:
            for hit in ac.expected_indicators(sign):
                if normalize_term(hit["term"]) in _BODY_PART_TERMS:
                    continue                                       # "cold hands" is not the body-part entry 'Hands'
                matched = {w for w in re.findall(r"[a-z']+", (hit.get("matched") or "").lower()) if len(w) >= 3}
                if not sign_words or len(matched & sign_words) / len(sign_words) >= 0.5:
                    return True                                    # the KB keyword IS the sign ("low blood pressure", "tired")
            return bool(ac.phrase_concepts(sign, self.cfg.get("symptom_backstop") or {}))
        except Exception:  # noqa: BLE001
            return False

    def _ai_confirm_question(self, ctx, quadrant) -> dict | None:
        """One follow-up question about a sign the AI lane found ('Do your hands often feel cold?'),
        for a chakra the model suspects but the KB table cannot reach. Up to N per chakra."""
        if self._ai_lane() is None:
            return None
        st = self._st(ctx)
        per = int((self.ai_cfg.get("follow_up") or {}).get("confirm_questions_per_chakra", 2))
        stats = self._qstats(st, quadrant) if quadrant else {"pass_count": 1}
        for c, t in sorted(st["tracks"].items(), key=lambda kv: -float(kv[1].get("ai_likelihood") or 0.0)):
            signs = t.get("ai_signs") or []
            if not signs or t["status"] in ("not_applicable", "confirmed") or t.get("ai_asked", 0) >= per:
                continue
            asked = {normalize_term(x) for x in t.get("ai_asked_signs") or []}
            pending = [s for s in signs if normalize_term(s["sign"]) not in asked and not self._sign_is_kb(s["sign"])]
            if not pending:
                continue
            area_of = lambda s: s.get("life_area") if s.get("life_area") in self.quadrants else None  # noqa: E731
            here = [s for s in pending if quadrant is None or area_of(s) in (None, quadrant)]
            if not here:
                if stats.get("pass_count", 0) < 1:
                    continue                                 # this area just opened: its own questions first
                here = pending                               # elsewhere: ask anyway, with the sign's own area lead
            s = here[0]
            area = quadrant or area_of(s) or next(iter((self.cfg.get("domain_quadrants") or {}).get("symptom") or ["Physical Nature"]))
            text, source = self._write_ai_probe(ctx, s["sign"], area_of(s) or area)
            t["ai_asked"] = t.get("ai_asked", 0) + 1
            t.setdefault("ai_asked_signs", []).append(s["sign"])
            return self._register(ctx, text, purpose="ai_confirm", quadrant=area, terms=[], chakras=[c], source=source,
                                  reason=(f"AI reasoning (not in the KB table) suspects {c} from \"{(s.get('quote') or '')[:70]}\"; "
                                          f"checking '{s['sign']}'."),
                                  extra={"ai_sign": s["sign"], "ai_quote": s.get("quote")})
        return None

    def _write_ai_probe(self, ctx, sign: str, quadrant: str | None) -> tuple[str, str]:
        profile = ctx.patient_state["_profile_cache"][1] if ctx.patient_state.get("_profile_cache") else self._profile(ctx)
        lead = (self.cfg.get("quadrant_leads") or {}).get(quadrant or "", "")
        ask = f"do you often experience {sign}"
        template = f"{lead} {ask}?".strip()
        template = template[0].upper() + template[1:]
        template = adapt_question(template, profile, quadrant) if settings.adapt_questions_to_patient else template
        asked = [q["text"] for q in self._st(ctx)["questions"].values()]
        llm = self.llm
        if llm and llm.available():
            try:
                from app.llm.adaptive_prompts import WrittenQuestion, build_probe_messages
                st = self._st(ctx)
                dialogue = [{"q": (st["questions"].get(qid) or {}).get("text"),
                             "a": ((st["questions"].get(qid) or {}).get("answer") or "")[:240]} for qid in st["answered"][-3:]]
                context = {"keyword": sign.lower(), "keyword_phrase": sign.lower(), "area": quadrant, "area_lead": lead,
                           "patient": {"age": profile.age, "life_stage": profile.stage_label, "occupation": profile.occupation,
                                       "form_filled_by_caregiver": profile.form_for == "care"},
                           "recent_dialogue": dialogue, "already_asked": asked[-8:]}
                out = llm.complete(build_probe_messages(context), WrittenQuestion,
                                   timeout=settings.adaptive_llm_question_timeout_seconds)
                text = " ".join((out.question_text or "").split()) if out.status == "OK" else ""
                if text and self._valid_probe(text, sign, sign, asked) and self._respects_facts(ctx, text):
                    return (adapt_question(text, profile, quadrant) if settings.adapt_questions_to_patient else text), "llm"
            except Exception as exc:  # noqa: BLE001 - template is always available
                log.info("AI follow-up wording fell back to template: %s", type(exc).__name__)
        return template, "template"

    # ------------------------------------------------------------------ quadrant-scoped questioning
    @staticmethod
    def _qstats(st, quadrant) -> dict:
        qs = st.setdefault("quadrant_stats", {})
        return qs.setdefault(quadrant, {"asked": 0, "pass_count": 0, "deep_passes": 0, "explored_kb": [],
                                        "evidence_terms": [], "visits": 0})

    def _term_quadrants(self, term) -> list[str]:
        entry = self.terms.get(normalize_term(term)) or {}
        if entry.get("quadrants"):
            return list(entry["quadrants"])                 # where this indicator is asked naturally
        dom = self.analyzer.domain(term) or "emotion"
        return list((self.cfg.get("domain_quadrants") or {}).get(dom) or [])

    def _fitting_terms(self, ctx, chakra, quadrant, purpose) -> list[str]:
        """Untested KB indicators of this chakra that can be asked naturally in this quadrant."""
        st = self._st(ctx)
        t = st["tracks"][chakra]
        excluded = set(st["analysis"].get("excluded_indicators") or [])
        known = self._known_terms(ctx)
        provisional = [e.indicator_term for e in ctx.evidence
                       if e.status == EvidenceStatus.PROVISIONAL and not e.superseded and not e.twin_of
                       and self._positive(e) and chakra in self._ev_chakras(e)]
        pool = list(dict.fromkeys([*provisional, *t["probe_terms"], *self.banks.get(chakra, [])]) if purpose == "probe"
                    else dict.fromkeys([*provisional, *self.banks.get(chakra, []), *t["probe_terms"]]))
        out = []
        for i, term in enumerate(pool):
            kb = self.analyzer.kb_term(term)
            if not kb or normalize_term(kb) in known or normalize_term(kb) in excluded:
                continue
            assoc = self.analyzer.assoc(kb)
            if chakra not in assoc:
                continue
            if normalize_term(kb) not in self.terms and self.analyzer.domain(kb) == "symptom":
                continue
            if quadrant and quadrant not in self._term_quadrants(kb):
                continue
            if kb in provisional:
                key = (-1, i)                      # a loose signal from the patient's words: confirm it first
            else:
                key = (0, i) if purpose == "probe" else (int(len(assoc) > 1), -assoc[chakra], i)
            out.append((key, kb))
        out.sort(key=lambda x: x[0])
        return [kb for _, kb in out]

    def _question_in_quadrant(self, ctx, sid, quadrant, mode) -> dict | None:
        st = self._st(ctx)
        stats = self._qstats(st, quadrant)
        tracks = st["tracks"]
        live = self._live(ctx, sid)
        hyp = self._hyp_scores(ctx)
        last = st["questions"].get(st["answered"][-1]) if st["answered"] else None
        # deep dive: an open follow-up on what the patient said in this quadrant, then targeted probes
        if mode == "deep" and not (last and last.get("purpose") == "deep_dive" and last.get("quadrant") == quadrant):
            q = self._deep_follow_up(ctx, quadrant)
            if q:
                return q
        # something the patient brought up that fits this quadrant is confirmed first
        for c in sorted([c for c, t in tracks.items() if t["status"] == "emerging"],
                        key=lambda c: -live.get(c, {}).get("overall", 0)):
            terms = self._fitting_terms(ctx, c, quadrant, "confirm_new")
            # a feeling / behaviour the patient described is confirmed with feeling / behaviour questions
            # (not 'throat soreness' or 'neck pain' for 'I keep my feelings to myself')
            kinds = {self.analyzer.domain(x) for x in tracks[c]["evidence_terms"]} - {None}
            if kinds and "symptom" not in kinds:
                terms = [x for x in terms if self.analyzer.domain(x) != "symptom"]
            if terms:
                t = tracks[c]
                text, source = self._write_probe(ctx, terms[0], quadrant, "confirm_new")
                t["asked_terms"].append(terms[0])
                return self._register(ctx, text, purpose="confirm_new", quadrant=quadrant, terms=[terms[0]],
                                      chakras=[c], source=source, reason=self._reason(t, terms[0], "confirm_new"))
        # a chakra the AI reasoning lane suspects (no KB indicator reachable) is checked with a question about its own sign
        q = self._ai_confirm_question(ctx, quadrant)
        if q:
            return q
        # an area the form / answers already point to continues with a question about that context (after confirming anything new)
        cues = self._context_areas(ctx).get(quadrant)
        if cues and not stats.get("context_asked") and mode == "normal":
            q = self._context_question(ctx, quadrant, cues)
            if q:
                return q
        # complaints the form / therapist note name that fit this area are asked directly
        for term in self._named_pending(ctx, quadrant):
            q = self._named_question(ctx, term, quadrant)
            if q:
                return q
        # a quadrant entered for the first time opens with a KB (question-bank / RAG) question
        if mode == "normal" and stats["pass_count"] == 0 and not stats["explored_kb"] and not cues:
            q = self._kb_question(ctx, quadrant)
            if q:
                return q
        order = []
        order += [(c, "confirm_new") for c in sorted([c for c, t in tracks.items() if t["status"] == "emerging"],
                                                     key=lambda c: -live.get(c, {}).get("overall", 0))]
        # the patient's stated primary concern is probed first (policy; order only), then by hypothesis score
        order += [(c, "probe") for c in sorted([c for c, t in tracks.items() if t["status"] == "suspected"],
                                               key=lambda c: (not tracks[c].get("primary_concern"), -hyp.get(c, 0)))]
        order += [(c, "screen") for c in sorted([c for c, t in tracks.items() if t["status"] in ("untested", "screening")],
                                                key=lambda c: -hyp.get(c, 0))]
        for chakra, purpose in order:
            terms = self._fitting_terms(ctx, chakra, quadrant, purpose)
            if not terms:
                continue
            term = terms[0]
            t = tracks[chakra]
            if t["status"] == "untested":
                t["status"], t["origin"] = "screening", t["origin"] or "screening"
            text, source = self._write_probe(ctx, term, quadrant, purpose)
            t["asked_terms"].append(term)
            return self._register(ctx, text, purpose=purpose, quadrant=quadrant, terms=[term], chakras=[chakra],
                                  source=source, reason=self._reason(t, term, purpose))
        # nothing targeted fits here: another KB question of this quadrant keeps exploring (capped: generic
        # bank questions such as 'preferred learning style' add little once the area is known)
        if len(stats["explored_kb"]) >= int(self.limits.get("kb_explore_per_quadrant", 2)):
            return None
        return self._kb_question(ctx, quadrant)

    def _kb_question(self, ctx, quadrant) -> dict | None:
        """Next unasked question of this quadrant from the KB question bank (wording adapted to the
        patient). Its answer goes through full semantic extraction, so new chakras can surface."""
        st = self._st(ctx)
        stats = self._qstats(st, quadrant)
        try:
            page = self.svc.questions.next_questions(quadrant, stats["explored_kb"], 1)
        except Exception:  # noqa: BLE001
            return None
        if not page.get("questions"):
            return None
        kbq = page["questions"][0]
        stats["explored_kb"].append(kbq["id"])
        profile = ctx.patient_state["_profile_cache"][1] if ctx.patient_state.get("_profile_cache") else self._profile(ctx)
        text = " ".join(str(kbq.get("question") or kbq.get("text") or "").split())
        if not text:
            return None
        if settings.adapt_questions_to_patient:
            text = adapt_question(text, profile, quadrant)
        return self._register(ctx, text, purpose="explore", quadrant=quadrant, terms=[], chakras=[],
                              source="kb_question_bank",
                              reason=f"Open question from the {quadrant} question bank"
                                     + (f" ({kbq.get('attribute')})" if kbq.get("attribute") else "")
                                     + " to see what comes up in this area.",
                              extra={"kb_question_id": kbq["id"]})

    @staticmethod
    def _topic_phrase(term) -> str:
        """'Dissatisfaction / Unfulfilled Potential' -> 'the feeling of dissatisfaction'."""
        first = re.split(r"\s*/\s*", term or "")[0].strip().lower()
        return f"the {first}" if first else "this"

    def _deep_follow_up(self, ctx, quadrant) -> dict | None:
        """Deep dive: one open follow-up on a finding from this quadrant that has not been explored yet
        (when / trigger / how strong / impact), in the patient's own words where they gave some."""
        st = self._st(ctx)
        done = set(st.setdefault("deep_dived_terms", []))
        answered = [st["questions"][i] for i in st["answered"] if st["questions"][i].get("quadrant") == quadrant
                    and not st["questions"][i].get("skipped")]
        by_id = {e.evidence_id: e for e in ctx.evidence}
        pick = None
        for q in reversed(answered):
            for eid in q.get("evidence_ids") or []:
                e = by_id.get(eid)
                if e is None or e.superseded or not self._positive(e) or not e.indicator_term or e.indicator_term in done:
                    continue
                cl = getattr(self.indicators, "correlation_cluster", lambda _i: None)(e.canonical_indicator_id)
                if cl and cl in done:
                    continue
                pick = (e, q)
                break
            if pick:
                break
        if not pick:
            return None
        e, src_q = pick
        quote = (e.quote or "").strip()
        words = quote if len(quote.split()) >= 3 and not re.match(r"^(yes|yeah|no|sometimes|often)\b", quote, re.I) \
            else self._ask_phrase(e.indicator_term).replace("do you often ", "you often ").replace("do you ", "you ") \
            .replace("have you ", "you have ").replace("are you ", "you are ").replace("is there ", "there is ")
        asked = [q["text"] for q in st["questions"].values()]
        text, source = None, "template"
        llm = self.llm
        if llm and llm.available():
            try:
                from app.llm.adaptive_prompts import WrittenQuestion, build_followup_messages
                dialogue = [{"q": q["text"], "a": (q.get("answer") or "")[:240]} for q in answered[-3:]]
                out = llm.complete(build_followup_messages({"area": quadrant, "patient_words": words,
                                                            "patient_facts": self._facts(ctx),
                                                            "recent_dialogue": dialogue, "already_asked": asked[-8:]}),
                                   WrittenQuestion, timeout=settings.adaptive_llm_question_timeout_seconds)
                cand = " ".join((out.question_text or "").split()) if out.status == "OK" else ""
                if cand and self._valid_open(cand) and self._respects_facts(ctx, cand) \
                        and _norm_q(cand) not in {_norm_q(a) for a in asked}:
                    text, source = cand, "llm"
            except Exception:  # noqa: BLE001
                text = None
        if not text:
            topic = self._topic_phrase(e.indicator_term)
            text = (f"Let's look more closely at {topic}. When does it happen most, how strong does it feel, "
                    "and how does it affect your day?")
        done.add(e.indicator_term)
        cl = getattr(self.indicators, "correlation_cluster", lambda _i: None)(e.canonical_indicator_id)
        if cl:
            done.add(cl)
        st["deep_dived_terms"] = sorted(done)
        return self._register(ctx, text, purpose="deep_dive", quadrant=quadrant, terms=[], chakras=[], source=source,
                              reason=f"Deep dive in {quadrant} on '{e.indicator_term}': trigger, frequency, intensity and impact.")

    # ------------------------------------------------------------------ complaints named on the form / note
    def _named_terms(self, ctx) -> list[str]:
        """KB indicators the form or the therapist's note name in plain words (bone weakness, breathlessness,
        fibroid, menopause, grief ...). Each one is asked directly; an imbalance can hide in exactly these."""
        st = self._st(ctx)
        if st.get("named_terms") is not None:
            return st["named_terms"]
        p = ctx.patient_state["_profile_cache"][1] if ctx.patient_state.get("_profile_cache") else self._profile(ctx)
        text = " ".join(str(x) for x in [p.concern_text, p.additional_info, p.therapist_context,
                                          *(p.concern_options or [])] if x)
        low = text.lower().replace("’", "'")
        ac = getattr(self.svc, "answer_context", None)
        found = []
        aliases = {k: v for k, v in (self.cfg.get("named_complaint_aliases") or {}).items() if not k.startswith("_")}
        for word, term in aliases.items():
            if re.search(r"\b" + re.escape(word), low):
                found.append(term)
        if ac is not None and text:
            for c in [*ac.phrase_concepts(text, self.cfg.get("symptom_backstop") or {}),
                      *ac.keyword_concepts(text, domains=("emotion", "behaviour"))]:
                found.append(c["concept"])
            for hit in ac.expected_indicators(text):
                if hit.get("domain") == "symptom" and re.search(r"\b" + re.escape(re.split(r"\s*[/,]\s*", hit["term"])[0].lower()) + r"\b", low):
                    found.append(hit["term"])                    # the KB symptom name itself is in the text
        excluded = set(st["analysis"].get("excluded_indicators") or [])
        out = []
        for t in found:
            kb = self.analyzer.kb_term(t)
            if not kb or kb in out or normalize_term(kb) in excluded:
                continue
            assoc = self.analyzer.assoc(kb)
            if not any(st["tracks"].get(c, {}).get("status") not in (None, "not_applicable") for c in assoc):
                continue                                      # no scoreable chakra (e.g. 'varies') or not applicable
            out.append(kb)
        st["named_terms"] = out
        return out

    def _named_pending(self, ctx, quadrant=None) -> list[str]:
        st = self._st(ctx)
        asked = {normalize_term(t) for q in st["questions"].values() if q["answered"] or q["id"] == st.get("pending")
                 for t in (q.get("target_terms") or [])}
        known = self._known_terms(ctx)
        out = []
        for t in self._named_terms(ctx):
            if normalize_term(t) in asked or normalize_term(t) in known:
                continue
            if quadrant and quadrant not in self._term_quadrants(t):
                continue
            out.append(t)
        return out

    def _named_question(self, ctx, term, quadrant) -> dict | None:
        st = self._st(ctx)
        assoc = self.analyzer.assoc(term)
        chakras = [c for c in sorted(assoc, key=lambda c: -assoc[c]) if st["tracks"].get(c, {}).get("status") != "not_applicable"]
        if not chakras:
            return None
        t = st["tracks"][chakras[0]]
        if t["status"] == "untested":
            t["status"], t["origin"] = "screening", t["origin"] or "named"
        t["asked_terms"].append(term)
        text, source = self._write_probe(ctx, term, quadrant, "probe")
        return self._register(ctx, text, purpose="probe", quadrant=quadrant, terms=[term], chakras=chakras[:1],
                              source=source, reason=f"Named on the form / therapist note: checking '{term}'.",
                              extra={"named": True})

    # ------------------------------------------------------------------ missing intensity (severity)
    def _missing_intensity(self, ctx, quadrant=None) -> list:
        """Confirmed findings whose strength the patient never stated. Without it they count as Mild and a
        real imbalance can look like a minor sign, so the AI asks before an area closes / the session ends."""
        st = self._st(ctx)
        asked = set(st.setdefault("intensity_asked", []))
        qids = None
        if quadrant:
            qids = {st["questions"][i].get("response_id") for i in st["answered"]
                    if st["questions"][i].get("quadrant") == quadrant}
        out, groups = [], set()
        for e in ctx.evidence:
            if (e.superseded or e.twin_of or e.intensity or not self._positive(e)
                    or e.status not in (EvidenceStatus.CONFIRMED, EvidenceStatus.RESOLVED_AFTER_CLARIFICATION)):
                continue
            if e.evidence_id in asked or (qids is not None and e.response_id not in qids):
                continue
            g = self.indicators.group_key(e.canonical_indicator_id) if hasattr(self.indicators, "group_key") else e.indicator_term
            if g in groups:
                continue
            groups.add(g)
            out.append(e)
        return out[:int(self.limits.get("intensity_questions_max", 8))]

    def _intensity_question(self, ctx, ev, quadrant) -> dict:
        st = self._st(ctx)
        st.setdefault("intensity_asked", []).append(ev.evidence_id)
        topic = re.split(r"\s*/\s*", ev.indicator_term or "this")[0].lower()
        text = f"Thinking about {topic}, how strong is it for you right now: mild, moderate or severe?"
        return self._register(ctx, text, purpose="intensity", quadrant=quadrant, terms=[], chakras=[],
                              source="template", reason=f"Strength of '{ev.indicator_term}' was not stated.",
                              extra={"evidence_id": ev.evidence_id})

    _LEVEL = [("Severe", r"\b(severe|very (?:strong|bad|much)|extreme(?:ly)?|unbearable|a lot|constant(?:ly)?|all the time)\b"),
              ("Moderate", r"\b(moderate(?:ly)?|medium|quite|fairly|considerabl[ey]|often)\b"),
              ("Mild", r"\b(mild(?:ly)?|slight(?:ly)?|a little|a bit|low|not much|occasional(?:ly)?|sometimes)\b")]

    def _answer_intensity(self, sid, ctx, st, q, text):
        level = next((lvl for lvl, rx in self._LEVEL if re.search(rx, text, re.I)), None)
        q["answered"], q["answer"] = True, text[:2000]
        st["answered"].append(q["id"])
        if st.get("pending") == q["id"]:
            st["pending"] = None
        if level:
            try:
                self.svc.answer_deep_dive(sid, q["evidence_id"], "intensity", level, raw_text=text)
            except ValueError:
                level = None
        q["outcome"] = {"form": "intensity", "intensity": level}
        ctx.audit("ADAPTIVE_INTENSITY_ANSWERED", evidence_id=q.get("evidence_id"), level=level)
        changes = self._sync(ctx, sid)
        view = self._view(ctx, sid, self._plan(ctx, sid))
        view.update({"answer_status": "RECORDED", "answered_question": q, "outcome": q["outcome"], "changes": changes,
                     "analysis": {"status": "INTENSITY_RECORDED", "evidence": [], "intensity": level},
                     "needs_follow_ups": False})
        return view

    # ------------------------------------------------------------------ known context (form + answers)
    def _context_areas(self, ctx) -> dict[str, list[str]]:
        """Life areas the form, the therapist's note or the answers already point to (e.g. family conflict,
        medication for anxiety). Top `max_areas` by the number of distinct cues; each one must be explored."""
        conf = self.cfg.get("context_areas") or {}
        areas = conf.get("areas") or {}
        st = self._st(ctx)
        excluded = st["analysis"].get("excluded_quadrants") or {}
        p = ctx.patient_state["_profile_cache"][1] if ctx.patient_state.get("_profile_cache") else self._profile(ctx)
        answers = [st["questions"][i].get("answer") or "" for i in st["answered"]]
        low = " ".join(str(x) for x in [p.concern_text, p.additional_info, p.therapist_context,
                                         *(p.concern_options or []), *answers] if x).lower().replace("’", "'")
        found = {}
        for quadrant, a in areas.items():
            if quadrant in excluded or quadrant not in self.quadrants:
                continue
            hits = [c for c in a.get("cues") or [] if re.search(r"\b" + re.escape(c.lower()), low)]
            if hits:
                found[quadrant] = hits
        top = sorted(found, key=lambda q: -len(found[q]))[:int(conf.get("max_areas", 4))]
        return {q: found[q][:3] for q in top}

    def _context_pending(self, ctx, exclude=None) -> list[str]:
        """Context areas not explored enough yet (context question not asked, or fewer than min answers)."""
        st = self._st(ctx)
        need = int((self.cfg.get("context_areas") or {}).get("min_questions", 2))
        out = []
        for q in self._context_areas(ctx):
            stats = self._qstats(st, q)
            if q != exclude and (not stats.get("context_asked") or stats["asked"] < need):
                out.append(q)
        return out

    def _context_question(self, ctx, quadrant, cues) -> dict | None:
        st = self._st(ctx)
        stats = self._qstats(st, quadrant)
        area = ((self.cfg.get("context_areas") or {}).get("areas") or {}).get(quadrant) or {}
        asked = [q["text"] for q in st["questions"].values()]
        text, source = None, "context_template"
        llm = self.llm
        if llm and llm.available():
            try:
                from app.llm.adaptive_prompts import WrittenQuestion, build_context_messages
                out = llm.complete(build_context_messages({"area": quadrant, "known_context": cues,
                                                           "patient_facts": self._facts(ctx), "already_asked": asked[-8:]}),
                                   WrittenQuestion, timeout=settings.adaptive_llm_question_timeout_seconds)
                cand = " ".join((out.question_text or "").split()) if out.status == "OK" else ""
                if cand and self._valid_open(cand) and self._respects_facts(ctx, cand) \
                        and _norm_q(cand) not in {_norm_q(a) for a in asked}:
                    text, source = cand, "context_llm"
            except Exception:  # noqa: BLE001
                text = None
        text = text or area.get("question")
        if not text or _norm_q(text) in {_norm_q(a) for a in asked}:
            stats["context_asked"] = True
            return None
        stats["context_asked"] = True
        return self._register(ctx, text, purpose="explore", quadrant=quadrant, terms=[], chakras=[], source=source,
                              reason=f"Known context for {quadrant}: {', '.join(cues)}.", extra={"context": cues})

    # ------------------------------------------------------------------ coverage: every chakra gets a result
    def _coverage_open(self, ctx) -> list[str]:
        """Applicable chakras that no targeted question has checked yet (they would end up 'not assessed')."""
        st = self._st(ctx)
        out = []
        for c, t in st["tracks"].items():
            if t["status"] in DECIDED or t["status"] == "not_applicable" or t.get("coverage_exhausted"):
                continue
            if t["probes"] == 0 and t.get("coverage_asked", 0) < int(self.limits.get("coverage_questions_per_chakra", 2)):
                out.append(c)
        hyp = self._hyp_scores(ctx)
        return sorted(out, key=lambda c: -hyp.get(c, 0))

    def _sweep_targets(self, ctx) -> list[str]:
        """Unchecked chakras first, then open ones that still need a question to be confirmed or ruled out."""
        st = self._st(ctx)
        per = int(self.limits.get("coverage_questions_per_chakra", 2))
        min_rej = int(self.limits.get("min_probes_to_reject", 2))
        out = self._coverage_open(ctx)
        hyp = self._hyp_scores(ctx)
        for c, t in sorted(st["tracks"].items(), key=lambda kv: -hyp.get(kv[0], 0)):
            if c in out or t["status"] not in ACTIVE or t.get("coverage_exhausted"):
                continue
            if t["probes"] < min_rej and t.get("coverage_asked", 0) < per:
                out.append(c)
        return out

    def _settle_open(self, ctx, sid, why):
        """End of the session: every chakra still 'checking' gets a decision from the evidence it has."""
        st = self._st(ctx)
        live = self._live(ctx, sid)
        for c, t in st["tracks"].items():
            if t["status"] in ACTIVE and (t["probes"] >= 1 or is_imbalanced((live.get(c) or {}).get("status"))):
                self._close(ctx, c, live, why)

    def _coverage_question(self, ctx, sid) -> dict | None:
        """A quick check of the next unchecked chakra, in the life area where its indicator is asked naturally."""
        st = self._st(ctx)
        excluded = st["analysis"].get("excluded_quadrants") or {}
        # known context (family conflict, current treatment ...) is explored before any quick check
        for quadrant in self._context_pending(ctx):
            stats = self._qstats(st, quadrant)
            if not stats.get("context_asked"):
                q = self._context_question(ctx, quadrant, self._context_areas(ctx)[quadrant])
                if q:
                    return q
        for term in self._named_pending(ctx):
            quadrant = next((q for q in self._term_quadrants(term) if q in self.quadrants and q not in excluded), None)
            q = self._named_question(ctx, term, quadrant)
            if q:
                q["coverage"] = True
                return q
        q = self._ai_confirm_question(ctx, None)
        if q:
            q["coverage"] = True
            return q
        for c in self._sweep_targets(ctx):
            t = st["tracks"][c]
            purpose = {"suspected": "probe", "emerging": "confirm_new"}.get(t["status"], "screen")
            asked_terms = {normalize_term(x) for x in t["asked_terms"]}
            terms = [x for x in self._fitting_terms(ctx, c, None, purpose) if normalize_term(x) not in asked_terms]
            if not terms:
                t["coverage_exhausted"] = True
                continue
            term = terms[0]
            quadrant = next((q for q in self._term_quadrants(term) if q in self.quadrants and q not in excluded), None)
            if t["status"] == "untested":
                t["status"], t["origin"] = "screening", t["origin"] or "screening"
            t["coverage_asked"] = t.get("coverage_asked", 0) + 1
            text, source = self._write_probe(ctx, term, quadrant, purpose)
            t["asked_terms"].append(term)
            return self._register(ctx, text, purpose=purpose, quadrant=quadrant, terms=[term], chakras=[c],
                                  source=source, reason=f"Quick check of {c} ('{term}') so every area gets a result "
                                                        "before the session ends.", extra={"coverage": True})
        return None

    def start_coverage(self, sid):
        """The therapist accepts the AI's suggestion to quick-check the chakras nobody has asked about yet."""
        ctx = self.svc._ctx(sid)
        st = self._require(ctx)
        if not self._sweep_targets(ctx):
            raise ValueError("Every applicable chakra has already been checked")
        st["sweep"], st["awaiting"], st["complete"] = "therapist", None, False
        ctx.audit("ADAPTIVE_COVERAGE_SWEEP", reason="therapist", chakras=self._coverage_open(ctx))
        self._sync(ctx, sid)
        return self._view(ctx, sid, self._plan(ctx, sid))

    def select_quadrant(self, sid, quadrant, mode="normal"):
        """The therapist chooses the quadrant to explore (or continues the current one in deep mode)."""
        ctx = self.svc._ctx(sid)
        st = self._require(ctx)
        if mode == "coverage":
            return self.start_coverage(sid)
        st["sweep"] = None
        excluded = st["analysis"].get("excluded_quadrants") or {}
        if quadrant not in self.quadrants:
            raise ValueError(f"Unknown assessment quadrant: {quadrant}")
        if quadrant in excluded:
            raise ValueError(f"{quadrant} does not apply to this patient: {excluded[quadrant]}")
        mode = "deep" if mode == "deep" else "normal"
        prev = st.get("current_quadrant")
        st["current_quadrant"], st["quadrant_mode"] = quadrant, mode
        stats = self._qstats(st, quadrant)
        stats["pass_count"] = 0
        stats["visits"] += 1
        if mode == "deep":
            stats["deep_passes"] += 1
        st["awaiting"] = None
        st["complete"] = False
        pending = st["questions"].get(st.get("pending")) if st.get("pending") else None
        if pending and pending.get("quadrant") not in (None, quadrant):
            # the waiting question belongs to the previous quadrant: withdraw it (never answered)
            pending["withdrawn"] = True
            st["pending"] = None
        ctx.audit("ADAPTIVE_QUADRANT_SELECTED", quadrant=quadrant, mode=mode, previous=prev)
        self._sync(ctx, sid)
        return self._view(ctx, sid, self._plan(ctx, sid))

    def quadrant_suggestions(self, ctx, sid) -> list[dict]:
        """All nine quadrants, the most useful to explore next first, with the reasons. Suggestions only."""
        st = self._st(ctx)
        if not st:
            return []
        excluded = st["analysis"].get("excluded_quadrants") or {}
        hyp = self._hyp_scores(ctx)
        tracks = st["tracks"]
        semantic = {}
        try:
            texts = [st["questions"][i].get("answer") or "" for i in st["answered"]]
            issue = " ".join([ctx.patient_state.get("current_issue") or "", *texts[-6:]])
            for r in self.svc.questions.recommend_quadrants(current_issue=issue, baseline=ctx.baseline,
                                                              opening_answers=ctx.patient_state.get("opening_responses", [])) or []:
                semantic[r["quadrant"]] = (float(r.get("relevance_score") or 0), (r.get("reasons") or [None])[0])
        except Exception:  # noqa: BLE001 - suggestions still work from the hypotheses
            semantic = {}
        top_sem = max([v[0] for v in semantic.values()] or [1.0]) or 1.0
        known = self._context_areas(ctx)
        pending_ctx = set(self._context_pending(ctx))
        rows = []
        for q in self.quadrants:
            stats = self._qstats(st, q)
            row = {"quadrant": q, "applicable": q not in excluded, "not_applicable_reason": excluded.get(q),
                   "current": q == st.get("current_quadrant"), "asked": stats["asked"],
                   "indicators_found": list(stats["evidence_terms"]), "score": 0.0, "reasons": [], "checks": []}
            if q in excluded:
                rows.append(row)
                continue
            score = 0.0
            for c, t in tracks.items():
                w = {"emerging": 1.2, "suspected": max(0.3, hyp.get(c, 0.3)), "untested": 0.1, "screening": 0.1}.get(t["status"])
                if not w:
                    continue
                terms = self._fitting_terms(ctx, c, q, "probe" if t["status"] == "suspected" else "confirm_new")
                if t["status"] == "suspected":
                    # only the indicators the form actually pointed at count for a suspected chakra
                    lead = {normalize_term(x) for x in t["probe_terms"]}
                    terms = [x for x in terms if normalize_term(x) in lead]
                if not terms:
                    continue
                score += w * (0.7 + 0.1 * min(3, len(terms)))
                if t["status"] in ("emerging", "suspected"):
                    row["checks"].append({"chakra": c, "terms": terms[:3], "status": t["status"]})
            sem, why = semantic.get(q, (0.0, None))
            score += 1.5 * (sem / top_sem)
            if q in pending_ctx:
                score += 1.2                                    # known context not explored yet
            if self._named_pending(ctx, q):
                score += 0.6 * min(2, len(self._named_pending(ctx, q)))
                row["reasons"].insert(0, "known from the form / answers: " + ", ".join(known.get(q) or []))
            if why:
                row["reasons"].append(why)
            for chk in row["checks"][:2]:
                row["reasons"].append(f"can check {chk['chakra']} ({', '.join(chk['terms'][:2])})")
            score -= 0.18 * stats["asked"]
            if stats["asked"] and not stats["evidence_terms"]:
                score -= 0.3                                    # explored and nothing came up
            row["score"] = round(score, 3)
            rows.append(row)
        rows.sort(key=lambda r: (not r["applicable"], -r["score"]))
        rank = 0
        for r in rows:
            if r["applicable"] and not r["current"] and r["score"] > 0 and rank < 3:
                rank += 1                                       # the AI suggests its top three only
                r["suggested_rank"] = rank
            else:
                r["suggested_rank"] = None
        return rows

    def _guidance(self, ctx, sid, quadrants) -> dict | None:
        st = self._st(ctx)
        aw = st.get("awaiting") or {}
        if aw.get("kind") == "choose_quadrant":
            top = [r["quadrant"] for r in quadrants if r.get("suggested_rank")][:3]
            return {"kind": "choose_quadrant", "suggested": top, "unchecked_chakras": self._coverage_open(ctx),
                    "message": ("Choose the area to explore next. Based on the form and the answers so far I suggest: "
                                + ", ".join(top) + ".") if top else "Choose the area to explore next."}
        if aw.get("kind") != "quadrant_decision":
            return None
        cq = aw.get("quadrant")
        stats = self._qstats(st, cq)
        found = stats["evidence_terms"]
        nxt = next((r for r in quadrants if r.get("suggested_rank")), None)
        # known context (family conflict, current treatment ...) not explored yet comes first
        pending_ctx = self._context_pending(ctx, exclude=cq)
        ctx_row = next((r for r in quadrants if r["quadrant"] in pending_ctx and r.get("applicable")), None)
        if ctx_row:
            nxt = ctx_row
        open_chakras = [t["chakra"] for t in st["tracks"].values() if t["status"] in ACTIVE]
        can_continue = bool(self._question_in_quadrant_preview(ctx, cq))
        uncovered = self._coverage_open(ctx)
        if not open_chakras and all(t["status"] != "untested" for t in st["tracks"].values()):
            rec = "end"
            msg = "Everything has now been checked. I suggest ending the session to see the result."
        elif not found:
            rec = "move" if nxt else "end"
            msg = (f"No indicators came up in {cq} after {stats['asked']} question(s). "
                   + (f"I suggest moving to {nxt['quadrant']} ({'; '.join(nxt['reasons'][:2]) or 'not explored yet'})"
                      if nxt else "There is no better area left")
                   + ", or end the session if you have enough.")
        elif can_continue and aw.get("reason") == "pass_complete" and stats["deep_passes"] < 1:
            rec = "continue"
            msg = (f"{cq} brought up: {', '.join(found)}. I suggest a deep dive here to understand these better"
                   + (f", or move to {nxt['quadrant']}" if nxt else "") + ".")
        else:
            rec = "move" if nxt else "end"
            msg = (f"{cq} brought up: {', '.join(found)}. This area is well covered; "
                   + (f"I suggest moving to {nxt['quadrant']}." if nxt else "I suggest ending the session."))
        if uncovered and rec != "continue" and (rec == "end" or not open_chakras):
            # the AI never suggests ending while a chakra has had no question at all; once the suspected
            # areas are settled, a short quick-check round is faster than exploring another area
            rec = "screen"
            msg = ((msg + " ") if found or not nxt else "") + (
                f"{len(uncovered)} part{'' if len(uncovered) == 1 else 's'} of the assessment {'has' if len(uncovered) == 1 else 'have'} "
                "not been checked yet. I suggest a quick check (1-2 questions each) so everything gets a result "
                "instead of 'not assessed'"
                + (f"; you can also move to {nxt['quadrant']}." if nxt else "."))
        named_left = self._named_pending(ctx)
        if not ctx_row and named_left and rec in ("end", "screen"):
            nq = next((r for r in quadrants if r.get("applicable") and named_left[0] and r["quadrant"] in self._term_quadrants(named_left[0])), None)
            if nq:
                rec, nxt = "move", nq
                msg = ((f"{cq} brought up: {', '.join(found)}. " if found else "")
                       + f"Before ending: the form names {', '.join(named_left[:3])}, not asked yet. "
                       f"I suggest moving to {nq['quadrant']}.")
        if ctx_row and rec in ("end", "screen"):
            # quick checks are not an assessment of what the form already tells us
            cues = self._context_areas(ctx).get(ctx_row["quadrant"]) or []
            rec = "move"
            msg = ((f"{cq} brought up: {', '.join(found)}. " if found else "")
                   + f"Before a quick check or ending: the form and the answers mention {', '.join(cues)}, and "
                   f"{ctx_row['quadrant']} has not been explored enough yet. I suggest moving to {ctx_row['quadrant']}.")
        return {"kind": "quadrant_decision", "quadrant": cq, "asked": stats["asked"], "indicators_found": found,
                "context_pending": pending_ctx, "unchecked_chakras": uncovered, "recommendation": rec, "next_quadrant": nxt["quadrant"] if nxt else None,
                "can_continue": can_continue, "open_chakras": open_chakras, "message": msg}

    def _question_in_quadrant_preview(self, ctx, quadrant) -> bool:
        st = self._st(ctx)
        for c, t in st["tracks"].items():
            if t["status"] in ("emerging", "suspected", "untested", "screening") and \
                    self._fitting_terms(ctx, c, quadrant, "probe" if t["status"] == "suspected" else "confirm_new"):
                return True
        try:
            return bool(self.svc.questions.next_questions(quadrant, self._qstats(st, quadrant)["explored_kb"], 1)["questions"])
        except Exception:  # noqa: BLE001
            return False

    def _finish(self, ctx, why):
        st = self._st(ctx)
        st["complete"], st["complete_reason"] = True, why
        ctx.audit("ADAPTIVE_ASSESSMENT_COMPLETE", reason=why)
        return None

    def _reason(self, t, term, purpose) -> str:
        c = t["chakra"]
        if purpose == "confirm_new":
            return f"{c} came up in the patient's answers; checking '{term}' to confirm or rule it out."
        if purpose == "screen":
            return f"Quick check of {c} ('{term}') so no area is left unassessed."
        why = next((r for r in t["reasons"] if term in r), (t["reasons"] or ["suspected from the form"])[0])
        return f"{c} is suspected ({why}); checking '{term}'."

    # ------------------------------------------------------------------ question registry
    _MENTION_LEAD = re.compile(r"^\s*(?:you(?:'ve| have)? (?:mentioned|said|told me|shared|noted|described)|"
                               r"earlier you (?:mentioned|said)|as you (?:mentioned|said))\b[^?]*?[.!:;]\s+(?=[A-Z])", re.I)

    @classmethod
    def _plain_question(cls, text: str) -> str:
        """Drop a 'You mentioned "..."' lead: the question stands on its own."""
        t = " ".join((text or "").split())
        rest = cls._MENTION_LEAD.sub("", t, count=1)
        return rest if rest != t and len(rest.split()) >= 4 and rest.endswith("?") else t

    def _register(self, ctx, text, *, purpose, quadrant, terms, chakras, source="template", reason=None, qid=None,
                  extra=None) -> dict:
        st = self._st(ctx)
        text = self._plain_question(text)
        n = len(st["order"]) + 1
        qid = qid or "AQ-" + hashlib.sha256(f"{n}|{purpose}|{quadrant}|{text}".encode()).hexdigest()[:14]
        q = {"id": qid, "text": text, "purpose": purpose, "purpose_label": PURPOSE_LABELS.get(purpose, purpose),
             "quadrant": quadrant, "target_terms": list(terms), "target_chakras": list(chakras), "source": source,
             "reason": reason, "index": n, "answered": False, **(extra or {})}
        st["questions"][qid] = q
        st["order"].append(qid)
        st["pending"] = qid
        ps = ctx.patient_state
        ps.setdefault("question_text_by_id", {})[qid] = text
        if not qid.startswith("CL-"):
            ps.setdefault("question_mode_by_id", {})[qid] = "adaptive"
        if terms:
            ps.setdefault("question_targets_by_id", {})[qid] = list(terms)
        if quadrant:
            self.svc._q_state(ctx, quadrant)
            st["quadrant_counts"][quadrant] = st["quadrant_counts"].get(quadrant, 0) + 1
        ctx.audit("ADAPTIVE_QUESTION", question_id=qid, purpose=purpose, quadrant=quadrant, terms=terms,
                  chakras=chakras, source=source)
        return q

    # ------------------------------------------------------------------ opening
    def _opening(self, ctx) -> str:
        p = ctx.patient_state["_profile_cache"][1] if ctx.patient_state.get("_profile_cache") else self._profile(ctx)
        st = self._st(ctx)
        llm_q = st.get("llm_opening")
        if not llm_q and self.llm and self.llm.available():
            try:
                from app.llm.adaptive_prompts import WrittenQuestion, build_opening_messages
                out = self.llm.complete(build_opening_messages(p.llm_view()), WrittenQuestion,
                                        timeout=settings.adaptive_llm_question_timeout_seconds, temperature=0.4)
                llm_q = out.question_text if out.status == "OK" else None
            except Exception:  # noqa: BLE001
                llm_q = None
        topics = self._concern_topics(p, n=6)
        names_concern = (not topics) or any(re.search(r"\b" + re.escape(t.split()[0][:6]), llm_q or "", re.I) for t in topics)
        if llm_q and self._valid_open(llm_q) and self._grounded_open(llm_q, p) and names_concern \
                and self._respects_facts(ctx, llm_q):
            st["opening_source"] = "llm"
            return " ".join(llm_q.split())
        st["opening_source"] = "template"
        return self._opening_template(p, ctx.baseline or {})

    def _facts(self, ctx) -> dict:
        p = ctx.patient_state["_profile_cache"][1] if ctx.patient_state.get("_profile_cache") else self._profile(ctx)
        facts = {"age": p.age, "gender": p.gender, "occupation": p.occupation, "marital_status": p.marital_status}
        if (p.marital_status or "").strip().lower() == "widowed":
            facts["spouse"] = "has died (the patient is widowed)"
        return {k: v for k, v in facts.items() if v}

    _ALIVE_SPOUSE = re.compile(r"\b(?:husband|wife|spouse|partner)'?s? (?:presence|behaviou?r|reaction)|"
                               r"\b(?:with|to|from) (?:him|her) (?:now|today|every day|daily)\b|"
                               r"\binteractions? with (?:him|her|your (?:husband|wife|spouse))\b|"
                               r"\byour (?:husband|wife|spouse) (?:is|does|says|treats)\b", re.I)

    def _respects_facts(self, ctx, q: str) -> bool:
        p = ctx.patient_state["_profile_cache"][1] if ctx.patient_state.get("_profile_cache") else self._profile(ctx)
        if (p.marital_status or "").strip().lower() == "widowed" and self._ALIVE_SPOUSE.search(q or ""):
            return False
        return True

    @staticmethod
    def _valid_open(q: str) -> bool:
        q = " ".join((q or "").split())
        words = len(q.split())
        return 6 <= words <= 45 and q.endswith("?") and q.count("?") == 1 and not _CHAKRA_WORDS.search(q) \
            and not re.match(r"^\s*why\b", q, re.I)

    @staticmethod
    def _grounded_open(q: str, p) -> bool:
        """The model must not invent facts: no time phrase or number the form / baseline does not contain."""
        form = " ".join(str(x) for x in [*p.concerns, p.additional_info, p.therapist_context, p.sleep, p.occupation,
                                          p.marital_status, *(p.baseline or {}).values()] if x).lower()
        for m in re.finditer(r"\b(\d+|last (?:year|month|week)|years? ago|months? ago|weeks? ago|yesterday|recently lost)\b", q.lower()):
            if m.group(1) not in form:
                return False
        return True

    def _concern_topics(self, p, n=2) -> list[str]:
        """Two short topics for the opening question: the form's concern chips, else the KB keywords named in
        the free-text concern. Never the patient's whole paragraph."""
        chips = [c.strip().lower() for c in (p.concern_options or []) if c and len(c.split()) <= 4
                 and not re.search(r"&|\bmanagement\b|\bother\b", c, re.I)]
        ac = getattr(self.svc, "answer_context", None)
        # the patient's own concern first; the therapist's note only adds topics the patient did not name
        patient_text = p.concern_text or ""
        text = " ".join(x for x in [patient_text, p.therapist_context or ""] if x)
        labels = {t.lower() for t in ((self.ai_cfg.get("diagnosis_labels_never_in_questions") or {}).get("terms") or [])}
        found = []
        if ac is not None and text:
            for hit in ac.expected_indicators(text):
                if hit.get("domain") not in ("symptom", "emotion", "behaviour"):
                    continue
                term = re.sub(r"\s*/.*$", "", hit["term"]).strip().lower()      # the KB keyword, e.g. "anger"
                # where the PATIENT first names it (their words), else where the note does
                own = ac.earliest_mention(hit["term"], patient_text)
                note = ac.earliest_mention(hit["term"], text)
                pos, matched = (own or note or (len(text), hit.get("matched") or term))
                matched = (matched or "").strip().lower()
                word = (matched or term.split(",")[0]).strip() if "," in term else term
                # a diagnosis-sounding KB label ("anorexia" for "skip meals") is never a topic unless the
                # patient wrote that word; a bare body part ("hands") is not a topic; "Anxiety 2/10" in a
                # note is a rating, not a concern
                if term in labels and not re.search(r"\b" + re.escape(term) + r"\b", patient_text, re.I):
                    continue
                if normalize_term(hit["term"]) in _BODY_PART_TERMS:
                    continue
                if re.search(r"\b" + re.escape(matched or term) + r"\W{0,3}\d+\s*/\s*10", text, re.I):
                    continue
                if word and len(word.split()) <= 3 and word not in [w for _, _, _, w in found]:
                    found.append((0 if own else 1, pos, len(word), word))
        found.sort()                                                       # in the order the patient wrote them
        out, seen_pos = [], set()
        for rank, pos, _, word in found:
            if (rank, pos) in seen_pos:
                continue                                 # "tired" names Fatigue and Chronic Fatigue: one topic
            seen_pos.add((rank, pos))
            out.append(word)
        # the patient's own words first; the form's concern labels only when the text names nothing
        return (out or chips)[:n]

    def _opening_template(self, p, baseline) -> str:
        caregiver = p.form_for == "care" or (p.age is not None and p.age < 13)
        who = "your child" if caregiver and (p.age or 99) < 18 else ("they" if caregiver else "you")
        topics = self._concern_topics(p)
        joined = " and ".join(topics)
        if caregiver:
            if topics:
                return (f"How {'have' if len(topics) > 1 else 'has'} {joined} been showing up in {who} recently, "
                        "and when do you notice it the most?")
            return f"What changes have you noticed in {who} recently that made you look for support?"
        if topics:
            verb = "have" if len(topics) > 1 else "has"
            hard = ("what has been weighing on you the most" if (baseline.get("stress") or 0) >= 7
                    else "what has felt hardest for you")
            return f"How {verb} {joined} been affecting your days lately, and {hard}?"
        if p.sleep and re.search(r"insomnia|irregular|oversleep", p.sleep, re.I):
            said = ("trouble sleeping" if re.search(r"insomnia", p.sleep, re.I) else
                    "sleeping more than usual" if re.search(r"oversleep", p.sleep, re.I) else "irregular sleep")
            return f"How has the {said} been affecting your days lately, and what has been on your mind?"
        if (p.marital_status or "").strip().lower() == "widowed":
            return ("Thank you for coming in. Could you tell me how things have been for you lately, and what has felt "
                    "hardest in your day-to-day life?")
        if (baseline.get("stress") or 0) >= 7:
            return "What has been weighing on you the most recently, and how is it affecting your days?"
        return "What brings you here today, and what has been troubling you the most lately?"

    # ------------------------------------------------------------------ clarification
    def _clarification(self, ctx, sid) -> dict | None:
        clar = getattr(self.svc, "clarification", None)
        if clar is None:
            return None
        try:
            q = clar.next_question(ctx, None, chakra_scores=self._hyp_scores(ctx), inflow=True,
                                   max_attempts=int(self.limits.get("clarification_attempts", 2)))
        except Exception:  # noqa: BLE001
            log.exception("clarification lookup failed")
            return None
        if q.get("status") != "QUESTION":
            return None
        st = self._st(ctx)
        qid = q["question_id"]
        if qid in st["questions"]:
            st["pending"] = qid
            return st["questions"][qid]
        cands = []
        pattern = next((i["pattern"] for i in clar.pending(ctx) if i["key"] == q.get("key")), None)
        if pattern:
            cands = list(pattern.get("candidate_chakras") or [])
        terms = q.get("terms") or []
        reason = (f"'{', '.join(terms)}' can point to {' or '.join(cands)}; the patient's answer decides which."
                  if cands else f"'{', '.join(terms)}' needs clarification.")
        st["questions"].pop(qid, None)
        return self._register(ctx, q["question"], purpose="clarify", quadrant=None, terms=[], chakras=cands,
                              source=q.get("source", "kb"), reason=reason, qid=qid,
                              extra={"clarification_key": q.get("key"), "clarify_terms": terms})

    # ------------------------------------------------------------------ term + quadrant choice
    def _known_terms(self, ctx) -> set[str]:
        """Terms already settled: evidenced (except PROVISIONAL, which still needs a confirming
        question) or already asked."""
        st = self._st(ctx)
        known = {normalize_term(e.indicator_term) for e in ctx.evidence
                 if e.indicator_term and not e.superseded and e.status != EvidenceStatus.PROVISIONAL}
        for q in st["questions"].values():
            known |= {normalize_term(t) for t in q.get("target_terms") or []}
        return known

    def _pick_term(self, ctx, chakra, purpose) -> str | None:
        st = self._st(ctx)
        t = st["tracks"][chakra]
        excluded = set(st["analysis"].get("excluded_indicators") or [])
        known = self._known_terms(ctx)
        pool = list(dict.fromkeys([*t["probe_terms"], *self.banks.get(chakra, [])]))
        if purpose != "probe":
            pool = list(dict.fromkeys([*self.banks.get(chakra, []), *t["probe_terms"]]))
        options = []
        for i, term in enumerate(pool):
            kb = self.analyzer.kb_term(term)
            if not kb or normalize_term(kb) in known or normalize_term(kb) in excluded:
                continue
            assoc = self.analyzer.assoc(kb)
            if chakra not in assoc:
                continue
            if normalize_term(kb) not in self.terms and self.analyzer.domain(kb) == "symptom":
                continue                                      # no natural wording for this body term
            ambiguous = len(assoc) > 1
            # probing a suspicion: the form-derived indicators first (they are why it is suspected).
            # confirming / screening: an unambiguous indicator first, so a Yes points to one chakra.
            key = (0, i) if purpose == "probe" else (int(ambiguous), -assoc[chakra], i)
            options.append((key, kb))
        if not options:
            return None
        options.sort(key=lambda x: x[0])
        return options[0][1]

    def _pick_quadrant(self, ctx, term) -> str | None:
        st = self._st(ctx)
        excluded = set((st["analysis"].get("excluded_quadrants") or {}).keys())
        entry = self.terms.get(normalize_term(term)) or {}
        dom = self.analyzer.domain(term) or "emotion"
        prefs = [q for q in [*(entry.get("quadrants") or []), *((self.cfg.get("domain_quadrants") or {}).get(dom) or [])]
                 if q in self.quadrants and q not in excluded]
        prefs = list(dict.fromkeys(prefs)) or [q for q in self.quadrants if q not in excluded]
        cap = int(self.limits.get("max_questions_per_quadrant", 4))
        counts = st["quadrant_counts"]
        under = [q for q in prefs if counts.get(q, 0) < cap]
        if under:
            return under[0]
        return min(prefs, key=lambda q: (counts.get(q, 0), prefs.index(q)))

    # ------------------------------------------------------------------ question wording
    def _ask_phrase(self, term) -> str:
        entry = self.terms.get(normalize_term(term))
        if entry and entry.get("ask"):
            return entry["ask"]
        dom = self.analyzer.domain(term)
        first = re.split(r"\s*/\s*", term)[0].lower()
        return f"do you often feel {first}" if dom == "emotion" else f"do you notice {first} in yourself"

    def _write_probe(self, ctx, term, quadrant, purpose) -> tuple[str, str]:
        profile = ctx.patient_state["_profile_cache"][1] if ctx.patient_state.get("_profile_cache") else self._profile(ctx)
        lead = (self.cfg.get("quadrant_leads") or {}).get(quadrant, "")
        ask = self._ask_phrase(term)
        template = f"{lead} {ask}?".strip()
        template = template[0].upper() + template[1:]
        template = adapt_question(template, profile, quadrant) if settings.adapt_questions_to_patient else template
        asked = [q["text"] for q in self._st(ctx)["questions"].values()]
        llm = self.llm
        if llm and llm.available():
            try:
                from app.llm.adaptive_prompts import WrittenQuestion, build_probe_messages
                dialogue = []
                st = self._st(ctx)
                for qid in st["answered"][-3:]:
                    q = st["questions"].get(qid) or {}
                    dialogue.append({"q": q.get("text"), "a": (q.get("answer") or "")[:240]})
                context = {"keyword": re.split(r"\s*/\s*", term)[0].lower(), "keyword_phrase": ask,
                           "area": quadrant, "area_lead": lead,
                           "patient": {"age": profile.age, "life_stage": profile.stage_label,
                                       "occupation": profile.occupation, "form_filled_by_caregiver": profile.form_for == "care"},
                           "recent_dialogue": dialogue, "already_asked": asked[-8:]}
                out = llm.complete(build_probe_messages(context), WrittenQuestion,
                                   timeout=settings.adaptive_llm_question_timeout_seconds)
                text = " ".join((out.question_text or "").split()) if out.status == "OK" else ""
                if text and self._valid_probe(text, term, ask, asked) and self._respects_facts(ctx, text):
                    return (adapt_question(text, profile, quadrant) if settings.adapt_questions_to_patient else text), "llm"
            except Exception as exc:  # noqa: BLE001 - template is always available
                log.info("probe wording fell back to template: %s", type(exc).__name__)
        return template, "template"

    def _names_target(self, question: str, term: str, ask: str) -> bool:
        ac = getattr(self.svc, "answer_context", None)
        if ac is not None and any(normalize_term(n["term"]) == normalize_term(term) for n in ac.expected_indicators(question)):
            return True
        q = question.lower()
        key_words = [w for w in re.findall(r"[a-z]+", ask.lower()) if len(w) >= 5 and w not in
                     {"often", "about", "things", "people", "yourself", "other", "others", "around", "would", "could",
                      "having", "there", "their", "notice", "really", "easily", "lately"}]
        hits = sum(1 for w in key_words if w[:5] in q)
        return hits >= max(1, min(2, len(key_words)))

    def _valid_probe(self, text, term, ask, asked) -> bool:
        words = len(text.split())
        if not (6 <= words <= 40) or not text.endswith("?") or text.count("?") != 1:
            return False
        if _CHAKRA_WORDS.search(text) or re.match(r"^\s*why\b", text, re.I):
            return False
        if not self._names_target(text, term, ask):
            return False
        n = _norm_q(text)
        for a in asked:
            an = _norm_q(a)
            if n == an:
                return False
            sa, sb = set(n.split()), set(an.split())
            if sa and sb and len(sa & sb) / len(sa | sb) > 0.8:
                return False
        return True

    # ------------------------------------------------------------------ 3. answer
    def answer(self, sid, question_id, text, *, request_id=None):
        ctx = self.svc._ctx(sid)
        st = self._require(ctx)
        q = st["questions"].get(question_id)
        if q is None:
            raise ValueError("Unknown adaptive question id")
        if q["answered"]:
            return {"status": "ALREADY_ANSWERED", "question": q, **self._view(ctx, sid, self._plan(ctx, sid))}
        text = (text or "").strip()
        if not text:
            raise ValueError("Patient response text is required")
        if q["purpose"] == "intensity":
            return self._answer_intensity(sid, ctx, st, q, text)
        before = {e.evidence_id for e in ctx.evidence}
        verdict = self._judge(ctx, q, text)
        ctx.patient_state["_answer_verdict"] = verdict
        try:
            result = self.svc.process_response(sid, text, question_id, q["quadrant"], request_id=request_id)
        finally:
            ctx.patient_state.pop("_answer_verdict", None)
        if verdict:
            q["verdict"] = verdict
        if result.get("status") == "SAFETY_ESCALATION":
            # the answer is recorded; the question must not come back greyed-out after the safety review
            q["answered"], q["answer"], q["safety_escalation"] = True, text[:2000], True
            q["response_id"] = result.get("response_id")
            st["answered"].append(question_id)
            if st.get("pending") == question_id:
                st["pending"] = None
            self._bump_stats(st, q, [])
            return {"status": "SAFETY_ESCALATION", "analysis": result, "question": q, "board": self.board(ctx, sid),
                    "safety": result.get("safety")}
        q["answered"], q["answer"] = True, text[:2000]
        q["response_id"] = result.get("response_id")
        st["answered"].append(question_id)
        if st.get("pending") == question_id:
            st["pending"] = None
        if q["purpose"] == "opening":
            ctx.patient_state["opening_response"] = text
            ctx.patient_state.setdefault("opening_responses", []).append(text)
        new_ev = [e for e in ctx.evidence if e.evidence_id not in before and not e.twin_of]
        if q["purpose"] == "ai_confirm":
            self._record_ai_confirmation(ctx, st, q, text, verdict)
        outcome = self._account(ctx, q, new_ev, result, text)
        q["outcome"] = outcome
        self._bump_stats(st, q, new_ev)
        changes = self._sync(ctx, sid)
        # a loose (PROVISIONAL) signal is confirmed by a targeted question first; asking its strength
        # before that would be premature, so only settled findings get an intensity question here
        prov = {e.evidence_id for e in ctx.evidence if e.status == EvidenceStatus.PROVISIONAL}
        result["intensity_follow_ups"] = [
            f for f in (result.get("intensity_follow_ups") or [])
            if not set(f.get("evidence_ids") or [f.get("evidence_id")]) <= prov]
        follow = [*(result.get("intensity_follow_ups") or [])]
        view = self._view(ctx, sid, None if follow else self._plan(ctx, sid))
        view.update({"answer_status": "RECORDED", "analysis": result, "answered_question": q, "outcome": outcome,
                     "changes": changes, "needs_follow_ups": bool(follow)})
        if follow:
            # intensity / contradiction details first; the client then calls next()
            view["status"] = "FOLLOW_UPS"
        return view

    def _record_ai_confirmation(self, ctx, st, q, text, verdict):
        """A Yes / No to an AI follow-up question is kept for the AI reasoning lane (a Yes counts as one
        sign of that chakra at the final reasoning pass). It is not KB evidence and never enters the score."""
        ac = getattr(self.svc, "answer_context", None)
        v = (verdict or {}).get("verdict")
        if v not in ("yes", "no") and ac is not None:
            form = ac.answer_form(text)
            form = form if form in ("yes", "no") else ac.leading_form(text)
            v = form if form in ("yes", "no") else "unclear"
        v = v or "unclear"
        q["ai_verdict"] = v
        chakra = (q.get("target_chakras") or [None])[0]
        st.setdefault("ai_confirmations", []).append({
            "chakra": chakra, "sign": q.get("ai_sign"), "verdict": v, "answer": text[:300],
            "quadrant": q.get("quadrant"), "question": q["text"], "question_id": q["id"]})
        t = st["tracks"].get(chakra) if chakra else None
        if t is not None:
            t.setdefault("ai_answers", []).append({"sign": q.get("ai_sign"), "verdict": v})
        ctx.audit("AI_FOLLOW_UP_ANSWERED", chakra=chakra, sign=q.get("ai_sign"), verdict=v)

    def _bump_stats(self, st, q, new_ev):
        if q.get("purpose") in ("clarify", "opening") or not q.get("quadrant"):
            return
        stats = self._qstats(st, q["quadrant"])
        stats["asked"] += 1
        stats["pass_count"] += 1
        for e in new_ev:
            if self._positive(e) and e.indicator_term and e.indicator_term not in stats["evidence_terms"]:
                stats["evidence_terms"].append(e.indicator_term)

    def _judge(self, ctx, q, text) -> dict | None:
        """What a longer reply MEANS for the question's keyword: yes / no / unclear.
        Bare yes/no needs no judge. Order: leading yes/no -> local model -> opposite-word lexicon."""
        targets = q.get("target_terms") or []
        ai_sign = q.get("ai_sign") if q.get("purpose") == "ai_confirm" else None
        ac = getattr(self.svc, "answer_context", None)
        if (not targets and not ai_sign) or ac is None or ac.is_bare_yes_no(text):
            return None
        lead = ac.leading_form(text)
        if lead == "no":
            return {"verdict": "no", "source": "leading_word"}
        term = targets[0] if targets else ai_sign
        low = " " + " ".join(text.lower().replace("’", "'").split()) + " "
        strong_yes = bool(re.match(r"^\W*(yes|yeah|yep|definitely|absolutely|of course|very much|true)\b", low.strip()))
        opp_hit = self._opposite_hit(ac, term, low) if targets else None
        if opp_hit and not strong_yes:
            # "Sometimes I stay up late gaming, but I generally sleep well" -> NOT insomnia
            return {"verdict": "no", "source": "opposite_words", "reason": f"patient said '{opp_hit}'"}
        if opp_hit:
            # "Yes, but mostly I sleep well": contradictory -> nothing recorded for the keyword
            return {"verdict": "mixed", "source": "opposite_words", "reason": f"yes, but also '{opp_hit}'"}
        if lead == "yes" and strong_yes:
            return {"verdict": "yes", "source": "leading_word"}
        llm = self.llm
        if llm and llm.available():
            try:
                from app.llm.adaptive_prompts import AnswerJudgement, build_judge_messages
                keyword = (self._ask_phrase(term).replace("do you ", "").replace("have you ", "")).strip() if targets else ai_sign
                out = llm.complete(build_judge_messages(q["text"], keyword, text), AnswerJudgement,
                                   timeout=settings.adaptive_llm_question_timeout_seconds, temperature=0.0)
                if out.verdict in ("yes", "no"):
                    return {"verdict": out.verdict, "source": "llm", "reason": out.reason}
            except Exception:  # noqa: BLE001
                pass
        if lead == "yes":
            return {"verdict": "yes", "source": "leading_word"}
        return None

    _CONTRAST = re.compile(r"\b(but|although|though|however|generally|usually|mostly|otherwise|overall)\b")

    def _opposite_hit(self, ac, term, low) -> str | None:
        """A healthy-opposite phrase for the keyword in the reply ('sleep well' for insomnia). It counts
        when the keyword itself is not named, or when it comes after a contrast ('... but I generally
        sleep well')."""
        opp = self.opposites.get(normalize_term(term)) or []
        named = any(normalize_term(n["term"]) == normalize_term(term) for n in ac.expected_indicators(low))
        for o in opp:
            # "fall asleep fairly easily" still matches "fall asleep easily" (up to two words in between)
            m = re.search(r"\b" + r"\W+(?:\w+\W+){0,2}?".join(re.escape(w) for w in o.lower().split()), low)
            if not m:
                continue
            before = low[max(0, m.start() - 60):m.start()]
            if re.search(r"\b(not|never|n't|hardly|rarely|can't|cannot)\W+(\w+\W+){0,2}$", before):
                continue                                # "I don't sleep well" is not the opposite
            if not named or self._CONTRAST.search(before):
                return o
        return None

    def edit(self, sid, question_id, text):
        """The therapist corrects a recorded answer. Evidence from the old answer is superseded (kept
        for audit, never scored) and the new text goes through the full pipeline again."""
        ctx = self.svc._ctx(sid)
        st = self._st(ctx)
        text = (text or "").strip()
        if not text:
            raise ValueError("Patient response text is required")
        if ctx.patient_state.get("final_chakra_evaluated"):
            raise ValueError("The assessment has ended; answers can no longer be edited")
        old_ids = [r.response_id for r in ctx.responses if r.question_id == question_id]
        if not old_ids:
            raise ValueError("No recorded answer for this question")
        superseded = []
        for e in ctx.evidence:
            if e.response_id in old_ids and not e.superseded:
                e.superseded, e.superseded_by = True, "edited_answer"
                superseded.append(e.evidence_id)
        ctx.patient_state.setdefault("edited_responses", []).extend(old_ids)
        ctx.audit("ANSWER_EDITED", question_id=question_id, superseded=superseded)
        q = (st or {}).get("questions", {}).get(question_id) if st else None
        quadrant = q["quadrant"] if q else next((r.quadrant for r in ctx.responses if r.question_id == question_id), None)
        before = {e.evidence_id for e in ctx.evidence}
        verdict = self._judge(ctx, q, text) if q else None
        ctx.patient_state["_answer_verdict"] = verdict
        if q is not None:
            q["verdict"] = verdict
        try:
            # the edited answer must not count as another question of the quadrant pass
            mode = ctx.patient_state.setdefault("question_mode_by_id", {})
            prev_mode = mode.get(question_id)
            if prev_mode in (None, "normal"):
                mode[question_id] = "therapist"
            result = self.svc.process_response(sid, text, question_id, quadrant)
            if prev_mode is None:
                mode.pop(question_id, None)
            elif prev_mode != mode.get(question_id):
                mode[question_id] = prev_mode
        finally:
            ctx.patient_state.pop("_answer_verdict", None)
        new_ev = [e for e in ctx.evidence if e.evidence_id not in before and not e.twin_of]
        out = {"status": "EDITED", "analysis": result, "superseded_evidence_ids": superseded}
        if q is not None:
            q["answer"], q["edited"] = text[:2000], True
            q["response_id"] = result.get("response_id")
            if q["purpose"] == "opening":
                ctx.patient_state["opening_responses"] = [text]
                ctx.patient_state["opening_response"] = text
            if q["purpose"] == "ai_confirm":
                st["ai_confirmations"] = [c for c in st.get("ai_confirmations") or [] if c.get("question_id") != question_id]
                self._record_ai_confirmation(ctx, st, q, text, verdict)
            q["outcome"] = self._account(ctx, q, new_ev, result, text)
            out["denied_terms"] = list(q.get("target_terms") or []) if q.get("denied") else []
            out["recorded_terms"] = [e.indicator_term for e in new_ev if self._positive(e) and e.indicator_term]
            if q.get("quadrant"):
                stats = self._qstats(st, q["quadrant"])
                for e in new_ev:
                    if self._positive(e) and e.indicator_term and e.indicator_term not in stats["evidence_terms"]:
                        stats["evidence_terms"].append(e.indicator_term)
            out["changes"] = self._sync(ctx, sid)
            out.update({k: v for k, v in self._view(ctx, sid, self._plan(ctx, sid)).items() if k not in ("status",)})
            out["next_status"] = self._view(ctx, sid, self._plan(ctx, sid))["status"]
        return out

    def skip(self, sid, question_id, reason=None):
        """The therapist skips the waiting question (patient declined / not relevant)."""
        ctx = self.svc._ctx(sid)
        st = self._require(ctx)
        q = st["questions"].get(question_id)
        if q is None or q["answered"]:
            raise ValueError("No waiting question with this id")
        q["answered"], q["skipped"], q["answer"] = True, True, None
        st["answered"].append(question_id)
        st["pending"] = None
        self._bump_stats(st, q, [])
        self._recount(ctx)
        if q["purpose"] == "clarify" and q.get("clarification_key"):
            try:
                self.svc.clarification.choose(self.svc, ctx, sid, q["clarification_key"], None,
                                              reason or "Skipped by the therapist")
            except ValueError:
                pass
        ctx.audit("ADAPTIVE_QUESTION_SKIPPED", question_id=question_id, reason=reason)
        self._sync(ctx, sid)
        return self._view(ctx, sid, self._plan(ctx, sid))

    def _ev_chakras(self, ev) -> set[str]:
        if ev.selected_chakra:
            return {ev.selected_chakra}
        return {r.chakra for r in self.indicators.get_by_id(ev.canonical_indicator_id) if r.chakra in self.kb.chakra_names}

    @staticmethod
    def _positive(ev) -> bool:
        return not (ev.status in (EvidenceStatus.NEGATIVE, EvidenceStatus.HISTORICAL) or ev.polarity == "negative"
                    or ev.currentness == "historical")

    def _account(self, ctx, q, new_ev, result, text) -> dict:
        """Remember what the answer produced; support per chakra is recounted from the CURRENT evidence
        every time (a clarification can move a 'Yes' from one chakra to another)."""
        targets = {normalize_term(t) for t in q.get("target_terms") or []}
        ac = getattr(self.svc, "answer_context", None)
        form = ac.answer_form(text) if ac else "other"
        if form == "other" and ac is not None and targets:
            form = ac.leading_form(text)
            v = (q.get("verdict") or {}).get("verdict")
            if v in ("yes", "no"):
                form = v                         # the semantic verdict wins over the reply's first word
            elif v == "mixed":
                form = "other"
        ids = [e.evidence_id for e in new_ev]
        for u in result.get("updated_evidence") or []:          # repeat mention of an earlier finding
            if u.get("evidence_id") and normalize_term(u.get("indicator_term")) in targets and u.get("polarity") != "negative":
                ids.append(u["evidence_id"])
        q["evidence_ids"] = list(dict.fromkeys(ids))
        q["form"] = form
        q["denied"] = form == "no" or any(not self._positive(e) and normalize_term(e.indicator_term) in targets for e in new_ev)
        self._recount(ctx)
        sup = self._question_support(ctx, q)
        return {"form": form, "new_terms": [e.indicator_term for e in new_ev],
                "supported": [c for c, v in sup.items() if v == "positive"],
                "pending": [c for c, v in sup.items() if v == "pending"],
                "denied": [c for c, v in sup.items() if v == "negative"]}

    def _question_support(self, ctx, q) -> dict[str, str]:
        out = {}
        by_id = {e.evidence_id: e for e in ctx.evidence}
        evs = [by_id[i] for i in q.get("evidence_ids") or [] if i in by_id and not by_id[i].superseded]
        family = []
        for e in evs:                       # include same-term twins (they carry the other KB rows)
            family += [x for x in ctx.evidence if x.twin_of == e.evidence_id and not x.superseded]
        for c in q.get("target_chakras") or []:
            if q.get("skipped"):
                out[c] = "neutral"
                continue
            pos = [e for e in [*evs, *family] if self._positive(e) and c in self._ev_chakras(e)]
            if pos:
                settled = [e for e in pos if not (e.status == EvidenceStatus.UNRESOLVED and len(self._ev_chakras(e)) > 1)]
                out[c] = "positive" if settled else "pending"
            elif q.get("denied"):
                out[c] = "negative"
            else:
                out[c] = "neutral"
        return out

    def _recount(self, ctx):
        st = self._st(ctx)
        for t in st["tracks"].values():
            t["probes"] = t["positive"] = t["negative"] = t["neutral"] = t["pending"] = 0
        for qid in st["answered"]:
            q = st["questions"].get(qid) or {}
            if q.get("purpose") not in ("probe", "confirm_new", "screen"):
                continue
            for c, v in self._question_support(ctx, q).items():
                t = st["tracks"].get(c)
                if not t or q["index"] <= t.get("since", 0):
                    continue
                t["probes"] += 1
                t[v] += 1

    # ------------------------------------------------------------------ re-evaluation after every answer
    def _hyp_scores(self, ctx) -> dict[str, float]:
        try:
            if settings.chakra_hypotheses_enabled and "hypothesis_state" in ctx.patient_state:
                self.svc.hypotheses.update(ctx)
                return self.svc.hypotheses.scores(ctx)
        except Exception:  # noqa: BLE001
            log.exception("hypothesis update failed")
        st = self._st(ctx) or {}
        return {c: t.get("prior", 0.0) for c, t in (st.get("tracks") or {}).items()}

    def _live(self, ctx, sid) -> dict[str, dict]:
        """Deterministic evidence score for every chakra right now (the same scorer End Session uses)."""
        stage = ctx.stage
        try:
            report = self.svc.score(sid)
        except Exception:  # noqa: BLE001
            log.exception("live scoring failed")
            return {}
        finally:
            ctx.stage = stage
        out = {}
        for r in report.results:
            out[r.chakra] = {"status": r.status, "status_label": r.status_label, "overall": r.overall_score or 0.0,
                             "severity": r.severity_band, "rank": r.rank, "units": r.independent_evidence_units,
                             "direction": r.direction_label or r.direction,
                             "terms": sorted({t.term for t in r.trace if t.counted and t.term}),
                             "pending": bool(r.pending_clarification)}
        return out

    def _sync(self, ctx, sid) -> list[dict]:
        """Pick up chakras that appeared in the evidence and decide every open chakra."""
        st = self._st(ctx)
        if not st:
            return []
        changes = []
        seen = set(st.get("seen_evidence") or [])
        live = self._live(ctx, sid)
        for ev in ctx.evidence:
            if ev.evidence_id in seen or ev.twin_of or ev.superseded:
                continue
            chakras = self._ev_chakras(ev)
            if len(chakras) > 1 and ev.status == EvidenceStatus.UNRESOLVED and self._positive(ev):
                continue          # ambiguous: looked at again once the clarification picked one chakra
            seen.add(ev.evidence_id)
            if not self._positive(ev):
                continue
            for c in chakras:
                t = st["tracks"].get(c)
                if not t:
                    continue
                if ev.indicator_term and ev.indicator_term not in t["evidence_terms"]:
                    t["evidence_terms"].append(ev.indicator_term)
                quote = (ev.quote or "").strip()
                note = f"Patient said \"{quote[:80]}\" -> {ev.indicator_term}" if quote else f"Evidence: {ev.indicator_term}"
                if t["status"] == "not_applicable":
                    t.setdefault("notes", []).append(note)
                    continue
                if t["status"] in ("untested", "screening", "cleared") or (
                        t["status"] == "rejected" and self.dcfg.get("reopen_rejected_on_new_evidence", True) and not t["reopened"]):
                    was = t["status"]
                    t["reopened"] = t["reopened"] or was == "rejected"
                    t["status"], t["origin"] = "emerging", t["origin"] or "patient_words"
                    if was != "screening":
                        # earlier questions (that found nothing) do not count against a new finding
                        t["since"] = max([st["questions"][i]["index"] for i in st["answered"]] or [0])
                    t["reasons"].insert(0, note)
                    changes.append({"chakra": c, "from": was, "to": "emerging", "why": note})
                    ctx.audit("ADAPTIVE_CHAKRA_EMERGING", chakra=c, term=ev.indicator_term, previous=was)
        st["seen_evidence"] = sorted(seen)
        self._recount(ctx)
        for c, t in st["tracks"].items():
            if t["status"] not in ACTIVE:
                continue
            ch = self._decide(ctx, c, t, live.get(c) or {})
            if ch:
                changes.append(ch)
        return changes

    def _decide(self, ctx, c, t, live) -> dict | None:
        imb = is_imbalanced(live.get("status"))
        units = int(live.get("units") or 0)
        overall = float(live.get("overall") or 0.0)
        min_rej = int(self.limits.get("min_probes_to_reject", 2))
        max_p = int(self.limits.get("max_probes_per_chakra", 4))
        need_pos = int(self.dcfg.get("confirm_requires_positive_probes", 1))
        alt_units = int(self.dcfg.get("confirm_alternative_independent_units", 2))
        new, why = None, None
        if imb and (t["positive"] >= need_pos or units >= alt_units):
            new = "confirmed"
            why = (f"Evidence score {overall:.2f} ({live.get('severity')}) with {units} independent finding(s): "
                   + ", ".join(live.get("terms") or []))
        elif t.get("pending"):
            return None                      # a clarification will tell which chakra the answer belongs to
        elif t["status"] == "screening":
            if t["probes"] >= 1 and t["positive"] == 0 and not imb:
                new, why = "cleared", "Screening question found no sign of this area."
            elif t["positive"] > 0:
                new, why = "emerging", "Screening question found a sign of this area; confirming."
        elif t["probes"] >= min_rej and t["positive"] == 0 and not imb and not live.get("pending"):
            new, why = "rejected", f"{t['probes']} targeted question(s) found no support (evidence score {overall:.2f})."
        elif t["probes"] >= max_p:
            if imb:
                new, why = "confirmed", f"Evidence score {overall:.2f} after {t['probes']} questions."
            else:
                new, why = "rejected", (f"Not supported after {t['probes']} questions (evidence score {overall:.2f} is "
                                        "below the imbalance band).")
        if not new:
            return None
        was = t["status"]
        t["status"], t["decision_reason"] = new, why
        ctx.audit("ADAPTIVE_CHAKRA_DECIDED", chakra=c, previous=was, status=new, reason=why)
        return {"chakra": c, "from": was, "to": new, "why": why}

    def _close(self, ctx, chakra, live, why):
        t = self._st(ctx)["tracks"][chakra]
        if is_imbalanced((live.get(chakra) or {}).get("status")):
            t["status"] = "confirmed"
        else:
            t["status"] = "cleared" if t["status"] == "screening" else "rejected"
        t["decision_reason"] = why
        ctx.audit("ADAPTIVE_CHAKRA_DECIDED", chakra=chakra, status=t["status"], reason=why)

    # ------------------------------------------------------------------ 4. ranking / views
    def board(self, ctx, sid, live=None) -> list[dict]:
        st = self._st(ctx)
        if not st:
            return []
        live = live if live is not None else self._live(ctx, sid)
        hyp = self._hyp_scores(ctx)
        rows = []
        for c in self.kb.chakra_names:
            t = st["tracks"][c]
            lv = live.get(c) or {}
            rows.append({"chakra": c, "assessment": t["status"], "origin": t["origin"],
                         "evidence_score": round(float(lv.get("overall") or 0.0), 3),
                         "evidence_status": lv.get("status"), "evidence_status_label": lv.get("status_label"),
                         "severity": lv.get("severity"), "direction": lv.get("direction"),
                         "imbalanced": is_imbalanced(lv.get("status")), "evidence_terms": lv.get("terms") or [],
                         "hypothesis": round(float(hyp.get(c, t.get("prior", 0.0))), 3),
                         "questions_asked": t["probes"], "supported": t["positive"], "denied": t["negative"],
                         "reason": t.get("decision_reason") or (t["reasons"][0] if t["reasons"] else None),
                         "notes": t.get("notes", [])})
        order = {"confirmed": 0, "emerging": 1, "suspected": 2, "screening": 3, "untested": 4, "rejected": 5,
                 "cleared": 6, "not_applicable": 7}
        rows.sort(key=lambda r: (not r["imbalanced"], -r["evidence_score"], order.get(r["assessment"], 9), -r["hypothesis"]))
        rank = 0
        for r in rows:
            if r["imbalanced"]:
                rank += 1
                r["rank"] = rank
            else:
                r["rank"] = None
        return rows

    def _progress(self, ctx) -> dict:
        st = self._st(ctx)
        tracks = st["tracks"].values()
        asked = len([q for q in st["questions"].values() if q["purpose"] != "clarify" and q["answered"]])
        return {"asked": asked, "max_questions": int(self.limits.get("max_questions", 20)),
                "clarifications": len([q for q in st["questions"].values() if q["purpose"] == "clarify" and q["answered"]]),
                "open_chakras": [t["chakra"] for t in tracks if t["status"] in ACTIVE],
                "confirmed": [t["chakra"] for t in tracks if t["status"] == "confirmed"],
                "ruled_out": [t["chakra"] for t in tracks if t["status"] in ("rejected", "cleared")],
                "not_applicable": [t["chakra"] for t in tracks if t["status"] == "not_applicable"],
                "unchecked": self._coverage_open(ctx), "coverage_round": bool(st.get("sweep"))}

    def _view(self, ctx, sid, q, include_analysis=False) -> dict:
        st = self._st(ctx)
        live = self._live(ctx, sid)
        quadrants = self.quadrant_suggestions(ctx, sid)
        guidance = None if q else self._guidance(ctx, sid, quadrants)
        status = "QUESTION" if q else ({"choose_quadrant": "CHOOSE_QUADRANT", "quadrant_decision": "QUADRANT_DECISION"}
                                       .get((guidance or {}).get("kind"), "COMPLETE"))
        out = {"status": status, "session_id": sid, "quadrants": quadrants, "guidance": guidance,
               "current_quadrant": st.get("current_quadrant"), "quadrant_mode": st.get("quadrant_mode", "normal"),
               "question": copy.deepcopy(q) if q else None, "board": self.board(ctx, sid, live),
               "progress": self._progress(ctx), "complete_reason": st.get("complete_reason") if not q else None,
               "is_diagnosis": False}
        if include_analysis:
            a = st["analysis"]
            out["analysis"] = {k: a[k] for k in ("profile", "suspected", "not_applicable", "excluded_quadrants",
                                                  "rules_fired", "patient_word_leads", "low_relevance", "llm_used", "label",
                                                  "ranked")}
            out["opening_source"] = st.get("opening_source")
        return out

    def state(self, sid) -> dict:
        ctx = self.svc._ctx(sid)
        st = self._require(ctx)
        view = self._view(ctx, sid, st["questions"].get(st.get("pending")) if st.get("pending") else None,
                          include_analysis=True)
        view["history"] = [{k: v for k, v in st["questions"][qid].items() if k != "answer"} | {"answered": st["questions"][qid]["answered"]}
                           for qid in st["order"]]
        return view

    def final_summary(self, ctx, sid) -> dict | None:
        st = self._st(ctx)
        if not st:
            return None
        return {"board": self.board(ctx, sid), "progress": self._progress(ctx),
                "analysis": {k: st["analysis"][k] for k in ("suspected", "not_applicable", "excluded_quadrants",
                                                           "rules_fired", "llm_used")},
                "complete_reason": st.get("complete_reason"),
                "questions": [{"id": q["id"], "text": q["text"], "purpose": q["purpose"], "quadrant": q["quadrant"],
                               "target_terms": q["target_terms"], "target_chakras": q["target_chakras"],
                               "outcome": q.get("outcome"), "skipped": q.get("skipped", False)}
                              for q in (st["questions"][i] for i in st["order"])]}

    def track_info(self, ctx, chakra) -> dict | None:
        st = self._st(ctx)
        t = ((st or {}).get("tracks") or {}).get(chakra)
        return {k: t.get(k) for k in ("status", "probes", "positive", "negative")} if t else None

    def track_status(self, ctx, chakra) -> str | None:
        st = self._st(ctx)
        return ((st or {}).get("tracks") or {}).get(chakra, {}).get("status")
