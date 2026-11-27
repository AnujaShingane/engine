"""Chakra Hypothesis Engine: HYPOTHESIS != DIAGNOSIS.

A working score per chakra that answers one question only: "where should the next question look?"

  patient's own words (concerns, sleep, notes, therapist context)
        -> risk factors (config/context_risk_factors.json)
        -> candidate KB indicators  -> their KB chakra associations  -> INITIAL PRIORS (capped 0.60)
  every answer
        -> evidence boosts the candidate chakras (ambiguous evidence is spread over its candidates)
        -> a denial lowers them                                        -> UPDATED HYPOTHESES

Hard separations (tests enforce them):
  * Hypotheses are NEVER read by the ScoringEngine. A chakra is imbalanced only because of evidence.
  * Age, gender and city are NEVER inputs (KB: demographics direct_chakra_weight = 0.0).
  * Every chakra link comes from the validated KB association of an indicator, never from this module.
  * Output is always labelled "hypothesis" and carries the reasons behind every number.

Used for: ordering clarification questions, steering question retrieval toward KB vocabulary that
can confirm or rule out the leading hypotheses, and the therapist's "working hypotheses" panel.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from app.core.enums import EvidenceStatus
from app.knowledge.indicator_repository import normalize_term

_CONFIG = Path(__file__).resolve().parents[2] / "config" / "context_risk_factors.json"
_STRENGTH = {"Strong": 1.0, "Medium": 0.6, "Weak": 0.3}
_INTENSITY = {"Mild": 0.4, "Moderate": 0.7, "Severe": 1.0}
_SLEEP_NEGATIVE = re.compile(r"\b(regular|good|excellent|normal|sound|well)\b", re.I)


def _load() -> dict:
    try:
        return json.loads(_CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"baseline_prior": 0.10, "prior_cap": 0.60, "factors": {}, "update": {}}


class HypothesisEngine:
    def __init__(self, kb, indicators):
        self.kb, self.indicators = kb, indicators
        self.cfg = _load()
        self.up = self.cfg.get("update") or {}
        self.chakras = list(kb.chakra_names)
        self._by_term: dict[str, list[str]] = {}
        for ind in indicators.all():
            self._by_term.setdefault(normalize_term(ind.term), [])
            if ind.indicator_id not in self._by_term[normalize_term(ind.term)]:
                self._by_term[normalize_term(ind.term)].append(ind.indicator_id)
        self._compiled = {
            fid: [re.compile(p, re.I) for p in f.get("detect", [])] for fid, f in (self.cfg.get("factors") or {}).items()}

    # ------------------------------------------------------------------ KB links
    def _assoc(self, indicator_ids) -> dict[str, float]:
        """{chakra: strength weight} from the validated KB rows of these indicators (best row per chakra)."""
        out: dict[str, float] = {}
        for iid in indicator_ids:
            for row in self.indicators.get_by_id(iid):
                out[row.chakra] = max(out.get(row.chakra, 0.0), _STRENGTH.get(row.association_rating, 0.0))
        return out

    def _term_ids(self, term: str) -> list[str]:
        return self._by_term.get(normalize_term(term), [])

    # ------------------------------------------------------------------ priors
    def detect_factors(self, profile) -> list[dict]:
        """Risk factors present in the patient's OWN stated text (and the sleep field)."""
        text = profile.stated_text() if profile else ""
        sleep = (getattr(profile, "sleep", None) or "") if profile else ""
        found = []
        for fid, f in (self.cfg.get("factors") or {}).items():
            hit = next((m.group(0) for rx in self._compiled[fid] for m in [rx.search(text)] if m), None)
            if not hit and sleep and f.get("sleep_field_values"):
                if any(v in sleep.lower() for v in f["sleep_field_values"]) and not _SLEEP_NEGATIVE.search(sleep):
                    hit = f"sleep pattern: {sleep}"
            if hit:
                found.append({"factor": fid, "matched": hit, "reason": f.get("reason"), "weight": f.get("weight", 0.2),
                              "indicators": [t for t in f.get("indicators", []) if self._term_ids(t)]})
        return found

    def initial(self, profile) -> dict:
        base, cap = float(self.cfg.get("baseline_prior", 0.10)), float(self.cfg.get("prior_cap", 0.60))
        factors = self.detect_factors(profile)
        parts: dict[str, list[tuple[float, str]]] = {c: [] for c in self.chakras}
        suggested: list[str] = []
        for f in factors:
            for term in f["indicators"]:
                ids = self._term_ids(term)
                assoc = self._assoc(ids)
                if not assoc:
                    continue
                if term not in suggested:
                    suggested.append(term)
                for chakra, sw in assoc.items():
                    # an indicator shared by several chakras is spread across them: it is a lead, not an answer
                    parts[chakra].append((f["weight"] * sw / len(assoc), f"{f['reason']} -> {term}"))
        hyp = {}
        for chakra in self.chakras:
            score = 0.0
            for w, _ in parts[chakra]:
                score += (1 - score) * w
            prior = round(min(cap, base + (1 - base) * score), 3)
            hyp[chakra] = {"prior": prior, "score": prior, "evidence_boost": 0.0, "negation": 1.0,
                           "reasons": [r for _, r in sorted(parts[chakra], key=lambda x: -x[0])][:4]}
        return {"hypotheses": hyp, "factors": factors, "suggested_indicators": suggested}

    # ------------------------------------------------------------------ updates from answers
    def update(self, ctx) -> dict:
        """Recompute from the stored priors + ALL session evidence (deterministic, order independent)."""
        state = ctx.patient_state.get("hypothesis_state")
        if not state:
            state = {"hypotheses": {c: {"prior": round(float(self.cfg.get("baseline_prior", 0.10)), 3), "score": 0.0,
                                        "evidence_boost": 0.0, "negation": 1.0, "reasons": []} for c in self.chakras},
                     "factors": [], "suggested_indicators": []}
        hyp = state["hypotheses"]
        up = self.up
        ceiling = float(up.get("ceiling", 0.95))
        boosts: dict[str, list[tuple[float, str]]] = {c: [] for c in self.chakras}
        neg = {c: 1.0 for c in self.chakras}
        seen_groups = set()
        for ev in ctx.evidence:
            if ev.superseded or ev.twin_of:
                continue
            rows = {}
            for member in [ev] + [e for e in ctx.evidence if e.twin_of == ev.evidence_id]:
                for r in self.indicators.get_by_id(member.canonical_indicator_id):
                    rows[r.chakra] = max(rows.get(r.chakra, 0.0), _STRENGTH.get(r.association_rating, 0.0))
            if getattr(ev, "selected_chakra", None) and ev.selected_chakra in rows:
                rows = {ev.selected_chakra: rows[ev.selected_chakra]}       # clarified: one chakra only
            if not rows:
                continue
            term = ev.indicator_term or "indicator"
            if ev.status == EvidenceStatus.NEGATIVE or ev.polarity == "negative":
                for chakra, sw in rows.items():
                    neg[chakra] = max(float(up.get("negation_floor", 0.5)),
                                      neg[chakra] * (1 - float(up.get("negation_factor", 0.35)) * sw / len(rows)))
                continue
            if ev.status == EvidenceStatus.HISTORICAL or ev.currentness == "historical":
                continue
            gkey = (ev.correlation_group or ev.canonical_indicator_id)
            if gkey in seen_groups:
                continue                                                    # one underlying problem counts once
            seen_groups.add(gkey)
            rel = {EvidenceStatus.CONFIRMED: 1.0, EvidenceStatus.RESOLVED_AFTER_CLARIFICATION: 1.0,
                   EvidenceStatus.PROVISIONAL: float(up.get("provisional_weight", 0.6)),
                   EvidenceStatus.UNRESOLVED: float(up.get("unresolved_weight", 0.5))}.get(ev.status)
            if rel is None:
                continue
            iw = _INTENSITY.get(ev.intensity or "Mild", 0.4)
            spread = 1 if ev.status in (EvidenceStatus.CONFIRMED, EvidenceStatus.RESOLVED_AFTER_CLARIFICATION) else len(rows)
            for chakra, sw in rows.items():
                boosts[chakra].append((sw * iw * rel / spread, f"{term} ({ev.status.value.lower()})"))
        for chakra in self.chakras:
            h = hyp[chakra]
            b = 0.0
            for w, _ in sorted(boosts[chakra], key=lambda x: -x[0]):
                b += (1 - b) * w
            combined = 1 - (1 - h["prior"]) * (1 - b)
            h["evidence_boost"], h["negation"] = round(b, 3), round(neg[chakra], 3)
            h["score"] = round(min(ceiling, combined * neg[chakra]), 3)
            h["evidence_reasons"] = [r for _, r in sorted(boosts[chakra], key=lambda x: -x[0])][:5]
        ctx.patient_state["hypothesis_state"] = state
        return state

    # ------------------------------------------------------------------ views
    def band(self, score: float) -> str:
        b = self.up.get("bands") or {"low_below": 0.25, "medium_below": 0.55}
        return "low" if score < b["low_below"] else "medium" if score < b["medium_below"] else "high"

    def view(self, ctx) -> dict:
        """Therapist-facing list, highest hypothesis first. Always labelled as hypotheses."""
        state = ctx.patient_state.get("hypothesis_state") or self.update(ctx)
        rows = [{"chakra": c, "score": h["score"], "level": self.band(h["score"]), "prior": h["prior"],
                 "evidence_boost": h["evidence_boost"], "reasons": [*h.get("reasons", []), *h.get("evidence_reasons", [])][:5],
                 "status": "hypothesis"} for c, h in state["hypotheses"].items()]
        rows.sort(key=lambda r: (-r["score"], r["chakra"]))
        return {"label": "Working hypotheses - they guide the questions and are NOT findings. A chakra is "
                         "imbalanced only when the evidence score says so.",
                "hypotheses": rows, "risk_factors": [{"factor": f["factor"], "matched": f["matched"]}
                                                      for f in state.get("factors", [])],
                "uses_demographics_for_scoring": False}

    def scores(self, ctx) -> dict[str, float]:
        state = ctx.patient_state.get("hypothesis_state") or self.update(ctx)
        return {c: h["score"] for c, h in state["hypotheses"].items()}

    def suggested_probes(self, ctx, limit=4) -> list[str]:
        """KB indicator terms worth asking about next: indicators of the leading hypotheses that the
        session has not evidenced or denied yet. Used only to bias question retrieval."""
        state = ctx.patient_state.get("hypothesis_state") or self.update(ctx)
        known = {normalize_term(e.indicator_term) for e in ctx.evidence if not e.superseded}
        lead = sorted(state["hypotheses"].items(), key=lambda kv: -kv[1]["score"])[:3]
        out: list[str] = []
        for chakra, h in lead:
            if h["score"] < 0.2:
                continue
            for ind in self.indicators.all():
                if ind.chakra == chakra and ind.domain in {"emotion", "behaviour"} and normalize_term(ind.term) not in known \
                        and ind.association_rating == "Strong" and ind.term not in out:
                    out.append(ind.term)
                if len(out) >= limit * 3:
                    break
        # prefer the factor-suggested terms first, then the rest
        pref = [t for t in state.get("suggested_indicators", []) if normalize_term(t) not in known]
        return list(dict.fromkeys([*pref, *out]))[:limit]
