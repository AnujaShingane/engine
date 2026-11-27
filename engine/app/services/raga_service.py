"""Raga recommendation for imbalanced chakras.

Source of truth: config/raga_chakra_mapping.json, built from the therapist's "Raaga Connection" table
(scripts/build_raga_chakra_mapping.py). Each raga is linked to the chakra of its Vadi swar and of its
Sanvaadi swar. The service:

  * takes the chakras the assessment found imbalanced (``approved_chakras``) and, when given, their
    scores (``chakra_results``) so the most affected chakra counts most;
  * ranks every raga linked to those chakras (Vadi link > Sanvaadi link; a raga that serves several
    imbalanced chakras gets a bonus), keeping the best few per chakra;
  * treats time of day as a preference (ordering + a visible flag), never a filter;
  * marks ragas the KB safety file flags for clinical review;
  * never decides: every candidate requires therapist approval, and the mapping says nothing about
    Deficient vs Excess, so direction is left to the therapist.

If the mapping file is missing, the old behaviour applies: no candidates and a governance note.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from app.knowledge.raga_repository import RagaRepository

log = logging.getLogger("anahat.raga")

DEFAULT_MAPPING_PATH = Path(__file__).resolve().parents[2] / "config" / "raga_chakra_mapping.json"
ROLE_LABEL = {"vadi": "Vadi swar", "sanvadi": "Sanvaadi swar", "unspecified": "linked swar"}
DEFAULT_RANKING = {"role_weight": {"vadi": 1.0, "sanvadi": 0.6, "unspecified": 0.8},
                   "multi_chakra_bonus": 0.25, "per_chakra_limit": 5, "total_limit": 12}


def _short(chakra: str) -> str:
    return str(chakra).replace(" Chakra", "")


def load_mapping(path=None) -> dict | None:
    """Read the mapping. A configured path that cannot be read falls back to the bundled file."""
    for p in ([Path(path)] if path else []) + [DEFAULT_MAPPING_PATH]:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data.get("ragas"), list):
            return data
    log.warning("raga mapping not available (looked at %s)", path or DEFAULT_MAPPING_PATH)
    return None


class RagaService:
    def __init__(self, kb, mapping_path=None, mapping: dict | None = None):
        self.kb = kb
        self.repo = RagaRepository(kb)
        self.mapping = mapping if mapping is not None else load_mapping(mapping_path)

    # ------------------------------------------------------------------ time of day
    @staticmethod
    def _time_match(label: str | None, traditional: str | None) -> bool:
        if not label or not traditional:
            return True
        a, b = label.lower(), traditional.lower()
        if "any time" in b:
            return True
        return a in b or b in a

    @classmethod
    def _time_flag(cls, label, times):
        """True / False when a time was asked for and the raga has a known time; else None."""
        if not label or not times:
            return None
        return any(cls._time_match(label, t) for t in times)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _chakra_weights(approved, chakra_results):
        """chakra -> weight in (0, 1]; the most affected chakra is 1. Falls back to equal weights."""
        raw = {}
        for r in chakra_results or []:
            get = (lambda k, d=None: r.get(k, d)) if isinstance(r, dict) else (lambda k, d=None: getattr(r, k, d))
            name = get("chakra")
            if name in approved:
                raw[name] = float(get("score") or get("presence_score") or 0.0)
        top = max(raw.values(), default=0.0)
        return {c: (max(raw.get(c, 0.0) / top, 0.25) if top > 0 else 1.0) for c in approved}

    def _safety_note(self, flagged: bool):
        return ["clinical_review_required"] if flagged else []

    # ------------------------------------------------------------------ main entry
    def candidates(self, *, approved_chakras=None, current_time_label=None, preferences=None, chakra_results=None):
        notes = []
        if not self.mapping:
            notes.append("No validated chakra-to-raga mapping")
            return {"candidates": [], "blocked": [], "governance_notes": notes, "status": "NO_APPROVED_RAGA_MAPPING"}

        targets = list(dict.fromkeys(approved_chakras or []))
        if not targets:
            return {"candidates": [], "blocked": [], "governance_notes": notes, "status": "SKIPPED_NO_SUPPORTED_CHAKRA"}

        cfg = {**DEFAULT_RANKING, **(self.mapping.get("ranking") or {})}
        role_w = {**DEFAULT_RANKING["role_weight"], **(cfg.get("role_weight") or {})}
        weights = self._chakra_weights(set(targets), chakra_results)

        scored = []
        for raga in self.mapping["ragas"]:
            hits = [l for l in raga["links"] if l["chakra"] in weights]
            if not hits:
                continue
            per_chakra = {l["chakra"]: weights[l["chakra"]] * role_w.get(l["role"], role_w["unspecified"]) for l in hits}
            score = sum(per_chakra.values()) + (cfg["multi_chakra_bonus"] * (len(per_chakra) - 1) if len(per_chakra) > 1 else 0.0)
            times = raga.get("traditional_performance_times") or []
            scored.append({"raga": raga, "hits": hits, "per_chakra": per_chakra, "score": score,
                           "time_ok": self._time_flag(current_time_label, times)})

        def order(item):
            # best score first; then ragas whose time fits now; then name for a stable order
            return (-round(item["score"], 6), 0 if item["time_ok"] else 1 if item["time_ok"] is None else 2, item["raga"]["name"].lower())

        scored.sort(key=order)

        # keep the best few per imbalanced chakra, then cap the whole list
        chosen, taken = [], {c: 0 for c in targets}
        limit = int(cfg["per_chakra_limit"])
        for item in scored:
            serves = [c for c in item["per_chakra"] if taken[c] < limit]
            if not serves:
                continue
            for c in serves:
                taken[c] += 1
            item["serves"] = serves
            chosen.append(item)
        chosen = chosen[: int(cfg["total_limit"])]

        out = []
        for item in chosen:
            raga = item["raga"]
            hits = sorted(item["hits"], key=lambda l: -item["per_chakra"][l["chakra"]])
            primary = hits[0]
            reasons = [f"{ROLE_LABEL.get(l['role'], 'linked swar')} ({l['swar']}) = {_short(l['chakra'])} chakra" for l in hits]
            times = raga.get("traditional_performance_times") or []
            reason = "Raag-chakra table: " + "; ".join(reasons) + ("; covers more than one imbalanced chakra" if len(hits) > 1 else "")
            flagged = bool(raga.get("safety_review_flag"))
            out.append({
                "raga": raga["name"], "name": raga["name"], "id": raga["id"],
                "chakra": primary["chakra"], "chakras": [l["chakra"] for l in hits],
                "links": [{"chakra": l["chakra"], "role": l["role"], "swar": l["swar"]} for l in hits],
                "score": round(item["score"], 3),
                "traditional_performance_time": raga.get("traditional_performance_time"),
                "time_matches_now": item["time_ok"],
                "reason": reason,
                "review_status": raga.get("review_status", "therapist_provided_mapping"),
                "safety_flags": self._safety_note(flagged),
                "data_flags": raga.get("data_flags") or [],
                "requires_therapist_review": True,
            })

        by_chakra = {c: [o["raga"] for o in out if c in o["chakras"]] for c in targets}
        if not out:
            notes.append("No raga in the chakra-to-raga table is linked to the imbalanced chakras.")
        notes.append("Raga suggestions come from the therapist-provided raag-chakra table (Vadi/Sanvaadi swar of each raga); "
                     "they are decision support, not a diagnosis or treatment.")
        notes.append("The table does not distinguish a Deficient from an Excess chakra, so the therapist chooses what suits the direction found.")
        if any(o["safety_flags"] for o in out):
            notes.append("Ragas marked 'clinical_review_required' are flagged in the knowledge-base safety file: check the patient's disclosed history before choosing them.")
        notes.append("No validated contraindication data exists for any raga; absence of a flag does not mean a raga is safe for everyone.")
        if current_time_label:
            notes.append(f"Time of day ('{current_time_label}') only orders ties and is shown per raga; no raga is excluded for its time.")
        return {"candidates": out, "blocked": [], "by_chakra": by_chakra, "governance_notes": notes,
                "status": "AVAILABLE" if out else "NO_MATCH", "target_chakras": targets,
                "source": "Raaga Connection table (therapist-provided)"}
