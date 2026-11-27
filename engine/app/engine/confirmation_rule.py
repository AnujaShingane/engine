"""Clinical confirmation rule for the adaptive assessment (engine logic; the KB is unchanged).

The finalized scorer turns ONE indicator into an imbalance: a Strong indicator at Moderate intensity
already scores 0.70 ("Moderate"), one Mild answer scores 0.40 ("Mild"). In a 30-40 question
conversation almost every chakra collects one such answer, so nearly every chakra came out imbalanced.

A therapist confirms an imbalance only from a consistent PATTERN. On top of the scorer's band
(which still sets severity and direction) a chakra is called imbalanced only when one of these holds:

  A. pattern   - at least `min_independent` (2) independent findings (correlated findings count once),
                 at least one firm (confirmed / resolved), at least one that is SPECIFIC to this chakra
                 (the KB links it to at most `specific_max_chakras` chakras - "Anxiety" or "Insomnia",
                 linked to 3-4 chakras, cannot carry a chakra alone), and at least one the patient
                 stated as Moderate or Severe;
  B. one strong sign - a single firm, specific, Strong-association finding the patient stated as Severe.

Otherwise the chakra is reported as Balanced with its findings listed as minor signs. Everything is
configurable in config/adaptive_assessment.json -> "confirmation_rule".
"""
from __future__ import annotations

import re

DEFAULTS = {"severity_from_pattern": True, "severe_min_findings": 4, "enabled": True, "min_independent": 2, "specific_max_chakras": 2,
            "pattern_needs_intensity": ["Moderate", "Severe"], "single_sign_intensity": ["Severe"],
            "single_sign_strength": ["Strong"], "firm_reliability": 1.0}


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", (t or "").strip().lower())


class ConfirmationRule:
    def __init__(self, kb, cfg: dict | None = None):
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.links: dict[str, set[str]] = {}
        for ind in getattr(kb, "indicators", None) or []:
            term, chakra = getattr(ind, "term", None), getattr(ind, "chakra", None)
            if term and chakra:
                self.links.setdefault(_norm(term), set()).add(chakra)

    def chakras_for(self, term) -> int:
        return len(self.links.get(_norm(term), set())) or 1

    def check(self, result) -> tuple[bool, str, list[dict]]:
        """(passes, reason, findings) for one ChakraResult that the scorer put in the imbalance band."""
        c = self.cfg
        counted = [t for t in result.trace if t.counted and (t.contribution or 0) > 0]
        firm = [t for t in counted if (t.reliability_weight or 0) >= float(c["firm_reliability"])]
        specific = [t for t in firm if self.chakras_for(t.term) <= int(c["specific_max_chakras"])]
        stated = [t for t in firm if t.intensity in c["pattern_needs_intensity"] and not t.intensity_assumed]
        findings = [{"term": t.term, "intensity": t.intensity if not t.intensity_assumed else "not stated",
                     "firm": t in firm, "specific": t in specific,
                     "linked_chakras": self.chakras_for(t.term)} for t in counted]
        if len(counted) >= int(c["min_independent"]) and firm and specific and stated:
            return True, (f"{len(counted)} independent findings, {len(specific)} specific to this chakra, "
                          f"{len(stated)} stated as moderate or severe."), findings
        single = [t for t in specific if t.intensity in c["single_sign_intensity"] and not t.intensity_assumed
                  and t.strength in c["single_sign_strength"]]
        if single:
            return True, f"One strong, specific sign stated as severe: {single[0].term}.", findings
        why = []
        if len(counted) < int(c["min_independent"]):
            why.append(f"only {len(counted)} finding{'s' if len(counted) != 1 else ''}")
        if not specific:
            why.append("no finding specific to this chakra (the findings are shared with several chakras)")
        if not stated:
            why.append("nothing the patient described as moderate or severe")
        if not firm:
            why.append("nothing confirmed yet")
        return False, "Not enough for an imbalance: " + "; ".join(why) + ".", findings


    def severity(self, result) -> str:
        """Clinical severity of a CONFIRMED imbalance (adaptive sessions), from what the patient stated:
        Severe   - a firm finding the patient called severe, or a broad pattern (>= severe_min_findings
                   independent findings, at least two of them moderate or severe);
        Moderate - a pattern with at least one finding stated moderate or severe;
        Mild     - otherwise.
        The scorer's band (noisy-OR of the contributions) turns ANY two moderate findings into 'Severe'."""
        c = self.cfg
        counted = [t for t in result.trace if t.counted and (t.contribution or 0) > 0]
        firm = [t for t in counted if (t.reliability_weight or 0) >= float(c["firm_reliability"])]
        stated = [t for t in firm if not t.intensity_assumed]
        severe = [t for t in stated if t.intensity == "Severe"]
        modplus = [t for t in stated if t.intensity in ("Moderate", "Severe")]
        if severe or (len(counted) >= int(c["severe_min_findings"]) and len(modplus) >= 2):
            return "Severe"
        if modplus:
            return "Moderate"
        return "Mild"
