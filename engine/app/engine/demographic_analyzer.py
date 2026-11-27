"""Demographic analysis: sign-up form + baseline -> which chakras are worth checking first.

    demographic form (age/DOB, gender, location, occupation, marital status, sleep pattern,
    main concerns, additional information) + baseline ratings + therapist context
          -> life stage, role, applicability (a 7-year-old is not assessed for the Sacral chakra,
             Profession / Personal Interests do not apply to a young child, ...)
          -> rules (config/demographic_chakra_rules.json) that name KB INDICATORS worth checking
             (a 45-year-old woman -> menopause-related sleep, mood, joint and energy changes ...)
          -> the patient's OWN words on the form (KB terms they named)
          -> optional local-LLM analysis (validated: only KB terms that really belong to the chakra)
          -> working hypotheses per chakra + the indicators to ask about first

Hard rules
  * Every chakra link comes from the validated KB association of an indicator. No rule, and not the
    LLM, can attach a chakra on its own.
  * The output is a HYPOTHESIS. It decides which questions are asked first; it never enters the
    evidence score (KB: demographics_not_evidence). A chakra is imbalanced only through answers.
"""
from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from app.engine import condition_concepts, semantic_matcher
from app.engine.patient_profile import PatientProfile
from app.knowledge.indicator_repository import normalize_term

log = logging.getLogger("anahat.adaptive.demographics")

_STRENGTH = {"Strong": 1.0, "Medium": 0.6, "Weak": 0.3}
_NEGATION = re.compile(r"\b(?:no|not|never|without|don'?t|doesn'?t|isn'?t|aren'?t|hardly|none)\W+(?:\w+\W+){0,2}$", re.I)


def _root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_json(path: str | Path, default: dict) -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = _root() / p
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.exception("Could not load %s; using defaults", p)
        return default


def _get(d: dict, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and d.get(k) not in (None, "", [], {}):
            return d.get(k)
    return default


def _norm_words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", (text or "").lower().replace("’", "'")))


def _grounded_form_signs(signs: list, form_text: str) -> list[dict]:
    """Keep only the model's signs whose quote really is in the patient's / therapist's form words
    (verbatim after normalisation, or at least 80 % of the quote's words in one form sentence)."""
    norm_form = _norm_words(form_text)
    sentences = [_norm_words(s) for s in re.split(r"(?<=[.!?;])\s+|\n+", form_text or "") if s.strip()]
    out, seen = [], set()
    for s in signs or []:
        s = s if isinstance(s, dict) else getattr(s, "model_dump", lambda: {})()
        quote, name = _norm_words(s.get("patient_quote") or ""), (s.get("sign") or "").strip()
        if len(quote) < 4 or not name or _norm_words(name) in seen:
            continue
        ok = quote in norm_form
        if not ok and len(quote.split()) >= 3:
            qw = set(quote.split())
            ok = any(len(qw & set(sent.split())) / len(qw) >= 0.8 for sent in sentences)
        if not ok:
            continue
        before = norm_form[: norm_form.find(quote)] if quote in norm_form else ""
        if _NEGATION.search(before[-40:] + " "):
            continue
        seen.add(_norm_words(name))
        out.append({"sign": name[:80], "quote": (s.get("patient_quote") or "")[:300], "life_area": s.get("life_area")})
    return out[:6]


def _age_from_dob(dob: str | None, today: date | None = None) -> int | None:
    if not dob:
        return None
    today = today or date.today()
    s = str(dob).strip()[:10]
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%m/%d/%Y"):
        try:
            d = datetime.strptime(s, fmt).date()
            age = today.year - d.year - ((today.month, today.day) < (d.month, d.day))
            return age if 0 <= age < 125 else None
        except ValueError:
            continue
    return None


def _gender(value: str | None) -> str | None:
    v = (value or "").strip().lower()
    if v in {"female", "f", "woman", "girl"}:
        return "female"
    if v in {"male", "m", "man", "boy"}:
        return "male"
    if v:
        return "other"
    return None


def _occupation_kind(occ: str | None, other: str | None, age: int | None) -> str:
    text = f"{occ or ''} {other or ''}".lower()
    if re.search(r"\bretire", text):
        return "retired"
    if re.search(r"\bstudent|school|college|university|pupil", text):
        return "student"
    if re.search(r"home ?maker|house ?wife|house ?husband|stay[- ]at[- ]home", text):
        return "homemaker"
    if re.search(r"\bunemploy|jobless|not working|between jobs", text):
        return "unemployed"
    if re.search(r"self[- ]?employ|business|entrepreneur|freelanc|shop|farmer|own firm", text):
        return "self_employed"
    if re.search(r"salar|employee|engineer|teacher|nurse|doctor|clerk|manager|officer|staff|job|work", text):
        return "salaried"
    if age is not None and age < 13:
        return "student"
    return "working" if text.strip() else "unknown"


@dataclass
class AdaptiveProfile(PatientProfile):
    """PatientProfile (used by the existing wording / applicability helpers) + the full form."""
    dob: str | None = None
    gender_norm: str | None = None
    stage: str = "unknown"                 # infant | child | adolescent | young_adult | adult | midlife | older_adult
    stage_label: str = "unknown"
    occupation_kind: str = "unknown"       # student | salaried | self_employed | homemaker | unemployed | retired | working
    location: str | None = None
    country: str | None = None
    education: str | None = None
    form_for: str | None = None
    caregiver: str | None = None
    concern_options: list[str] = field(default_factory=list)
    concern_text: str | None = None
    additional_info: str | None = None
    baseline: dict = field(default_factory=dict)

    def public(self) -> dict:
        """What the therapist sees (no name / email / phone)."""
        return {"age": self.age, "dob": self.dob, "gender": self.gender, "life_stage": self.stage,
                "life_stage_label": self.stage_label, "occupation": self.occupation,
                "occupation_kind": self.occupation_kind, "marital_status": self.marital_status,
                "location": self.location, "country": self.country, "education": self.education,
                "sleep_pattern": self.sleep, "main_concerns": list(self.concern_options),
                "other_concern": self.concern_text, "additional_info": self.additional_info,
                "form_filled_by": ("caregiver" if self.form_for == "care" else "self") if self.form_for else None,
                "caregiver": self.caregiver, "therapist_context": self.therapist_context,
                "baseline": dict(self.baseline or {})}

    def llm_view(self) -> dict:
        """The slice sent to the LOCAL model (no name, email, phone, DOB or exact location)."""
        return {"age": self.age, "life_stage": self.stage_label, "gender": self.gender,
                "occupation": self.occupation, "marital_status": self.marital_status,
                "lives_in": self.location, "sleep_pattern": self.sleep,
                "main_concerns": list(self.concern_options) + ([self.concern_text] if self.concern_text else []),
                "additional_information": self.additional_info, "therapist_context": self.therapist_context,
                "form_filled_by_caregiver": self.form_for == "care",
                "baseline_ratings_1_to_10": {k: v for k, v in (self.baseline or {}).items()}}

    def intake_text(self) -> str:
        """Same line format the existing intake parser and quadrant recommender read."""
        lines = ["PATIENT ASSESSMENT INFORMATION"]
        for label, value in (("Age", self.age), ("Gender", self.gender), ("Occupation", self.occupation),
                             ("Marital status", self.marital_status), ("City", self.location),
                             ("Sleep pattern", self.sleep)):
            if value not in (None, ""):
                lines.append(f"{label}: {value}")
        concerns = [c for c in [*self.concern_options, self.concern_text] if c]
        if concerns:
            lines.append("MAIN CONCERNS: " + ", ".join(concerns))
        if self.additional_info:
            lines.append("PATIENT FORM NOTES: " + self.additional_info)
        if self.therapist_context:
            lines.append("THERAPIST CONTEXT: " + self.therapist_context)
        return "\n".join(lines)

    def free_text(self) -> str:
        """Only what the patient / therapist wrote in their own words (used as evidence)."""
        parts = []
        if self.concern_text:
            parts.append(f"MAIN CONCERNS: {self.concern_text}")
        if self.additional_info:
            parts.append(f"PATIENT FORM NOTES: {self.additional_info}")
        if self.therapist_context:
            parts.append(f"THERAPIST CONTEXT: {self.therapist_context}")
        return "\n".join(parts)


def build_profile(demographics: dict | None, baseline: dict | None = None, therapist_context: str | None = None,
                  *, stages: list[dict] | None = None, today: date | None = None) -> AdaptiveProfile:
    d = demographics or {}
    p = AdaptiveProfile()
    p.dob = _get(d, "dob", "date_of_birth", "dateOfBirth")
    age = _get(d, "age")
    try:
        p.age = int(age) if age not in (None, "") else None
    except (TypeError, ValueError):
        m = re.search(r"\d{1,3}", str(age))
        p.age = int(m.group(0)) if m else None
    if p.age is None:
        p.age = _age_from_dob(p.dob, today)
    p.gender = _get(d, "gender")
    p.gender_norm = _gender(p.gender)
    occ = _get(d, "occupation")
    other_occ = _get(d, "other_occupation", "otherOccupation")
    p.occupation = other_occ if (occ == "Other" and other_occ) else occ
    p.occupation_kind = _occupation_kind(occ, other_occ, p.age)
    p.marital_status = _get(d, "marital_status", "maritalStatus")
    p.location = _get(d, "city", "location")
    p.city = p.location
    country = _get(d, "country")
    p.country = _get(d, "other_country", "otherCountry") if country == "Other" else country
    p.education = _get(d, "education_level", "educationLevel")
    p.sleep = _get(d, "sleep_pattern", "sleepPattern", "sleep")
    raw_concerns = _get(d, "concerns", "main_concerns", default=[]) or []
    if isinstance(raw_concerns, str):
        raw_concerns = [c.strip() for c in re.split(r"[,;]", raw_concerns) if c.strip()]
    p.concern_options = [c for c in raw_concerns if c and c not in ("Other", "Please Specify")]
    p.concern_text = _get(d, "other_concern", "otherConcern")
    p.additional_info = _get(d, "additional_info", "additionalInfo", "notes")
    p.form_for = _get(d, "form_for", "formFor")
    p.caregiver = _get(d, "relationship") if p.form_for == "care" else None
    p.therapist_context = therapist_context or _get(d, "therapist_context")
    p.notes = p.additional_info
    p.concerns = [*p.concern_options, *([p.concern_text] if p.concern_text else [])]
    p.baseline = dict(baseline or {})
    # life stages (fine-grained + the coarse one the existing helpers use)
    stages = stages or []
    if p.age is not None:
        for s in stages:
            if p.age <= s["max_age"]:
                p.stage, p.stage_label = s["id"], s.get("label", s["id"])
                break
        p.life_stage = ("child" if p.age < 12 else "adolescent" if p.age < 18 else
                        "older_adult" if p.age >= 60 else "adult")
    role = p.occupation_kind
    p.role = {"salaried": "working", "self_employed": "working"}.get(role, role)
    if p.role == "unknown" and p.life_stage in ("child", "adolescent"):
        p.role = "student"
    p.sources = sorted(k for k in ("age", "gender", "occupation", "marital_status", "city", "sleep", "concerns")
                       if getattr(p, {"concerns": "concerns", "sleep": "sleep", "city": "location"}.get(k, k), None))
    return p


class DemographicAnalyzer:
    def __init__(self, kb, indicators, answer_context=None, hypothesis_engine=None, *, rules: dict | None = None,
                 cfg: dict | None = None):
        self.kb, self.indicators = kb, indicators
        self.answer_context, self.hypothesis_engine = answer_context, hypothesis_engine
        self.rules = rules or {}
        self.cfg = cfg or {}
        self.chakras = list(kb.chakra_names)
        self._by_term: dict[str, list] = {}
        for ind in indicators.all():
            self._by_term.setdefault(normalize_term(ind.term), []).append(ind)

    # ------------------------------------------------------------------ KB helpers
    def kb_term(self, term: str) -> str | None:
        rows = self._by_term.get(normalize_term(term))
        return rows[0].term if rows else None

    def assoc(self, term: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for row in self._by_term.get(normalize_term(term), []):
            if row.chakra in self.chakras:
                out[row.chakra] = max(out.get(row.chakra, 0.0), _STRENGTH.get(row.association_rating, 0.0))
        return out

    def domain(self, term: str) -> str | None:
        rows = self._by_term.get(normalize_term(term))
        if not rows:
            return None
        doms = {r.domain for r in rows}
        return "emotion" if "emotion" in doms else ("behaviour" if "behaviour" in doms else rows[0].domain)

    # ------------------------------------------------------------------ applicability
    def applicability(self, profile: AdaptiveProfile) -> dict:
        app = (self.rules.get("applicability") or {})
        stage = app.get(profile.stage) or {}
        na = dict(stage.get("not_applicable_chakras") or {})
        quads = dict(stage.get("excluded_quadrants") or {})
        excluded = {normalize_term(t) for t in stage.get("excluded_indicators") or []}
        g = (app.get("_gender") or {}).get(profile.gender_norm or "") or {}
        excluded |= {normalize_term(t) for t in g.get("excluded_indicators") or []}
        r = (app.get("_role") or {}).get(profile.occupation_kind) or {}
        quads.update(r.get("excluded_quadrants") or {})
        return {"not_applicable_chakras": na, "excluded_quadrants": quads, "excluded_indicators": excluded}

    # ------------------------------------------------------------------ rules
    @staticmethod
    def _baseline_ok(cond: dict, baseline: dict) -> bool:
        v = (baseline or {}).get(cond.get("field"))
        if v in (None, ""):
            return False
        op, target = cond.get("op"), cond.get("value")
        try:
            if op == ">=":
                return float(v) >= float(target)
            if op == "<=":
                return float(v) <= float(target)
            if op == "in":
                return str(v).strip().lower() in {str(t).lower() for t in target}
        except (TypeError, ValueError):
            return False
        return False

    def _fires(self, when: dict, p: AdaptiveProfile) -> bool:
        if "age_min" in when and (p.age is None or p.age < when["age_min"]):
            return False
        if "age_max" in when and (p.age is None or p.age > when["age_max"]):
            return False
        if "gender" in when and (p.gender_norm not in when["gender"]):
            return False
        if "role" in when and p.occupation_kind not in when["role"]:
            return False
        if "marital" in when and (p.marital_status or "").strip().lower() not in when["marital"]:
            return False
        if "sleep" in when:
            s = (p.sleep or "").lower()
            if not any(w in s for w in when["sleep"]):
                return False
        if "location_regex" in when and not re.search(when["location_regex"], (p.location or ""), re.I):
            return False
        if "concern" in when:
            have = {c.strip().lower() for c in p.concern_options}
            if not have & {c.lower() for c in when["concern"]}:
                return False
        if "baseline" in when and not self._baseline_ok(when["baseline"], p.baseline):
            return False
        return True

    def _patient_word_leads(self, p: AdaptiveProfile) -> list[dict]:
        """KB indicators the patient / therapist named in their OWN words on the form."""
        text = " . ".join(x for x in [p.concern_text, p.additional_info, p.therapist_context] if x)
        out = []
        if not text.strip():
            return out
        if self.answer_context is not None:
            for n in self.answer_context.expected_indicators(text):
                m = re.search(re.escape(n["matched"]), text, re.I)
                if m and _NEGATION.search(text[max(0, m.start() - 40):m.start()]):
                    continue                                  # "no anxiety", "not angry"
                out.append({"term": n["term"], "matched": n["matched"]})
        # Conditions named in the patient's own words that relate to (but are not) a KB indicator (IVF -> Sterility).
        # Ambiguous reproductive wording is NOT mapped; it is reported by clarification_needed().
        for c in condition_concepts.match(text):
            m = re.search(re.escape(c["cue"]), text, re.I)
            if m and _NEGATION.search(text[max(0, m.start() - 40):m.start()]):
                continue
            if c["relationship"] == "treatment_context":
                for t in c["indicators"]:
                    out.append({"term": t, "matched": c["cue"], "condition_concept": c["concept"],
                                "weight": c.get("weight")})
        # Meaning-based matches for wording that is in no list ("sugar problem" -> Diabetes). Hypothesis leads only.
        sm = semantic_matcher.get_matcher(self.kb, self.indicators)
        if sm is not None:
            have = {normalize_term(o["term"]) for o in out}
            for h in sm.match(text, skip_terms={o["term"] for o in out}):
                if normalize_term(h["term"]) in have:
                    continue
                m = re.search(re.escape(h["matched"].split()[0]), text, re.I)
                if m and _NEGATION.search(text[max(0, m.start() - 40):m.start()]):
                    continue
                out.append({"term": h["term"], "matched": h["matched"], "semantic": h["similarity"],
                            "ambiguous": h["ambiguous"], "competitors": h["competitors"]})
        if self.hypothesis_engine is not None:
            try:
                for f in self.hypothesis_engine.detect_factors(p):
                    for t in f.get("indicators") or []:
                        out.append({"term": t, "matched": None, "factor": f.get("factor"), "why": f.get("reason"),
                                    "weight": f.get("weight")})
            except Exception:  # noqa: BLE001 - leads are optional
                log.exception("risk-factor detection failed")
        seen, uniq = set(), []
        for o in out:
            k = normalize_term(o["term"])
            if k not in seen:
                seen.add(k)
                uniq.append(o)
        return uniq

    @staticmethod
    def clarification_needed(p: AdaptiveProfile) -> list[dict]:
        """Reproductive / life-event wording that is related to, but not interchangeable with, a KB indicator.
        Never mapped to a chakra; surfaced so the therapist can clarify in the patient's own words."""
        text = " . ".join(x for x in [p.concern_text, p.additional_info, p.therapist_context] if x)
        return [{"concept": c["concept"], "wording": c["cue"], "hint": c["clarification_hint"]}
                for c in condition_concepts.match(text)
                if c["relationship"] == "ambiguous_related" or (c["requires_clarification"] and c["relationship"] == "treatment_context")]

    def _group(self, term: str) -> str:
        """One underlying problem = one group (config/correlation_groups.json), as the scoring engine does."""
        rows = self._by_term.get(normalize_term(term)) or []
        cl = self.indicators.correlation_cluster(rows[0].indicator_id) if rows and hasattr(self.indicators, "correlation_cluster") else None
        return cl or f"term:{normalize_term(term)}"

    # ------------------------------------------------------------------ the analysis
    def analyze(self, p: AdaptiveProfile, llm: dict | None = None) -> dict:
        hcfg = self.cfg.get("hypothesis") or {}
        dcfg = self.cfg.get("decision") or {}
        limits = self.cfg.get("limits") or {}
        base, cap = float(hcfg.get("baseline_prior", 0.08)), float(hcfg.get("prior_cap", 0.75))
        appl = self.applicability(p)
        na, excluded = appl["not_applicable_chakras"], appl["excluded_indicators"]
        parts: dict[str, list[dict]] = {c: [] for c in self.chakras}
        fired = []

        primary_terms = condition_concepts.primary_terms() if hcfg.get("primary_concern_priority") else set()

        def add(term, weight, reason, origin, rule_id=None):
            kb = self.kb_term(term)
            if not kb or normalize_term(kb) in excluded:
                return False
            assoc = {c: s for c, s in self.assoc(kb).items() if c not in na}
            if not assoc:
                return False
            n = len(assoc)
            for c, s in assoc.items():
                # w: contribution to the chakra (an indicator shared by n chakras is a lead for each,
                # spread over them); raw: how strongly this indicator itself is suggested (ordering).
                parts[c].append({"w": weight * s / n, "raw": weight * s, "term": kb, "reason": reason, "origin": origin,
                                 "rule": rule_id, "group": self._group(kb),
                                 "primary": origin in ("patient_words", "condition_context", "semantic") and normalize_term(kb) in primary_terms})
            return True

        for rule in self.rules.get("rules") or []:
            if not self._fires(rule.get("when") or {}, p):
                continue
            used = [t for t in rule.get("indicators") or [] if add(t, float(rule.get("weight", 0.15)), rule["reason"],
                                                                  "demographics", rule["id"])]
            if used:
                fired.append({"rule": rule["id"], "reason": rule["reason"], "indicators": used})
        words = self._patient_word_leads(p)
        pw = float(hcfg.get("patient_words_weight", 0.45))
        for lead in words:
            reason = (f"The form / therapist note says \"{lead['matched']}\"" if lead.get("matched")
                      else f"Form / therapist note: {lead.get('why') or 'mentioned'}")
            if lead.get("semantic") is not None:
                sw = float(semantic_matcher._config().get("weight", 0.7)) * pw * (0.5 if lead.get("ambiguous") else 1.0)
                add(lead["term"], sw, f"The patient's wording \"{lead['matched']}\" is close in meaning to \"{lead['term']}\" "
                    f"(similarity {lead['semantic']})" + ("; other readings are possible, ask to clarify" if lead.get("ambiguous") else ""),
                    "semantic")
                continue
            if lead.get("condition_concept"):
                add(lead["term"], float(lead.get("weight") or pw), f"The patient mentions \"{lead['matched']}\" (a related condition)",
                    "condition_context")
                continue
            # an indicator INFERRED from a risk factor carries that factor's configured weight, not the weight of a
            # word the patient actually wrote
            w = min(pw, float(lead["weight"])) if lead.get("factor") and lead.get("weight") is not None else pw
            add(lead["term"], w, reason, "patient_words")
        llm_notes = []
        ai_leads = []
        if llm:
            lw = float(hcfg.get("llm_weight", 0.35))
            form_text = p.free_text()
            for s in llm.get("suspected") or []:
                chakra = s.get("chakra")
                if chakra not in self.chakras or chakra in na:
                    continue
                valid = [self.kb_term(t) for t in s.get("indicators") or []]
                valid = [t for t in valid if t and chakra in self.assoc(t) and normalize_term(t) not in excluded]
                if not valid:
                    # AI reasoning lane lead: the model names a chakra the KB table cannot reach from the form.
                    # Kept (not dropped) when its signs quote the patient's own form words; it gets AI
                    # follow-up questions in the session and is reported with source "ai" if the answers
                    # support it. It never enters the KB hypothesis score.
                    signs = _grounded_form_signs(s.get("signs") or [], form_text)
                    if signs:
                        ai_leads.append({"chakra": chakra, "likelihood": max(0.0, min(1.0, float(s.get("likelihood") or 0.0))),
                                         "reason": (s.get("reason") or "")[:300], "signs": signs, "origin": "ai_form"})
                        llm_notes.append({"chakra": chakra, "kept_as": "ai_lead", "signs": [x["sign"] for x in signs]})
                    else:
                        llm_notes.append({"chakra": chakra, "dropped": "no KB indicator of this chakra was named"
                                          + (" and no sign quotes the patient's form words" if s.get("signs") else "")})
                    continue
                lik = max(0.0, min(1.0, float(s.get("likelihood") or 0.0)))
                for t in valid[:3]:
                    parts[chakra].append({"w": lw * lik / len(valid[:3]) * 1.5, "raw": lw * lik, "term": t,
                                          "reason": "AI analysis: " + (s.get("reason") or "fits the profile")[:180],
                                          "origin": "llm", "rule": None, "group": self._group(t), "primary": False})
        hypotheses = {}
        for c in self.chakras:
            if c in na:
                hypotheses[c] = {"prior": 0.0, "score": 0.0, "evidence_boost": 0.0, "negation": 1.0,
                                 "reasons": [f"Not assessed: {na[c]}"], "origins": [], "terms": []}
                continue
            # Saturating sum: several independent leads raise the hypothesis, but it never reaches the
            # cap quickly, so suspected chakras stay rankable. One term counts once (its best lead).
            best: dict[str, float] = {}
            for item in parts[c]:
                best[item["group"]] = max(best.get(item["group"], 0.0), item["w"])
            total = sum(best.values()) + 0.25 * sum(i["w"] for i in parts[c] if i["w"] < best[i["group"]])
            prior = round(min(cap, base + (cap - base) * (1 - math.exp(-1.2 * total))), 3) if parts[c] else round(base, 3)
            ordered = sorted(parts[c], key=lambda x: -x["raw"])
            terms = list(dict.fromkeys(i["term"] for i in ordered))
            reasons = list(dict.fromkeys(f"{i['reason']} -> {i['term']}" for i in ordered))[:5]
            hypotheses[c] = {"prior": prior, "score": prior, "evidence_boost": 0.0, "negation": 1.0,
                             "reasons": reasons, "origins": sorted({i["origin"] for i in ordered}), "terms": terms,
                             "primary_concern": any(i["primary"] for i in parts[c])}
        thr = float(dcfg.get("suspect_prior_threshold", 0.22))
        # Policy (hypothesis.primary_concern_priority, needs therapist approval): chakras reached through the
        # patient's STATED primary concern are ordered first. This changes ORDER only; scores stay what they are.
        ranked = sorted((c for c in self.chakras if c not in na),
                        key=lambda c: (not hypotheses[c].get("primary_concern", False), -hypotheses[c]["prior"]))
        suspected = [c for c in ranked if hypotheses[c]["prior"] >= thr or hypotheses[c].get("primary_concern")
                     ][: int(limits.get("max_suspected_chakras", 4))]
        if not suspected:
            suspected = [c for c in ranked if hypotheses[c]["terms"]][:2]
        low = [{"chakra": x.get("chakra"), "reason": x.get("reason")} for x in (llm or {}).get("low_relevance") or []
               if x.get("chakra") in self.chakras and x.get("chakra") not in suspected]
        return {
            "profile": p.public(),
            "hypotheses": hypotheses,
            "suspected": [{"chakra": c, "score": hypotheses[c]["prior"], "reasons": hypotheses[c]["reasons"],
                           "origins": hypotheses[c]["origins"], "probe_terms": hypotheses[c]["terms"][:6]}
                          for c in suspected],
            "ranked": [{"chakra": c, "score": hypotheses[c]["prior"]} for c in ranked],
            "not_applicable": [{"chakra": c, "reason": r} for c, r in na.items()],
            "excluded_quadrants": appl["excluded_quadrants"],
            "excluded_indicators": sorted(excluded),
            "rules_fired": fired,
            "patient_word_leads": words,
            "primary_concern_chakras": [c for c in ranked if hypotheses[c].get("primary_concern")],
            "clarification_needed": self.clarification_needed(p),
            "low_relevance": low,
            "llm_used": bool(llm),
            "llm_notes": llm_notes,
            "ai_leads": ai_leads,
            "is_diagnosis": False,
            "label": "Working hypotheses from the demographic form and baseline. They decide which questions "
                     "come first and are confirmed or ruled out by the patient's answers. They are not findings.",
        }

    @staticmethod
    def hypothesis_state(analysis: dict) -> dict:
        """The structure HypothesisEngine.update() reads (priors + reasons)."""
        hyp = {c: {k: v for k, v in h.items() if k in ("prior", "score", "evidence_boost", "negation", "reasons")}
               for c, h in analysis["hypotheses"].items()}
        return {"hypotheses": hyp, "factors": [{"factor": f["rule"], "matched": f["reason"]} for f in analysis["rules_fired"]],
                "suggested_indicators": list(dict.fromkeys(t for s in analysis["suspected"] for t in s["probe_terms"]))}
