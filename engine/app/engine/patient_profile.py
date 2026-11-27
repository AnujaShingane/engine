"""Patient Context Analyzer: demographic form -> patient profile -> applicability + wording.

What this module is allowed to do (KB assessment_engine_design_v3 "demographics" rules):
  * personalise question WORDING (a student is asked about school, not "work")
  * decide whether a quadrant APPLIES at all (Profession for a 7-year-old does not)
  * give the hypothesis engine the patient's OWN stated concerns, sleep pattern and notes

What it must never do: use age, gender or city as a chakra/quadrant scoring signal.
Those fields are parsed for applicability and wording only.

The intake arrives as the plain-text summary the session screen already builds
("Age: 14", "Occupation: Student", "MAIN CONCERNS: ...", "SLEEP PATTERN: ...", "PATIENT FORM NOTES: ...",
"THERAPIST CONTEXT: ..."), so no API or frontend change is needed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_FIELDS = {
    "age": re.compile(r"^\s*age\s*:\s*(.+)$", re.I),
    "gender": re.compile(r"^\s*gender\s*:\s*(.+)$", re.I),
    "occupation": re.compile(r"^\s*occupation\s*:\s*(.+)$", re.I),
    "marital_status": re.compile(r"^\s*marital status\s*:\s*(.+)$", re.I),
    "city": re.compile(r"^\s*city\s*:\s*(.+)$", re.I),
    "concerns": re.compile(r"^\s*main concerns?\s*:\s*(.+)$", re.I),
    "sleep": re.compile(r"^\s*sleep pattern\s*:\s*(.+)$", re.I),
    "notes": re.compile(r"^\s*patient form notes?\s*:\s*(.+)$", re.I),
    "therapist_context": re.compile(r"^\s*therapist context\s*:\s*(.+)$", re.I),
}

_STUDENT = re.compile(r"\b(student|school|college|class|grade|standard|pupil|undergrad|graduate student)\b", re.I)
_RETIRED = re.compile(r"\b(retired|retiree|pensioner|senior citizen)\b", re.I)
_HOMEMAKER = re.compile(r"\b(home ?maker|housewife|house ?husband|stay[- ]at[- ]home)\b", re.I)
_UNEMPLOYED = re.compile(r"\b(unemployed|between jobs|not working|jobless)\b", re.I)


@dataclass
class PatientProfile:
    age: int | None = None
    gender: str | None = None            # stored for the therapist only; NEVER used for scoring or priors
    occupation: str | None = None
    marital_status: str | None = None
    city: str | None = None
    concerns: list[str] = field(default_factory=list)
    sleep: str | None = None
    notes: str | None = None
    therapist_context: str | None = None
    life_stage: str = "unknown"          # child | adolescent | adult | older_adult | unknown
    role: str = "unknown"                # student | retired | homemaker | unemployed | working | unknown
    sources: list[str] = field(default_factory=list)

    def stated_text(self) -> str:
        """Only what the patient/therapist actually wrote - the sole input to risk-factor analysis."""
        return " . ".join(x for x in [", ".join(self.concerns), self.notes, self.therapist_context] if x)

    def as_dict(self) -> dict:
        return {"age": self.age, "life_stage": self.life_stage, "role": self.role, "occupation": self.occupation,
                "concerns": list(self.concerns), "sleep": self.sleep, "has_notes": bool(self.notes),
                "has_therapist_context": bool(self.therapist_context)}


def parse_intake(current_issue: str | None) -> PatientProfile:
    p = PatientProfile()
    raw: dict[str, str] = {}
    for line in (current_issue or "").splitlines():
        for key, rx in _FIELDS.items():
            m = rx.match(line)
            if m and key not in raw:
                raw[key] = m.group(1).strip()
    m = re.search(r"\d{1,3}", raw.get("age", ""))
    p.age = int(m.group(0)) if m and 0 < int(m.group(0)) < 120 else None
    p.gender = raw.get("gender")
    p.occupation = raw.get("occupation")
    p.marital_status = raw.get("marital_status")
    p.city = raw.get("city")
    p.concerns = [c.strip() for c in re.split(r"[,;]", raw.get("concerns", "")) if c.strip()]
    p.sleep = raw.get("sleep")
    p.notes = raw.get("notes")
    p.therapist_context = raw.get("therapist_context")
    p.sources = sorted(raw)
    if p.age is not None:
        p.life_stage = ("child" if p.age < 12 else "adolescent" if p.age < 18 else
                        "older_adult" if p.age >= 60 else "adult")
    occ = p.occupation or ""
    ctx_text = f"{occ} {p.notes or ''} {p.therapist_context or ''}"
    if _RETIRED.search(ctx_text) or (p.age and p.age >= 65 and not occ):
        p.role = "retired"
    elif p.life_stage in ("child", "adolescent") or _STUDENT.search(occ):
        p.role = "student"
    elif _HOMEMAKER.search(occ):
        p.role = "homemaker"
    elif _UNEMPLOYED.search(occ):
        p.role = "unemployed"
    elif occ:
        p.role = "working"
    return p


# ---------------------------------------------------------------- applicability
def quadrant_applicable(profile: PatientProfile | None, quadrant: str) -> tuple[bool, str | None]:
    """A quadrant is removed only when it cannot meaningfully apply (spec: not all 9 are mandatory)."""
    if profile is None:
        return True, None
    if quadrant == "Profession" and profile.life_stage == "child":
        return False, "Profession does not apply to a young child; school life is covered in Lifestyle and Personal Interests."
    return True, None


# ---------------------------------------------------------------- wording
_STUDENT_SWAPS = [
    (r"\bwork (?:or|and/or|and) stud(?:y|ies)\b", "studies"), (r"\bstud(?:y|ies) (?:or|and/or|and) work\b", "studies"),
    (r"\bwork-life balance\b", "study-life balance"), (r"\bwork/school\b", "school"),
    (r"\bwork and/or school\b", "school"), (r"\bwork or school\b", "school"),
    (r"\bat work\b", "at school"), (r"\bworkplace\b", "school"), (r"\bcolleagues?\b", "classmates"),
    (r"\bco-?workers?\b", "classmates"), (r"\bboss(?:es)?\b", "teacher"), (r"\bmanager\b", "teacher"),
    (r"\boffice\b", "school"), (r"\bcareers?\b", "studies"), (r"\bjobs?\b", "studies"),
    (r"\bprofession\b", "studies"), (r"\bwork life\b", "school life"),
    (r"\bwhen work gets\b", "when studies get"), (r"\bwork gets\b", "studies get"),
    (r"\byour work\b", "your studies"), (r"\bthe work\b", "the studies"), (r"\bwork\b", "studies"),
]
_RETIRED_SWAPS = [
    (r"\bAre you satisfied with your career\b", "How do you feel about your daily responsibilities and sense of purpose"),
    (r"\bwork-life balance\b", "balance in your day"), (r"\bat work\b", "in your daily routine"),
    (r"\bworkplace\b", "daily routine"), (r"\bcolleagues?\b", "people around you"), (r"\bboss(?:es)?\b", "people you answer to"),
    (r"\bcareers?\b", "daily responsibilities"), (r"\bjobs?\b", "daily responsibilities"), (r"\bwork\b", "daily responsibilities"),
]
_HOMEMAKER_SWAPS = [
    (r"\bat work\b", "at home"), (r"\bworkplace\b", "home"), (r"\bcolleagues?\b", "people you deal with daily"),
    (r"\bboss(?:es)?\b", "people you answer to"), (r"\bcareers?\b", "daily responsibilities"),
]


def adapt_question(text: str, profile: PatientProfile | None, quadrant: str | None = None) -> str:
    """Personalise the WORDING of a KB question for the patient (allowed use of demographics).
    The KB question's meaning and id are untouched; only role words are swapped. Nothing is added."""
    if not text or profile is None or quadrant not in (None, "Profession"):
        # role-word swaps only make sense for work/study questions; other quadrants keep the KB text
        if quadrant not in (None, "Profession"):
            return text
    swaps = {"student": _STUDENT_SWAPS, "retired": _RETIRED_SWAPS, "homemaker": _HOMEMAKER_SWAPS}.get(
        getattr(profile, "role", None) or "")
    if not swaps:
        return text
    out = text
    for pattern, repl in swaps:
        def sub(m, repl=repl):
            s = m.group(0)
            return repl[0].upper() + repl[1:] if s[:1].isupper() else repl
        out = re.sub(pattern, sub, out, flags=re.I)
    return out
