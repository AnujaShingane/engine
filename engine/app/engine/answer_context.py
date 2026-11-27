"""Question context + patient response = evidence.

A bare "Yes" carries no descriptive words, so word-level extraction throws it away. But the QUESTION
named the indicator ("Do you feel anxious?"), so a short affirmation is evidence of exactly that
indicator, and a short denial is evidence that it is absent.

Strict rules (so this never invents anything):
  * only POLAR questions (do/are/have/can ...?) and only SHORT answers ("Yes", "No, not really",
    "Yes, a lot", "Sometimes");
  * the indicator must be named by the question itself (KB term or its approved cue words);
  * a question naming SEVERAL different indicators ("diabetes, thyroid or heart?") can only be
    denied, never affirmed: "Yes" cannot say which one, so the therapist is told to ask which;
  * the evidence quote is the patient's own word ("Yes"), the question is stored beside it, and the
    result goes through the same candidate / grounding / status pipeline as every other finding.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from app.knowledge.indicator_repository import normalize_term

_VOCAB = Path(__file__).resolve().parents[2] / "config" / "indicator_vocabulary.json"
_POLAR = re.compile(r"^\s*(?:do|does|did|are|is|am|have|has|had|can|could|would|will|were|was|should|"
                    r"would you say|is it|are you|do you)\b", re.I)
_UNSURE = re.compile(r"^\W*(?:i\s+(?:do\s*n[o']?t|dont)\s+know|not\s+sure|no\s+idea|can'?t\s+say|cannot\s+say|maybe|perhaps|"
                     r"i'?m\s+not\s+sure|idk|depends|it\s+depends)\b", re.I)
_AFFIRM = re.compile(r"^\s*(?:yes|yeah|yep|yup|yea|sure|definitely|absolutely|of course|certainly|i do|i am|i have|"
                     r"it does|i did|very much|quite a bit|a lot|always|often|sometimes|usually|mostly|at times|"
                     r"now and then|occasionally|i think so|kind of|a little|a bit|somewhat)\b", re.I)
_DENY = re.compile(r"^\s*(?:no|nope|nah|not really|never|not at all|i do not|i don'?t|i dont|i'?m not|i am not|"
                   r"i haven'?t|i have not|i did not|i didn'?t|not much|rarely|hardly|none|nothing like that)\b", re.I)
_SUFFIX = r"(?:s|es|ed|ing|ness|ly|y|ious|iety)?"
_STOP = {"and", "the", "for", "not", "with", "your", "you", "any", "are", "have", "that", "this", "when", "than"}


def _alts(term: str) -> list[list[str]]:
    """'Loneliness / Social Isolation' -> [['loneliness'], ['social', 'isolation']]"""
    out = []
    for alt in re.split(r"\s*/\s*|\s+or\s+", term or ""):
        words = [w for w in re.findall(r"[a-z]+", alt.lower()) if len(w) >= 3 and w not in _STOP]
        if words:
            out.append(words)
    return out


def _pattern(words: list[str]) -> re.Pattern:
    return re.compile(r"\b" + r"\W+(?:\w+\W+){0,2}?".join(w + _SUFFIX if len(w) > 3 else w for w in words) + r"\b", re.I)


class AnswerContext:
    def __init__(self, kb, indicators):
        self.kb, self.indicators = kb, indicators
        try:
            vocab = json.loads(_VOCAB.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            vocab = {}
        self._terms: dict[str, dict] = {}
        for ind in indicators.all():
            key = normalize_term(ind.term)
            e = self._terms.setdefault(key, {"term": ind.term, "domain": ind.domain, "ids": [], "patterns": []})
            # a term that exists as both an emotion and a symptom (Anxiety) is read as the emotion
            if {e["domain"], ind.domain} >= {"emotion", "symptom"}:
                e["domain"] = "emotion"
            if ind.indicator_id not in e["ids"]:
                e["ids"].append(ind.indicator_id)
        for key, e in self._terms.items():
            pats = [_pattern(w) for w in _alts(e["term"])]
            for cue in vocab.get(key, []):
                w = [x for x in re.findall(r"[a-z]+", str(cue).lower()) if len(x) >= 3 and x not in _STOP]
                raw = re.findall(r"[a-z]+", str(cue).lower())
                if len(raw) >= 2 and len(w) < 2:
                    # "low bp" / "no friends": the meaning is the whole phrase. Dropping the short word left the
                    # bare generic word ("low", "friends"), which matched unrelated statements.
                    pats.append(re.compile(r"\b" + r"\W+".join(raw) + r"\b", re.I))
                elif w:
                    pats.append(_pattern(w))
            e["patterns"] = pats
            # whole-phrase cue patterns for the keyword backstop ("go to my room", not just "room")
            phrases = [e["term"], *re.split(r"\s*/\s*", e["term"]), *[str(c) for c in vocab.get(key, [])]]
            e["phrases"] = []
            for ph in dict.fromkeys(p.strip().lower() for p in phrases if p and len(p.strip()) >= 4):
                words = re.findall(r"[a-z']+", ph)
                if not words:
                    continue
                body = r"\s+".join(re.escape(w) for w in words)
                # a single word may inflect (irritated, worrying); a phrase must match as written
                tail = r"\w{0,4}" if len(words) == 1 else r"(?:s|es)?"
                e["phrases"].append(re.compile(r"\b" + body + tail + r"\b", re.I))

    # ------------------------------------------------------------------ the answer
    @staticmethod
    def answer_form(text: str) -> str:
        """'yes' | 'no' | 'other'. Only SHORT answers count (longer ones go to normal extraction)."""
        t = " ".join((text or "").split())
        if not t or len(re.findall(r"[A-Za-z']+", t)) > 9:
            return "other"
        if _UNSURE.match(t):
            return "other"                       # "I don't know" is neither a yes nor a no
        if _DENY.match(t):
            return "no"
        if _AFFIRM.match(t):
            return "yes"
        return "other"

    @staticmethod
    def is_bare_yes_no(text: str) -> bool:
        """'Yes', 'No', 'Yes, a lot', 'Not really' - a reply that carries nothing beyond yes / no."""
        t = " ".join((text or "").split())
        return bool(t) and len(re.findall(r"[A-Za-z']+", t)) <= 4 and AnswerContext.answer_form(t) in {"yes", "no"}

    @staticmethod
    def leading_form(text: str) -> str:
        """Yes / No at the START of a longer reply ('Yes, especially before exams ...')."""
        t = " ".join((text or "").split())
        first = re.split(r"[,.;:!?\-]|\bbut\b", t, maxsplit=1)[0]
        return AnswerContext.answer_form(first) if first.strip() else "other"

    @staticmethod
    def is_polar(question: str) -> bool:
        q = " ".join((question or "").split())
        return bool(q) and q.rstrip().endswith("?") and bool(_POLAR.match(q))

    # ------------------------------------------------------------------ what the question names
    def earliest_mention(self, term: str, text: str) -> tuple[int, str] | None:
        """(position, matched words) of the EARLIEST place `text` names this KB term (term words or an
        approved cue), over all of the term's patterns. expected_indicators() reports the first pattern
        that matches anywhere, which is not necessarily the earliest mention."""
        e = self._terms.get(normalize_term(term))
        if not e or not text:
            return None
        best = None
        for p in e["patterns"]:
            m = p.search(text)
            if m and (best is None or m.start() < best[0]):
                best = (m.start(), m.group(0))
        return best

    def expected_indicators(self, question: str) -> list[dict]:
        q = " ".join((question or "").split())
        out = []
        for key, e in self._terms.items():
            m = next((m for p in e["patterns"] for m in [p.search(q)] if m), None)
            if m:
                out.append({"term": e["term"], "domain": e["domain"], "ids": list(e["ids"]), "matched": m.group(0),
                            "in_list": self._in_list(q, m)})
        return out

    @staticmethod
    def _in_list(q: str, m) -> bool:
        """The indicator is one item of an enumeration ("allergies to food, medication, or ...")."""
        after, before = q[m.end():m.end() + 22], q[max(0, m.start() - 14):m.start()]
        return bool(re.match(r"\W{0,3}(?:,|or\b|and\b)", after) or re.search(r"(?:such as|like|,|\bor)\s*$", before, re.I))

    def _problems(self, named: list[dict]) -> int:
        """Distinct underlying problems named (Loneliness + Feeling Isolated = one)."""
        keys = set()
        for n in named:
            cluster = next((c for c in (self.indicators.correlation_cluster(i) for i in n["ids"]) if c), None)
            keys.add(cluster or normalize_term(n["term"]))
        return len(keys)

    # ------------------------------------------------------------------ the evidence
    def _target_entries(self, targets) -> list[dict]:
        out = []
        for t in targets or []:
            e = self._terms.get(normalize_term(t))
            if e:
                out.append({"term": e["term"], "domain": e["domain"], "ids": list(e["ids"]), "matched": e["term"],
                            "in_list": False})
        return out

    def concepts_for(self, question: str, answer: str, targets: list[str] | None = None,
                     forced_form: str | None = None) -> dict:
        """{'concepts': [...], 'note': ...}. Concepts use the extraction schema so they flow through
        the normal pipeline; the quote is the patient's own reply and the question is kept as context.

        `targets`: the KB indicator(s) an adaptive question was written to check. Then the question's
        keyword IS the indicator: a Yes / No (also at the start of a longer reply) maps to it directly,
        even when the wording is not a classic polar question."""
        named_targets = self._target_entries(targets)
        form = self.answer_form(answer)
        bare = form != "other"
        if named_targets and form == "other":
            form = self.leading_form(answer)
        if named_targets and not bare and forced_form in ("yes", "no"):
            # semantic verdict on a longer reply wins over its first word
            # ("Sometimes I stay up late, but I generally sleep well" = no; "I generally feel energetic" = no)
            form = forced_form
        info = {"form": form, "concepts": [], "named": [], "note": None}
        if form == "other" or (not named_targets and not self.is_polar(question)):
            return info
        if named_targets:
            info["named"] = [n["term"] for n in named_targets]
            quote = " ".join(answer.split())
            m = re.match(r"^\W*([A-Za-z' ]+?)(?=[,.;:!?]|$)", quote)
            quote = (m.group(1).strip() if m and form in {"yes", "no"} else quote) or quote
            if len(quote.split()) > 12:
                quote = " ".join(quote.split()[:12])
            a_low = " ".join(answer.split()).lower()
            freq = ("sometimes" if re.match(r"^\W*(sometimes|at times|now and then|occasionally|a little|a bit|somewhat)", a_low)
                    else "often" if re.match(r"^\W*(often|usually|mostly|always|a lot|very much|quite a bit)", a_low)
                    or re.match(r"^\W*yes\W+(a lot|very much|always|often|definitely)", a_low) else None)
            for n in named_targets:
                if n["domain"] not in {"symptom", "emotion", "behaviour"}:
                    continue
                info["concepts"].append({
                    "concept": n["term"], "evidence_quote": quote, "domain": n["domain"],
                    "polarity": "positive" if form == "yes" else "negative",
                    "currentness": "current", "certainty": "certain" if form == "yes" else "probable",
                    "frequency": freq if form == "yes" else None,
                    "context": f"answered the question: {' '.join(question.split())[:160]}"})
            return info
        named = self.expected_indicators(question)
        info["named"] = [n["term"] for n in named]
        if not named:
            return info
        quote = " ".join(answer.split())
        a_low = quote.lower()
        freq = ("sometimes" if re.match(r"^\W*(sometimes|at times|now and then|occasionally|a little|a bit|somewhat)", a_low)
                else "often" if re.match(r"^\W*(often|usually|mostly|always|a lot|very much|quite a bit)", a_low) else None)
        if form == "yes" and (self._problems(named) > 1 or (len(named) == 1 and named[0]["in_list"])):
            info["note"] = ("The patient said Yes to a question that names several things ("
                            + ", ".join(info["named"]) + "). Ask which one applies; nothing was recorded.")
            return info
        for n in named:
            if n["domain"] not in {"symptom", "emotion", "behaviour"}:
                continue
            info["concepts"].append({
                "concept": n["term"], "evidence_quote": quote, "domain": n["domain"],
                "polarity": "positive" if form == "yes" else "negative",
                "currentness": "current", "certainty": "certain" if form == "yes" else "probable",
                "frequency": freq if form == "yes" else None,
                "context": f"answered the question: {' '.join(question.split())[:160]}"})
        return info


    # ------------------------------------------------------------------ negated model findings
    _NEGATOR = re.compile(r"\b(?:no|not|never|nor|without|don'?t|do not|doesn'?t|does not|didn'?t|did not|haven'?t|"
                          r"have not|hasn'?t|has not|hadn'?t|isn'?t|is not|aren'?t|are not|wasn'?t|weren'?t|"
                          r"hardly|rarely|seldom|none)\b", re.I)
    # negation that DESCRIBES a problem ("I can't sleep", "I don't talk to anyone", "can't stop worrying")
    _NEG_PROBLEM = re.compile(r"\b(?:can'?t|cannot|couldn'?t|could not|unable to|not able to|no matter|not only|"
                              r"nothing (?:helps|works))\b|\b(?:don'?t|do not|didn'?t|did not|never|not|no longer)\s+"
                              r"(?:\w+\s+)?(?:stop|sleep|eat|enjoy|feel (?:good|well|like|rested|fresh)|have (?:the )?energy|"
                              r"have anyone|get (?:enough|much|any)|care|want|trust|talk|speak|share|express|say|open|"
                              r"know (?:what|how)|understand|listen|go out|meet|leave)\b", re.I)
    _DEFICIT = re.compile(r"\b(lack|low|loss|lost|absence|deficit|unable|inability|difficulty|trouble|poor|cannot|"
                          r"withdraw|avoid|silence|not\b)", re.I)

    def quote_negated(self, text: str, quote: str | None, concept: str = "") -> bool:
        """True when the patient's words DENY the finding: the quote sits in a negated clause
        ("No, I don't usually push myself when I'm tired" -> not fatigue / overworking)."""
        if not quote or not text:
            return False
        t = " ".join(text.replace("’", "'").split())
        q = " ".join(quote.replace("’", "'").split())
        i = t.lower().find(q.lower())
        if i < 0:
            return False
        start = max(t.rfind(ch, 0, i) for ch in ".!?;\n") + 1
        clause = re.split(r"[,:]|\b(?:but|although|though|however|yet|except|whereas|just)\b", t[start:i], flags=re.I)[-1]
        if self._DEFICIT.search(concept or "") or self._WELL.search(q):
            return False                 # "lack of focus" / "not sleeping well": the negation IS the problem
        if not self._NEGATOR.search(clause) or self._NEG_PROBLEM.search(" ".join((clause + " " + q).split())):
            return False
        return True

    def not_a_symptom(self, term: str, quote: str | None, text: str, rules: dict) -> str | None:
        """An everyday cause that is not the indicator ('I stay up late playing games' is not insomnia)."""
        r = rules.get(normalize_term(term)) if rules else None
        if not r:
            return None
        low = " ".join((text or "").lower().replace("’", "'").split())
        if any(re.search(r"\b" + re.escape(u), low) for u in r.get("unless") or []):
            return None
        scope = " ".join((quote or "").lower().split())
        sentence = next((s for s in re.split(r"(?<=[.!?;])\s+", low) if scope and scope in s), low)
        return next((w for w in r.get("when") or [] if re.search(r"\b" + re.escape(w), sentence)), None)

    def phrase_concepts(self, text: str, table: dict) -> list[dict]:
        """Indicators named in plain words from a curated table ({KB term: [phrases]}): e.g. 'breathlessness'
        -> Shortness of Breath, 'fibroid' -> Uterus. Same negation / past-only / wellbeing rules as below."""
        out, seen = [], set()
        for sentence in re.split(r"(?<=[.!?;])\s+|\n+", text or ""):
            if not sentence.strip() or self._HIST.search(sentence):
                continue
            for term, phrases in (table or {}).items():
                if term.startswith("_") or term in seen:
                    continue
                m = next((m for ph in phrases for m in [re.search(r"\b" + re.escape(ph) + r"\b", sentence, re.I)] if m), None)
                if not m:
                    continue
                clause = re.split(r"[,;:]|\b(?:and|but|so|because|when|while|then)\b", sentence[:m.start()], flags=re.I)[-1]
                if self._NEG_BEFORE.search(clause):
                    continue
                e = self._terms.get(normalize_term(term))
                if not e:
                    continue
                seen.add(term)
                out.append({"concept": e["term"], "evidence_quote": m.group(0), "domain": e["domain"],
                            "polarity": "positive", "currentness": "current", "certainty": "probable",
                            "context": "keyword in the patient's words"})
        return out

    # ------------------------------------------------------------------ keyword backstop
    _NEG_BEFORE = re.compile(r"\b(?:no|not|never|without|don'?t|doesn'?t|didn'?t|isn'?t|aren'?t|wasn'?t|hardly|rarely|"
                             r"no longer|free of|stopped being)\W+(?:\w+\W+){0,3}$", re.I)
    _WELL = re.compile(r"\b(energetic|fresh|rested|calm|relaxed|fine|good|great|well|happy|healthy|peaceful)\b", re.I)
    _HIST = re.compile(r"\b(used to|in the past|years ago|as a child|no longer|not anymore|any more)\b", re.I)

    def keyword_concepts(self, text: str, domains=("emotion", "behaviour")) -> list[dict]:
        """KB terms (and their approved everyday cues) that appear in the patient's OWN words.
        Negated mentions, past-only mentions and wellbeing statements are skipped. The quote is the
        exact matched span, so the normal quote check still applies."""
        out, seen = [], set()
        for sentence in re.split(r"(?<=[.!?;])\s+|\n+", text or ""):
            if not sentence.strip() or self._HIST.search(sentence):
                continue
            for key, e in self._terms.items():
                if e["domain"] not in domains or key in seen:
                    continue
                m = next((m for p in e.get("phrases", []) for m in [p.search(sentence)] if m), None)
                if not m:
                    continue
                clause = re.split(r"[,;:]|\b(?:and|but|so|because|when|while|then)\b", sentence[:m.start()], flags=re.I)[-1]
                if self._NEG_BEFORE.search(clause):
                    continue
                window = sentence[max(0, m.start() - 30): m.end() + 30]
                if self._WELL.search(window) and not re.search(r"\b(not|never|n't)\b", window, re.I):
                    continue
                seen.add(key)
                out.append({"concept": e["term"], "evidence_quote": m.group(0), "domain": e["domain"],
                            "polarity": "positive", "currentness": "current", "certainty": "probable",
                            "context": "keyword in the patient's words"})
        return out
