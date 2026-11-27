"""KB prose text index for the AI reasoning lane.

The deterministic scorer only reads the structured tables (symptom / emotion / behaviour_to_chakra.json).
The knowledge base also holds prose documents - the per-chakra clinical reasoning references and the
symptom-detection guides - that list signs the tables do not have (for example "Cold extremities" and
"Chronic fatigue" under the Root chakra). This index reads those documents so that:

  * the AI reasoning lane can show them to the local model as "knowledge_base_text", and
  * a chakra the model proposes can be labelled "supported by KB text" when one of its signs matches
    a phrase of that chakra's documents (the citation is verified here, never trusted from the model).

Read-only: no KB file is ever written or normalised in place.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

log = logging.getLogger("anahat.ai_lane.kb_text")

CHAKRAS = ("Root Chakra", "Sacral Chakra", "Solar Plexus Chakra", "Heart Chakra", "Throat Chakra",
           "Third Eye Chakra", "Crown Chakra")
_STOP = {"and", "the", "for", "not", "with", "your", "you", "any", "are", "have", "that", "this", "when", "than",
         "from", "into", "over", "very", "often", "feel", "feels", "feeling", "problems", "problem", "issues",
         "issue", "signs", "sign", "other", "general", "chronic", "lack", "loss", "poor", "low", "high", "pain",
         "mild", "long", "term", "about", "much", "many", "some", "sometimes", "always", "during", "after"}
_META_LABELS = re.compile(r"element|gland|seed|colou?r|location|svara|mantra", re.I)
_SPLIT_PHRASES = re.compile(r"\s*(?:,|;|\s/\s|\(|\))\s*")


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", (text or "").lower().replace("’", "'")))


def _stem(word: str) -> str:
    w = word.lower()
    for suf in ("iness", "ness", "ings", "ing", "edly", "ed", "es", "s", "ly"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def content_words(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z']+", (text or "").lower()) if len(w) >= 3 and w not in _STOP}


class KBTextIndex:
    """{chakra: [{"phrase", "section", "file", "line"}]} from the KB prose documents."""

    def __init__(self, kb_root: str | Path, dirs: list[str] | None = None):
        self.root = Path(kb_root)
        self.dirs = list(dirs or ["rag/chakra_reasoning", "rag/symptom_detection"])
        self.entries: dict[str, list[dict]] = {c: [] for c in CHAKRAS}
        self.files: list[str] = []
        self._load()

    # ------------------------------------------------------------------ loading
    def _load(self):
        for d in self.dirs:
            folder = self.root / d
            if not folder.is_dir():
                continue
            for path in sorted(folder.glob("*.md")):
                if path.name.startswith("_"):
                    continue
                try:
                    self._parse(path)
                    self.files.append(str(path.relative_to(self.root)))
                except Exception:  # noqa: BLE001 - one bad file must not disable the lane
                    log.exception("could not read KB text document %s", path)

    @staticmethod
    def _chakra_in(text: str) -> str | None:
        for c in CHAKRAS:
            if c.lower() in (text or "").lower():
                return c
        return None

    def _parse(self, path: Path):
        text = path.read_text(encoding="utf-8")
        body = text
        file_chakra = None
        m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
        if m:
            fm = m.group(1)
            cm = re.search(r"^chakra:\s*(.+)$", fm, re.M)
            file_chakra = self._chakra_in(cm.group(1)) if cm else None
            body = text[m.end():]
        section, chakra = "", file_chakra
        rel = str(path.relative_to(self.root))
        skip_section = False
        for raw in body.splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                section = line.lstrip("#").strip()
                if file_chakra is None:
                    chakra = self._chakra_in(section) or (None if line.startswith("## ") else chakra)
                # healing / diet / asana / role sections are not signs
                skip_section = bool(re.search(r"healing|dietary|asana|role in|mantra|detection questions|audit", section, re.I))
                continue
            if skip_section or chakra is None:
                continue
            if re.match(r"^(?:AUDIT NOTE|\*\*Known internal note|Detection questions)", line, re.I):
                continue
            label = ""
            lm = re.match(r"^\*\*([^*]+):\*\*\s*(.*)$", line)
            if lm:
                label, line = lm.group(1).strip(), lm.group(2).strip()
                if _META_LABELS.search(label):
                    continue
            elif re.match(r"^(?:Primary symptoms|Deficiency|Excess|Patterns?|Signs?)\s*:", line, re.I):
                label, line = (part.strip() for part in line.split(":", 1))
            if re.search(r"\bquestions?\b", label, re.I) or '"' in line or "?" in line:
                continue                                   # detection-question scripts are not signs
            where = f"{section}{' / ' + label if label else ''}".strip(" /")
            for phrase in _SPLIT_PHRASES.split(line):
                phrase = phrase.strip(" .*-–—")
                if len(phrase) < 3 or len(phrase.split()) > 9 or "|" in phrase:
                    continue
                self.entries[chakra].append({"phrase": phrase, "section": where, "file": rel,
                                             "words": content_words(phrase)})

    # ------------------------------------------------------------------ views
    def excerpts(self, max_chars: int = 3500, chakras=None) -> dict[str, list[str]]:
        """Compact per-chakra phrase lists for the model prompt (signs only, no healing advice)."""
        out: dict[str, list[str]] = {}
        budget = max_chars
        for c in chakras or CHAKRAS:
            seen, phrases = set(), []
            for e in self.entries.get(c, []):
                key = _norm(e["phrase"])
                if key in seen or re.search(r"\b(?:lam|vam|ram|yam|ham|om|aum|sa|re|ga|ma|pa|dha|ni)\b$", key):
                    continue
                seen.add(key)
                phrases.append(e["phrase"])
            text = "; ".join(phrases)
            if len(text) > budget // max(1, len(chakras or CHAKRAS)):
                text = text[: budget // max(1, len(chakras or CHAKRAS))].rsplit(";", 1)[0]
            out[c] = [p.strip() for p in text.split(";") if p.strip()]
        return out

    def verify_citation(self, chakra: str, citation: str) -> dict | None:
        """The model's 'kb_text_support' line must really exist in that chakra's documents."""
        key = _norm(citation)
        if len(key) < 3:
            return None
        for e in self.entries.get(chakra, []):
            pk = _norm(e["phrase"])
            if key == pk or (len(key) >= 6 and (key in pk or pk in key)):
                return {"phrase": e["phrase"], "section": e["section"], "file": e["file"], "how": "cited"}
        return None

    def support(self, chakra: str, signs: list[str], synonyms: dict | None = None) -> list[dict]:
        """KB text phrases of this chakra that share a content word with one of the signs (or a synonym)."""
        out, seen = [], set()
        for sign in signs or []:
            variants = [sign]
            low = (sign or "").lower()
            for k, alts in (synonyms or {}).items():
                if k.startswith("_"):
                    continue
                if re.search(r"\b" + re.escape(k.lower()) + r"\b", low):
                    variants.extend(alts)
            words = set()
            for v in variants:
                words |= content_words(v)
            if not words:
                continue
            for e in self.entries.get(chakra, []):
                if e["phrase"] in seen or not e["words"]:
                    continue
                shared = words & e["words"]
                # one shared generic word ('blood' in 'blood sugar') is not support: the KB phrase must be
                # covered, or at least two of its content words must match
                if shared and (len(shared) >= 2 or len(shared) == len(e["words"])):
                    seen.add(e["phrase"])
                    out.append({"phrase": e["phrase"], "section": e["section"], "file": e["file"],
                                "how": f"sign '{sign}' ~ '{', '.join(sorted(shared))}'"})
        return out
