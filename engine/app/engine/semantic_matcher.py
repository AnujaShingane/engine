"""General semantic matching of patient wording to canonical KB indicators.

Problem solved: the demographic step matched only words that appear in a hand-written list, so "sugar problem" was
missed for Diabetes unless somebody typed that exact phrase. This module matches by MEANING for every KB indicator
(symptoms, emotions, behaviours) with the project's own embedding model (BGE-M3 by default).

Rules that keep it safe and explainable:
* It embeds only the indicator's identity: KB term sub-forms + everyday vocabulary cues. Never the chakra
  interpretation text (the index builder documents that embedding it makes emotions retrieve diseases).
* It never invents a chakra. A hit is a KB indicator; the chakra link comes from that indicator's KB association.
* A semantic hit is a HYPOTHESIS lead only (lower weight than words the patient wrote, never evidence, never confirmed).
* Close competitors with different chakras are reported as ambiguous and down-weighted, not silently resolved.
* If the embedding model is unavailable the layer switches itself off and the lexical path works as before.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

log = logging.getLogger("anahat.semantic")
_CFG_PATH = Path(__file__).resolve().parents[2] / "config" / "semantic_matching.json"

# words that carry no condition meaning; removed before embedding a clause
_FILLER = set("""i im i'm ive i've me my mine we our you your he she they it its is am are was were be been being have has had
having do does did get gets got getting feel feels felt feeling a an the and or but of to in on at for with from by as that this
these those very really so too quite just also always often sometimes lately recently now currently since ago year years month
months week weeks day days going through suffering suffer suffered suffers struggling struggle dealing deal facing diagnosed
diagnosis told doctor says said think thinks cannot cant can't can will would should could kind sort bit lot lots some any
many much more most still keep keeps kept no not never without dont don't doesnt doesn't isnt isn't arent aren't hardly none""".split())
_SPLIT = re.compile(r"[.,;:!?\n()]|\band\b|\bbut\b|\balso\b|\bbecause\b|\bwhile\b|\bthen\b", re.I)

Encoder = Callable[[Sequence[str]], np.ndarray]


class _State:
    enabled: bool | None = None          # None = follow config
    embedder: "EmbedderLike | None" = None
    matchers: dict = {}


class EmbedderLike:
    profile = "default"

    def encode(self, texts: Sequence[str]) -> np.ndarray:           # pragma: no cover - interface
        raise NotImplementedError


class BgeEmbedder(EmbedderLike):
    """The project's embedding model (settings.embedding_model, BGE-M3), loaded once."""
    profile = "default"

    def __init__(self):
        from app.retrieval.embeddings import BGE_M3_Embedder
        self._m = BGE_M3_Embedder()

    def encode(self, texts):
        return np.asarray(self._m.encode_documents(list(texts)), dtype=np.float32)


def configure(*, enabled: bool | None = None, embedder: EmbedderLike | None = None) -> None:
    """Override the config switch / embedder (tests, offline use). configure() with no args resets to config."""
    _State.enabled, _State.embedder, _State.matchers = enabled, embedder, {}


def _config() -> dict:
    try:
        return json.loads(_CFG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def is_enabled() -> bool:
    return bool(_config().get("enabled", False)) if _State.enabled is None else _State.enabled


def content_phrases(text: str, max_words: int = 8) -> list[str]:
    """Candidate phrases: each clause reduced to its content words, plus its content bigrams/trigrams."""
    out: list[str] = []
    for clause in _SPLIT.split(text or ""):
        toks = [t for t in re.findall(r"[a-z]+(?:'[a-z]+)?", clause.lower()) if t not in _FILLER and len(t) > 1]
        if not toks:
            continue
        out.append(" ".join(toks[:max_words]))
        for n in (2, 3):
            out += [" ".join(toks[i:i + n]) for i in range(0, max(0, len(toks) - n + 1))] if len(toks) > n else []
    seen, uniq = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def _term_docs(term: str, cues: list[str]) -> list[str]:
    forms = [f.strip() for f in re.split(r"\s*/\s*|:\s*|,\s*", term) if f.strip()]
    docs = [term.lower()] + [f.lower() for f in forms] + [c.lower() for c in cues]
    return list(dict.fromkeys(d for d in docs if len(d) > 2))


class SemanticMatcher:
    def __init__(self, kb, indicators, embedder: EmbedderLike, cfg: dict | None = None):
        from app.knowledge.indicator_repository import normalize_term
        cfg = cfg or _config()
        prof = (cfg.get("profiles") or {}).get(getattr(embedder, "profile", "default")) or (cfg.get("profiles") or {}).get("default") or {}
        self.min_sim = float(prof.get("min_similarity", 0.55))
        self.margin = float(prof.get("margin", cfg.get("margin", 0.03)))
        self.top_k = int(cfg.get("top_k", 3))
        self.embedder = embedder
        try:
            vocab = {normalize_term(k): v for k, v in json.loads(
                (Path(__file__).resolve().parents[2] / "config" / "indicator_vocabulary.json").read_text("utf-8")).items()
                if not k.startswith("_")}
        except (OSError, ValueError):
            vocab = {}
        self.terms: list[str] = []
        self.chakras: dict[str, frozenset] = {}
        self.domain: dict[str, str] = {}
        docs, owner = [], []
        for ind in indicators.all():
            if ind.term in self.chakras and ind.chakra:
                self.chakras[ind.term] = self.chakras[ind.term] | {ind.chakra}
                continue
            self.chakras[ind.term] = frozenset([ind.chakra]) if ind.chakra else frozenset()
            self.domain[ind.term] = ind.domain
            self.terms.append(ind.term)
            for d in _term_docs(ind.term, vocab.get(normalize_term(ind.term), [])):
                docs.append(d)
                owner.append(len(self.terms) - 1)
        self._docs, self._owner = docs, np.asarray(owner)
        self._D = self._norm(embedder.encode(docs))

    @staticmethod
    def _norm(m):
        m = np.asarray(m, dtype=np.float32)
        n = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(n == 0, 1, n)

    def match(self, text: str, skip_terms: set[str] | None = None) -> list[dict]:
        """[{term, similarity, matched, ambiguous, competitors}] best phrase per KB term above the threshold."""
        phrases = content_phrases(text)
        if not phrases:
            return []
        Q = self._norm(self.embedder.encode(phrases))
        S = Q @ self._D.T                                            # phrases x docs
        best: dict[int, tuple[float, int, int]] = {}
        for t in range(len(self.terms)):
            cols = np.where(self._owner == t)[0]
            sub = S[:, cols]
            qi, ci = np.unravel_index(int(np.argmax(sub)), sub.shape)
            best[t] = (float(sub[qi, ci]), int(qi), int(cols[ci]))
        hits = []
        for q in range(len(phrases)):                                # per phrase: its strongest term(s)
            ranked = sorted(((float(S[q, self._owner == t].max()), t) for t in range(len(self.terms))), reverse=True)[: self.top_k + 1]
            top_s, top_t = ranked[0]
            if top_s < self.min_sim:
                continue
            group = [(s, t) for s, t in ranked if s >= top_s - self.margin and s >= self.min_sim]
            rivals = [t for s, t in group[1:] if self.chakras[self.terms[t]] != self.chakras[self.terms[top_t]]]
            for s, t in group:
                if t != top_t and self.chakras[self.terms[t]] == self.chakras[self.terms[top_t]]:
                    continue                                          # same chakra(s): not a real competitor
                hits.append({"term": self.terms[t], "similarity": round(s, 3), "matched": phrases[q],
                             "ambiguous": bool(rivals), "competitors": [self.terms[r] for r in rivals if r != t]})
        out: dict[str, dict] = {}
        for h in sorted(hits, key=lambda x: -x["similarity"]):
            if h["term"] not in out and h["term"] not in (skip_terms or set()):
                out[h["term"]] = h
        return list(out.values())


def get_matcher(kb, indicators) -> SemanticMatcher | None:
    """Shared matcher, or None when the layer is off or the embedding model cannot be loaded."""
    if not is_enabled():
        return None
    key = id(kb)
    if key not in _State.matchers:
        try:
            _State.matchers[key] = SemanticMatcher(kb, indicators, _State.embedder or BgeEmbedder())
        except Exception as exc:                                       # model missing / offline: degrade, never crash
            log.warning("semantic matching disabled: %s", exc)
            _State.matchers[key] = None
    return _State.matchers[key]
