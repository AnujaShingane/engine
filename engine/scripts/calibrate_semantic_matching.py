"""Measure semantic matching on tests/data/semantic_paraphrases.json and suggest min_similarity.

  python scripts/calibrate_semantic_matching.py                 # uses the project's BGE-M3 (needs sentence-transformers + model)
  python scripts/calibrate_semantic_matching.py --spacy         # offline stand-in (needs spacy + en_core_web_md)

Prints top-1 / top-3 hit rate over positive paraphrases and false leads on negative sentences for a sweep of thresholds,
then recommends the lowest threshold with zero false leads. Put the result in config/semantic_matching.json -> profiles."""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
from app.core.config import settings
from app.engine import semantic_matcher as sm
from app.knowledge.indicator_repository import IndicatorRepository
from app.knowledge.loader import KnowledgeBase


class SpacyEmbedder(sm.EmbedderLike):
    profile = "spacy_standin"
    def __init__(self):
        import spacy
        self.nlp = spacy.load("en_core_web_md")
    def encode(self, texts):
        out = []
        for t in texts:
            v = np.mean([w.vector for w in self.nlp(t) if w.has_vector and not w.is_stop] or [np.zeros(300)], axis=0)
            out.append(v)
        return np.asarray(out, dtype=np.float32)


def evaluate(embedder, min_sim=None, verbose=False):
    kb = KnowledgeBase().load_directory(settings.kb_path); ind = IndicatorRepository(kb)
    cfg = sm._config()
    if min_sim is not None:
        cfg = {**cfg, "profiles": {embedder.profile: {"min_similarity": min_sim, "margin": 0.03}}}
    m = sm.SemanticMatcher(kb, ind, embedder, cfg)
    data = json.loads((ROOT / "tests/data/semantic_paraphrases.json").read_text("utf-8"))
    kb_terms = {i.term for i in kb.indicators}
    top1 = top3 = 0; misses = []
    for p in data["positives"]:
        assert set(p["expect"]) <= kb_terms, p
        hits = sorted(m.match(p["text"]), key=lambda h: -h["similarity"])
        names = [h["term"] for h in hits]
        top1 += bool(names and names[0] in p["expect"]); top3 += bool(set(names[:3]) & set(p["expect"]))
        if not (set(names[:3]) & set(p["expect"])): misses.append((p["text"], p["expect"], names[:3]))
    false = [(n, [h["term"] for h in m.match(n)]) for n in data["negatives"] if m.match(n)]
    return {"n": len(data["positives"]), "top1": top1, "top3": top3, "misses": misses, "false_leads": false}


if __name__ == "__main__":
    emb = SpacyEmbedder() if "--spacy" in sys.argv else sm.BgeEmbedder()
    best = None
    for t in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        r = evaluate(emb, t)
        print(f"min_similarity={t:.2f}  top1={r['top1']}/{r['n']}  top3={r['top3']}/{r['n']}  false_leads={len(r['false_leads'])}")
        if best is None and not r["false_leads"]: best = t
    print("recommended min_similarity (lowest with zero false leads):", best)
    r = evaluate(emb, best or 0.7)
    for x in r["misses"]: print("  MISS", x)
