"""Vocabulary-coverage audit of the canonical KB (read-only).

Usage (from the project root):  python scripts/audit_vocabulary_coverage.py [--json]

Reports: KB terms with no vocabulary entry, vocabulary keys that reach no KB term (orphans), cue words shared by
several terms, and multi-word cues that cannot be reduced to word stems (they are matched as whole phrases)."""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import settings  # noqa: E402
from app.engine.grounding import is_phrase_cue  # noqa: E402
from app.knowledge.indicator_repository import IndicatorRepository, normalize_term  # noqa: E402
from app.knowledge.loader import KnowledgeBase  # noqa: E402


def audit() -> dict:
    kb = KnowledgeBase().load_directory(settings.kb_path)
    IndicatorRepository(kb)
    vocab = {normalize_term(k): v for k, v in json.loads((ROOT / "config/indicator_vocabulary.json").read_text("utf-8")).items()
             if not k.startswith("_")}
    terms: dict[str, dict] = {}
    for i in kb.indicators:
        t = terms.setdefault(normalize_term(i.term), {"term": i.term, "domains": set(), "chakras": set()})
        t["domains"].add(i.domain)
        t["chakras"].add(i.chakra)
    owners = collections.defaultdict(set)
    for k, cues in vocab.items():
        for c in cues:
            owners[normalize_term(c)].add(k)
    return {
        "kb_terms": len(terms),
        "terms_without_vocabulary": sorted(t["term"] for k, t in terms.items() if k not in vocab),
        "orphan_vocabulary_keys": sorted(k for k in vocab if k not in terms),
        "cues_shared_by_several_terms": {c: sorted(o) for c, o in owners.items() if len(o) > 1},
        "phrase_only_cues": sorted(f"{k}: {c}" for k, cues in vocab.items() for c in cues if is_phrase_cue(c)),
    }


if __name__ == "__main__":
    rep = audit()
    if "--json" in sys.argv:
        print(json.dumps(rep, indent=1))
    else:
        for k, v in rep.items():
            print(f"{k}: {len(v) if hasattr(v, '__len__') and not isinstance(v, str) else v}")
            if isinstance(v, (list, dict)) and v and k != "terms_without_vocabulary":
                for x in (v.items() if isinstance(v, dict) else v):
                    print("   ", x)
