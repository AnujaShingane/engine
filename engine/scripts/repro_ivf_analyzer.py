"""Phase-3 reproduction: run the real DemographicAnalyzer on the three IVF inputs with full tracing."""
import json, sys, os, re
os.chdir(os.environ.get("ANAHAT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ".")
from app.core.config import settings
from app.knowledge.loader import KnowledgeBase
from app.knowledge.indicator_repository import IndicatorRepository
from app.engine.answer_context import AnswerContext
from app.engine.hypothesis_engine import HypothesisEngine
from app.engine.demographic_analyzer import DemographicAnalyzer, build_profile, _load_json

kb = KnowledgeBase().load_directory(settings.kb_path)
ind = IndicatorRepository(kb)
ac = AnswerContext(kb, ind)
he = HypothesisEngine(kb, ind)
rules = _load_json(settings.demographic_rules_path, {})
cfg = _load_json(settings.adaptive_config_path, {})
an = DemographicAnalyzer(kb, ind, ac, he, rules=rules, cfg=cfg)

INPUTS = {
    "A": "I cannot conceive, infertility, very stressed",
    "B": "I am going through IVF and feel anxious and tired",
    "C": "I feel anxious and tired",
}
verbose = "-q" not in sys.argv
out = {}
for k, text in INPUTS.items():
    p = build_profile(({"other_concern": text} if os.environ.get("BARE") else {"other_concern": text, "age": 34, "gender": "female"}), stages=rules.get("life_stages"))
    res = an.analyze(p)
    leads = res["patient_word_leads"]
    ranked = [(r["chakra"], r["score"]) for r in res["ranked"]]
    out[k] = {"text": text, "leads": leads, "ranked": ranked,
              "rules_fired": [r["rule"] for r in res["rules_fired"]],
              "suspected": [(s["chakra"], s["score"], s["probe_terms"]) for s in res["suspected"]]}
    if verbose:
        print(f"\n=== {k}: {text!r}")
        print(" raw concept matches (AnswerContext.expected_indicators):",
              [(n["term"], n["matched"]) for n in ac.expected_indicators(text)])
        print(" patient_word_leads:", [(l["term"], l.get("matched")) for l in leads])
        print(" rules fired (age34/F):", out[k]["rules_fired"])
        for c, h in res["hypotheses"].items():
            if h["terms"]: print(f"   {c:20s} prior={h['prior']:.3f} terms={h['terms']}")
        print(" ranked:", ranked)
        print(" suspected:", [(s[0], s[1]) for s in out[k]["suspected"]])
json.dump(out, open(os.environ.get("OUT", "/tmp/repro.json"), "w"), indent=1, default=str)
