"""Try the AI reasoning lane on a transcript with the REAL local model (Ollama must be running).

    python scripts/try_ai_reasoning_lane.py                       # built-in case study 20 (Pooja)
    python scripts/try_ai_reasoning_lane.py my_transcript.json    # [{"q": "...", "a": "..."}, ...]

Prints what the model proposed, what the grounding kept / dropped and why, and the KB text support. Nothing
is written except the findings log configured in config/llm_reasoning.json (session id "try-script").
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import settings  # noqa: E402
from app.engine.demographic_analyzer import _load_json  # noqa: E402
from app.engine.llm_reasoning import AIReasoningLane  # noqa: E402
from app.knowledge.indicator_repository import IndicatorRepository  # noqa: E402
from app.knowledge.loader import KnowledgeBase  # noqa: E402
from app.llm.adaptive_llm import AdaptiveLLM  # noqa: E402

POOJA = [
    {"q": "How have dizziness and fatigue been affecting your days lately, and what has felt hardest for you?",
     "a": "I sometimes skip meals when I'm busy with college and dance rehearsals. This leaves me feeling tired and dizzy, "
          "especially when I stand up. I don't feel very anxious generally."},
    {"q": "When you feel dizzy, what else is usually happening for you?",
     "a": "Usually I feel dizzy when I stand up after sitting for a while. I also feel tired, and my hands are often cold. "
          "Sometimes it happens when I've been busy with dance practice and haven't eaten properly."},
    {"q": "Tell me about the treatment you are receiving now.",
     "a": "I'm not currently receiving any specific treatment. I know I have low blood pressure because of the symptoms I'm experiencing."},
    {"q": "How regular are your meals?",
     "a": "My meals are fairly irregular. I sometimes skip meals or eat late because of college and dance rehearsals, and I snack whenever I get time."},
    {"q": "When you think about food and your body, what feels closest to what you are going through?",
     "a": "I don't have any particular concerns about food or my body. I sometimes miss meals because I'm busy, not because I'm trying to lose weight."},
]


def main():
    turns = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")) if len(sys.argv) > 1 else POOJA
    kb_root = Path(settings.kb_path) if Path(settings.kb_path).is_absolute() else ROOT / settings.kb_path
    kb = KnowledgeBase().load_directory(str(kb_root))
    lane = AIReasoningLane(kb, IndicatorRepository(kb), _load_json(settings.llm_reasoning_config_path, {}), kb_root)
    ctx = SimpleNamespace(
        responses=[SimpleNamespace(response_id=f"R{i}", question_id=f"Q{i}", raw_text=t["a"]) for i, t in enumerate(turns)],
        patient_state={"question_text_by_id": {f"Q{i}": t["q"] for i, t in enumerate(turns)}},
        audit=lambda *a, **k: None)
    llm = AdaptiveLLM()
    print(f"model: {llm.model} at {settings.local_llm_url}")
    out = lane.run(ctx, llm, stage="end", profile_view={"age": 22, "occupation": "Student, dancer"},
                   kb_findings=[{"chakra": "Solar Plexus Chakra", "indicators": ["Fatigue", "Chills", "Blood Pressure, Low"]}])
    if not out:
        print("the lane returned nothing (model down, disabled, or an invalid reply) - the KB result would stand alone")
        return
    print(f"\nran in {out['seconds']}s; {out['sentences_read']} patient sentences read\n")
    for c in out["chakras"]:
        print(f"{c['chakra']:22} {c['status']:12} {c['direction']:10} conf {c['confidence']:.2f}  severity {c['intensity']}")
        print(f"   reason: {c['reason']}")
        for s in c["signs"]:
            print(f"   + {s['sign']!r:28} \"{s['quote']}\"  [{s['via']}]")
        for r in c["rejected_signs"]:
            print(f"   - {r.get('sign')!r:28} dropped: {r['why']}")
        print("   KB text support:", ", ".join(f"{s['phrase']} ({s['file'].split('/')[-1]})" for s in c["kb_text_support"]) or "none")
    for d in out["dropped"]:
        print(f"{d['chakra']:22} DROPPED      {d['why']}")
    for n in out["not_indicated"]:
        print(f"{n['chakra']:22} not indicated: {n['reason']}")
    lane.log_findings("try-script", out, None)


if __name__ == "__main__":
    main()
