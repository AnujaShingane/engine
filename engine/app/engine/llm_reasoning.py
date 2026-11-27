"""AI reasoning lane: the local model proposes chakras, the engine grounds and labels them.

Why it exists
  The deterministic KB lane can only name a chakra that the structured tables map an indicator to.
  For "dizzy when I stand up, tired, cold hands, I skip meals" the tables say Solar Plexus (Fatigue,
  Chills, Low BP) and nothing for Root, although the KB's own prose documents list "Cold extremities"
  and "Chronic fatigue" under Root and a therapist would read the case as Root + Solar Plexus. This
  lane lets the model say so - from its own chakra knowledge and the KB text - and reports it as a
  SECOND, labelled source instead of silently dropping it.

What it never does
  * It never changes, re-scores or removes a KB result (additive only).
  * It never reports a chakra the patient's own words do not support: every quote the model gives is
    verified against the transcript, denials are dropped, and an imbalance needs at least two
    different patient sentences (one sentence = minor sign).
  * It never decides severity on its own: severity comes from what the patient said (intensity words)
    or stays at the configured default.
  * It never sends patient words to a remote provider: it uses the adaptive local-LLM client.

Output per chakra: {chakra, source: "ai", status: imbalanced | minor_sign, direction, confidence, reason,
signs: [{sign, quote, sentence_index, life_area, via}], kb_text_support: [...], intensity, intensity_basis}.
"""
from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from app.engine.intensity import infer_intensity
from app.engine.kb_text_index import KBTextIndex, CHAKRAS

log = logging.getLogger("anahat.ai_lane")

_DENIAL_START = re.compile(r"^\W*(?:no|nope|not really|never|not at all|i do not|i don'?t|i dont|i'?m not|i am not|"
                           r"i haven'?t|i have not|i didn'?t|not much|rarely|hardly|none|neither|nothing like that)\b", re.I)
_NEGATOR = re.compile(r"\b(?:no|not|never|nor|without|don'?t|do not|doesn'?t|does not|didn'?t|did not|haven'?t|"
                      r"have not|hasn'?t|has not|isn'?t|is not|aren'?t|are not|rarely|hardly|seldom)\b", re.I)
_NEG_PROBLEM = re.compile(r"\b(?:can'?t|cannot|couldn'?t|unable to|not able to|don'?t (?:eat|sleep|have (?:the )?energy|feel (?:well|good|rested))|"
                          r"no energy|not eat(?:ing)? (?:on time|properly|well)|haven'?t eaten|not eaten)\b", re.I)
_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    t = (text or "").lower().replace("’", "'").replace("‘", "'")
    return " ".join(re.findall(r"[a-z0-9']+", t))


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?;])\s+|\n+", text or "")
    return [p.strip() for p in parts if p and p.strip()]


def _overlap(a: str, b: str) -> float:
    wa, wb = set(_norm(a).split()), set(_norm(b).split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa)


class AIReasoningLane:
    def __init__(self, kb, indicators, cfg: dict, kb_root: str | Path, answer_context=None, engine_root: str | Path | None = None):
        self.kb, self.indicators = kb, indicators
        self.cfg = cfg or {}
        self.answer_context = answer_context
        self.engine_root = Path(engine_root) if engine_root else Path(__file__).resolve().parents[2]
        dirs = ((self.cfg.get("kb_text_docs") or {}).get("dirs")) or None
        try:
            self.text = KBTextIndex(kb_root, dirs)
        except Exception:  # noqa: BLE001 - the lane still works without KB text support
            log.exception("KB text index unavailable")
            self.text = None
        self.chakras = [c for c in getattr(kb, "chakra_names", CHAKRAS)]

    # ------------------------------------------------------------------ config views
    @property
    def enabled(self) -> bool:
        return bool(self.cfg.get("enabled", True))

    def _g(self, key, default):
        return (self.cfg.get("grounding") or {}).get(key, default)

    @property
    def result_cfg(self) -> dict:
        return self.cfg.get("result") or {}

    @property
    def synonyms(self) -> dict:
        return {k: v for k, v in (self.cfg.get("sign_synonyms") or {}).items() if not k.startswith("_")}

    # ------------------------------------------------------------------ transcript
    @staticmethod
    def transcript(ctx) -> list[dict]:
        """Ordered {q, a, question_id, kind} from the patient's recorded answers (never the form)."""
        st = (ctx.patient_state or {}).get("adaptive") or {}
        by_text = (ctx.patient_state or {}).get("question_text_by_id") or {}
        by_resp = {}
        for q in (st.get("questions") or {}).values():
            if q.get("response_id"):
                by_resp[q["response_id"]] = q
        out = []
        for r in ctx.responses:
            rid = getattr(r, "response_id", None) if not isinstance(r, dict) else r.get("response_id")
            qid = getattr(r, "question_id", None) if not isinstance(r, dict) else r.get("question_id")
            text = getattr(r, "raw_text", None) if not isinstance(r, dict) else r.get("raw_text")
            if not text or not str(text).strip():
                continue
            q = by_resp.get(rid) or {}
            kind = q.get("purpose") or ("clarify" if str(qid or "").startswith("CL-") else "answer")
            qtext = q.get("text") or by_text.get(qid) or ""
            out.append({"q": " ".join(str(qtext).split())[:300], "a": " ".join(str(text).split())[:1200],
                        "question_id": qid, "kind": kind, "ai_sign": q.get("ai_sign")})
        return out

    @staticmethod
    def _answer_sentences(transcript: list[dict]) -> list[dict]:
        out = []
        for i, turn in enumerate(transcript):
            if turn.get("kind") == "intensity":
                continue                                 # "Moderate" is an answer about strength, not a sign
            for s in _sentences(turn["a"]):
                out.append({"text": s, "norm": _norm(s), "turn": i, "question": turn.get("q", "")})
        return out

    # ------------------------------------------------------------------ the model call
    def _context(self, ctx, profile_view: dict | None, transcript: list[dict], kb_findings: list[dict]) -> dict:
        max_chars = int(self.cfg.get("transcript_max_chars", 6000))
        turns, used = [], 0
        for t in transcript:
            if t.get("kind") == "intensity":
                continue
            item = {"q": t["q"], "a": t["a"]}
            used += len(t["q"]) + len(t["a"])
            if used > max_chars:
                break
            turns.append(item)
        kb_text = self.text.excerpts(int(self.cfg.get("kb_text_max_chars", 3500))) if self.text else {}
        return {"patient": profile_view or {},
                "transcript": turns,
                "kb_table_findings": kb_findings,
                "knowledge_base_text": kb_text,
                "life_areas": list(getattr(self.kb, "quadrant_names", []) or [])}

    def run(self, ctx, llm, *, stage: str, profile_view: dict | None = None, kb_findings: list[dict] | None = None,
            ai_confirmations: list[dict] | None = None) -> dict | None:
        """One reasoning pass. Returns the grounded lane result or None (model down / disabled / nothing said)."""
        if not self.enabled or llm is None or not getattr(llm, "available", lambda: False)():
            return None
        transcript = self.transcript(ctx)
        if not any(t.get("kind") != "intensity" for t in transcript):
            return None
        try:
            from app.llm.reasoning_prompts import ChakraReasoning, build_reasoning_messages
            messages = build_reasoning_messages(self._context(ctx, profile_view, transcript, kb_findings or []))
            t0 = time.monotonic()
            out = llm.complete(messages, ChakraReasoning, timeout=float(self.cfg.get("timeout_seconds", 60)),
                               temperature=float(self.cfg.get("temperature", 0.0)))
            raw = out.model_dump()
            elapsed = round(time.monotonic() - t0, 2)
        except Exception as exc:  # noqa: BLE001 - the KB lane never depends on the model
            log.warning("ai_lane.skipped stage=%s error=%s", stage, type(exc).__name__)
            return None
        result = self.ground(raw, transcript, ai_confirmations or [])
        result.update({"stage": stage, "model": getattr(llm, "model", None), "seconds": elapsed,
                       "ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        ctx.audit("AI_REASONING_LANE", stage=stage, chakras=[(c["chakra"], c["status"]) for c in result["chakras"]],
                  dropped=[d["chakra"] for d in result["dropped"]])
        return result

    # ------------------------------------------------------------------ grounding
    def _find_quote(self, quote: str, sentences: list[dict]) -> dict | None:
        q = _norm(quote)
        if len(q) < 4:
            return None
        min_overlap = float(self._g("quote_match_min_overlap", 0.8))
        best, best_score = None, 0.0
        for i, s in enumerate(sentences):
            if q == s["norm"] or (len(q) >= 8 and q in s["norm"]):
                return {"index": i, "sentence": s, "how": "verbatim"}
            if len(q.split()) >= 3:
                sc = _overlap(quote, s["text"])
                if sc >= min_overlap and sc > best_score:
                    best, best_score = {"index": i, "sentence": s, "how": f"overlap {sc:.2f}"}, sc
        if best:
            return best
        # a quote that spans two sentences of one answer
        for i, s in enumerate(sentences):
            nxt = sentences[i + 1] if i + 1 < len(sentences) and sentences[i + 1]["turn"] == s["turn"] else None
            if nxt and len(q) >= 12 and q in (s["norm"] + " " + nxt["norm"]):
                return {"index": i, "sentence": s, "how": "verbatim (two sentences)"}
        return None

    def _denied(self, sentence: str, quote: str, sign: str) -> bool:
        if _DENIAL_START.search(sentence):
            # "No, I don't have that" / "Neither describes me" - the whole sentence is a denial
            if not _NEG_PROBLEM.search(sentence):
                return True
        if self.answer_context is not None:
            try:
                return bool(self.answer_context.quote_negated(sentence, quote, sign))
            except Exception:  # noqa: BLE001
                pass
        clause = re.split(r"[,:;]|\b(?:but|although|though|however|yet)\b", sentence[: max(0, sentence.lower().find(quote.lower()))], flags=re.I)[-1]
        return bool(_NEGATOR.search(clause)) and not _NEG_PROBLEM.search(clause + " " + quote)

    def ground(self, raw: dict, transcript: list[dict], ai_confirmations: list[dict]) -> dict:
        sentences = self._answer_sentences(transcript)
        min_signs = int(self._g("min_signs_for_imbalance", 2))
        max_signs = int(self._g("max_signs_per_chakra", 6))
        min_conf = float(self._g("min_confidence", 0.3))
        chakras, dropped = [], []
        confirmed_yes = {}
        for c in ai_confirmations or []:
            if (c.get("verdict") or "").lower() == "yes" and c.get("chakra"):
                confirmed_yes.setdefault(c["chakra"], []).append(c)
        for item in raw.get("chakras") or []:
            chakra = item.get("chakra")
            if chakra not in self.chakras:
                continue
            signs, used_sentences, rejected = [], set(), []
            for s in item.get("signs") or []:
                quote, name = (s.get("patient_quote") or "").strip(), (s.get("sign") or "").strip()
                if not quote:
                    rejected.append({"sign": name, "why": "no quote"})
                    continue
                hit = self._find_quote(quote, sentences)
                if not hit:
                    rejected.append({"sign": name, "quote": quote[:120], "why": "quote not found in the patient's words"})
                    continue
                sent = hit["sentence"]
                if self._denied(sent["text"], quote, name):
                    rejected.append({"sign": name, "quote": quote[:120], "why": "the patient denies it in that sentence"})
                    continue
                if hit["index"] in used_sentences:
                    rejected.append({"sign": name, "quote": quote[:120], "why": "same sentence as another sign (counted once)"})
                    continue
                used_sentences.add(hit["index"])
                signs.append({"sign": name or quote[:40], "quote": sent["text"][:300], "sentence_index": hit["index"],
                              "turn": sent["turn"], "life_area": s.get("life_area"), "via": hit["how"]})
                if len(signs) >= max_signs:
                    break
            # a Yes to an AI follow-up question about this chakra's sign is one more sign
            for c in confirmed_yes.get(chakra, []):
                if any(_norm(c.get("sign", "")) == _norm(x["sign"]) for x in signs):
                    continue
                signs.append({"sign": c.get("sign"), "quote": (c.get("answer") or "Yes")[:300], "sentence_index": None,
                              "turn": None, "life_area": c.get("quadrant"), "via": "follow-up question: yes"})
            conf = float(item.get("confidence") or 0.0)
            if not signs or conf < min_conf:
                dropped.append({"chakra": chakra, "why": ("no grounded sign" if not signs else f"confidence {conf:.2f} below {min_conf}"),
                                "rejected_signs": rejected, "reason": (item.get("reason") or "")[:200]})
                continue
            status = "imbalanced" if len(signs) >= min_signs else "minor_sign"
            support = []
            if self.text is not None:
                for cite in item.get("kb_text_support") or []:
                    v = self.text.verify_citation(chakra, cite)
                    if v and v["phrase"] not in {x["phrase"] for x in support}:
                        support.append(v)
                for v in self.text.support(chakra, [x["sign"] for x in signs], self.synonyms):
                    if v["phrase"] not in {x["phrase"] for x in support}:
                        support.append(v)
            intensity, basis = self._intensity(item, signs, sentences)
            chakras.append({"chakra": chakra, "source": "ai", "status": status, "direction": item.get("direction") or "Unclear",
                            "confidence": round(conf, 2), "reason": (item.get("reason") or "")[:500], "signs": signs,
                            "rejected_signs": rejected, "kb_text_support": support[:6], "kb_text_supported": bool(support),
                            "intensity": intensity, "intensity_basis": basis})
        chakras.sort(key=lambda c: (c["status"] != "imbalanced", -len(c["signs"]), -c["confidence"]))
        return {"chakras": chakras, "dropped": dropped,
                "not_indicated": [{"chakra": n.get("chakra"), "reason": (n.get("reason") or "")[:200]}
                                  for n in raw.get("not_indicated") or [] if n.get("chakra") in self.chakras],
                "notes": (raw.get("notes") or None), "sentences_read": len(sentences)}

    def _intensity(self, item: dict, signs: list[dict], sentences: list[dict]) -> tuple[str, list[str]]:
        """Severity comes from the patient's words: a stated strength / frequency in a quoted sentence.
        Otherwise the configured default. The model's own label is never used directly."""
        default = self.result_cfg.get("severity_default", "Mild")
        candidates = []
        iq = (item.get("intensity_quote") or "").strip()
        if iq and self._find_quote(iq, sentences):
            candidates.append(iq)
        candidates += [s["quote"] for s in signs if s.get("quote")]
        best, basis = None, []
        order = {"Mild": 0, "Moderate": 1, "Severe": 2}
        for text in candidates:
            inf = infer_intensity(text, text, None)
            if inf.found and (best is None or order.get(inf.label, 0) > order.get(best, 0)):
                best, basis = inf.label, list(inf.basis)[:3]
        return (best or default), (basis if best else ["no strength stated by the patient; default used"])

    # ------------------------------------------------------------------ merging into the report
    def merge_into_cards(self, cards: list[dict], lane: dict | None, kb_imbalanced: set[str]) -> dict:
        """Additive: KB cards keep their status; AI-only imbalances become labelled cards ranked after the
        KB ones; single signs are listed as minor signals. Returns the summary of what was added."""
        added, both, minor = [], [], []
        if not lane:
            return {"ai_imbalanced": added, "kb_and_ai": both, "ai_minor": minor}
        by = {c["chakra"]: c for c in cards}
        rcfg = self.result_cfg
        next_rank = max([c.get("rank") or 0 for c in cards] + [0])
        for item in sorted(lane.get("chakras") or [], key=lambda c: (c["status"] != "imbalanced", -c["confidence"])):
            card = by.get(item["chakra"])
            if card is None:
                continue
            view = {k: item[k] for k in ("status", "direction", "confidence", "reason", "signs", "rejected_signs",
                                        "kb_text_support", "kb_text_supported", "intensity", "intensity_basis")}
            if item["chakra"] in kb_imbalanced:
                card["source"] = "kb+ai"
                card["sources"] = ["kb", "ai"]
                card["ai_reasoning"] = {**view, "agrees_with_kb": True}
                both.append(item["chakra"])
                continue
            if item["status"] == "imbalanced":
                next_rank += 1
                card.update({
                    "source": "ai", "sources": ["ai"],
                    "status": rcfg.get("status_code", "IMBALANCED_AI"), "status_code": "AI_REASONING",
                    "status_label": rcfg.get("status_label", "Imbalanced — AI reasoning (not in KB table)"),
                    "assessment_status": "ai_detected",
                    "severity_band": item["intensity"], "severity": item["intensity"],
                    "direction_label": f"{item['direction']} (AI)" if item["direction"] != "Unclear" else "Direction unclear (AI)",
                    "rank": next_rank if rcfg.get("rank_after_kb", True) else card.get("rank"),
                    "ai_confidence": item["confidence"],
                    # the card's headline number: for an AI-only chakra it is the model's confidence (the KB evidence
                    # score stays in scores.overall and is 0 by definition - nothing in the table matched)
                    "overall_score": item["confidence"],
                    "ai_reasoning": {**view, "agrees_with_kb": False},
                })
                card["reasons"] = [*(card.get("reasons") or []),
                                   "AI reasoning (not in the KB table): " + (item["reason"] or "indicated by the patient's words")]
                card["reason"] = "; ".join(card["reasons"])
                for s in item["signs"]:
                    card.setdefault("trace", []).append({
                        "evidence_id": None, "quote": s["quote"], "term": f"{s['sign']} (AI)", "domain": "ai_reasoning",
                        "counted": True, "contribution": 0.0, "evidence_status": "AI_SIGN",
                        "note": "AI reasoning lane: grounded in the patient's words; not a KB indicator"})
                    card.setdefault("evidence", []).append(card["trace"][-1])
                added.append(item["chakra"])
            else:
                card["source"] = card.get("source") or "ai_minor"
                card["ai_reasoning"] = {**view, "agrees_with_kb": False}
                card.setdefault("minor_signals", []).extend(
                    {"term": f"{s['sign']} (AI)", "quote": s["quote"], "source": "ai"} for s in item["signs"])
                if card.get("status_label") in ("Balanced", "Not assessed properly") or card.get("status") == "BALANCED":
                    card["reasons"] = [*(card.get("reasons") or []), f"AI reasoning: one sign only ({item['signs'][0]['sign']}) — minor sign, not an imbalance."]
                    card["reason"] = "; ".join(card["reasons"])
                minor.append(item["chakra"])
        return {"ai_imbalanced": added, "kb_and_ai": both, "ai_minor": minor}

    # ------------------------------------------------------------------ KB owner's log
    def log_findings(self, session_id: str, lane: dict | None, merged: dict | None):
        path = (self.cfg.get("findings_log") or {}).get("path")
        if not path or not lane:
            return
        try:
            p = Path(path)
            if not p.is_absolute():
                p = self.engine_root / p
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as f:
                for c in lane.get("chakras") or []:
                    f.write(json.dumps({
                        "at": lane.get("ran_at"), "session": session_id, "model": lane.get("model"), "stage": lane.get("stage"),
                        "chakra": c["chakra"], "status": c["status"], "direction": c["direction"], "confidence": c["confidence"],
                        "signs": [s["sign"] for s in c["signs"]], "quotes": [s["quote"][:160] for s in c["signs"]],
                        "kb_text_support": [s["phrase"] for s in c["kb_text_support"]],
                        "kb_agrees": c["chakra"] in ((merged or {}).get("kb_and_ai") or []),
                    }, ensure_ascii=False) + "\n")
        except OSError:
            log.warning("could not write the AI findings log at %s", path)
