"""Small JSON-only LLM client for the adaptive assessment (demographic analysis + question wording).

Privacy: it uses ONLY the providers allowed to receive patient words for question generation
(settings.dynamic_question_providers, local Ollama by default - e.g. `mistral:latest`). Google /
OpenAI-routed providers are never used here. Every reply is parsed into a Pydantic model and is
then validated again by the caller against the KB; any failure raises and the caller falls back
to deterministic rules / templates, so the assessment never depends on the model being up.
"""
from __future__ import annotations

import logging
import time
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.core.config import settings as default_settings
from app.llm.json_utils import _candidate_json_text, _loads_object

log = logging.getLogger("anahat.adaptive.llm")
T = TypeVar("T", bound=BaseModel)


class AdaptiveLLMError(RuntimeError):
    pass


class AdaptiveLLM:
    def __init__(self, cfg=None, client: Any | None = None):
        self.cfg = cfg or default_settings
        self.client = client or httpx.Client()
        names = []
        for raw in (self.cfg.dynamic_question_providers or "local").split(","):
            n = raw.strip().lower()
            n = "local" if n == "ollama" else n
            if n in {"local", "mistral"} and n not in names:
                names.append(n)
        self.providers = names or ["local"]
        self._down_until = 0.0              # simple circuit breaker: skip the model for a while after a failure

    @property
    def model(self) -> str:
        return self.cfg.dynamic_question_model or self.cfg.local_llm_model

    def available(self) -> bool:
        return bool(getattr(self.cfg, "adaptive_llm_enabled", True)) and time.monotonic() >= self._down_until

    def complete(self, messages: list[dict], schema: type[T], *, timeout: float, temperature: float | None = None) -> T:
        if not self.available():
            raise AdaptiveLLMError("adaptive LLM disabled or cooling down")
        temp = self.cfg.adaptive_llm_temperature if temperature is None else temperature
        errors = []
        for name in self.providers:
            try:
                raw = self._local(messages, schema, timeout, temp) if name == "local" else \
                    self._mistral(messages, schema, timeout, temp)
                data = _loads_object(_candidate_json_text(raw))
                return schema.model_validate(data)
            except (httpx.HTTPError, ValidationError, ValueError, KeyError, TypeError) as exc:
                errors.append(f"{name}:{type(exc).__name__}")
                log.warning("adaptive_llm.failed provider=%s error=%s", name, type(exc).__name__)
            except Exception as exc:  # noqa: BLE001 - never break the assessment
                errors.append(f"{name}:{type(exc).__name__}")
                log.warning("adaptive_llm.failed provider=%s error=%s", name, type(exc).__name__)
        self._down_until = time.monotonic() + 60.0
        raise AdaptiveLLMError("all adaptive LLM providers failed: " + ",".join(errors))

    def _local(self, messages, schema, timeout, temperature) -> str:
        payload = {"model": self.model, "messages": messages, "format": schema.model_json_schema(), "stream": False,
                   "keep_alive": self.cfg.local_llm_keep_alive, "options": {"temperature": temperature}}
        r = self.client.post(f"{self.cfg.local_llm_url.rstrip('/')}/api/chat", json=payload, timeout=timeout)
        r.raise_for_status()
        body = r.json()
        if body.get("error"):
            raise ValueError("local model error")
        return (body.get("message") or {}).get("content") or ""

    def _mistral(self, messages, schema, timeout, temperature) -> str:
        if not (self.cfg.mistral_api_key and self.cfg.mistral_model):
            raise ValueError("mistral not configured")
        r = self.client.post(
            f"{self.cfg.mistral_base_url.rstrip('/')}/chat/completions", timeout=timeout,
            headers={"Authorization": f"Bearer {self.cfg.mistral_api_key}"},
            json={"model": self.cfg.mistral_model, "temperature": temperature, "messages": messages,
                  "response_format": {"type": "json_object"}})
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        return content
