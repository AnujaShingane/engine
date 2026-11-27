"""OpenAI Responses API provider for ANAHAT structured LLM tasks."""
from __future__ import annotations

import time
from typing import Any, Callable

from openai import (
    APIConnectionError,
    APIResponseValidationError,
    APIStatusError,
    APITimeoutError,
    ContentFilterFinishReasonError,
    LengthFinishReasonError,
    OpenAI,
)
from pydantic import BaseModel, ValidationError

from app.core.exceptions import (
    LLMConfigurationError,
    LLMInvalidResponseError,
    LLMProviderError,
    LLMProviderExhaustedError,
    LLMTemporaryError,
)
from app.llm.base import LLMProvider
from app.llm.prompts import (
    EXTRACTION_SYSTEM_PROMPT,
    VALIDATION_SYSTEM_PROMPT,
    build_extraction_prompt,
    build_validation_prompt,
)
from app.llm.retry import (
    backoff_delay,
    can_wait,
    classify_status,
    deadline_scope,
    remaining_seconds,
    request_timeout,
)
from app.llm.schemas import CandidateValidation, SemanticExtraction
from app.llm.json_utils import validate_extraction


class OpenAIProvider(LLMProvider):
    provider_name = "openai"

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str | None = "gpt-6-luna",
        request_timeout: float = 90.0,
        total_timeout: float = 180.0,
        max_retries: int = 1,
        backoff_base: float = 0.5,
        backoff_max: float = 8.0,
        sleep: Callable[[float], None] = time.sleep,
        client: Any | None = None,
    ):
        if not api_key:
            raise LLMConfigurationError(
                "OPENAI_API_KEY is not configured",
                category="configuration",
                provider=self.provider_name,
            )
        if not model or not model.strip():
            raise LLMConfigurationError(
                "OpenAI model is not configured",
                category="configuration",
                provider=self.provider_name,
            )

        self.model = model.strip()
        self.request_timeout = request_timeout
        self.total_timeout = total_timeout
        self.max_retries = max(0, int(max_retries))
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self.sleep = sleep
        self.client = client or OpenAI(api_key=api_key, max_retries=0)

    def extract_semantics(self, text: str, *, context: dict | None = None) -> SemanticExtraction:
        result = self._structured_response(
            system=EXTRACTION_SYSTEM_PROMPT,
            user=build_extraction_prompt(text, context),
            schema=SemanticExtraction,
        )
        return validate_extraction(result)

    def validate_candidates(
        self, text: str, concept: dict, candidates: list[dict]
    ) -> CandidateValidation:
        result = self._structured_response(
            system=VALIDATION_SYSTEM_PROMPT,
            user=build_validation_prompt(text, concept, candidates),
            schema=CandidateValidation,
        )
        try:
            return CandidateValidation.model_validate(result)
        except ValidationError as exc:
            raise LLMInvalidResponseError(
                "OpenAI returned schema-invalid candidate validation",
                category="schema_invalid",
                provider=self.provider_name,
                model=self.model,
            ) from exc

    def _structured_response(
        self, *, system: str, user: str, schema: type[BaseModel]
    ) -> BaseModel:
        errors: list[LLMProviderError] = []
        with deadline_scope(self.total_timeout):
            for attempt in range(self.max_retries + 1):
                remaining = remaining_seconds()
                if remaining is not None and remaining <= 0:
                    errors.append(
                        LLMTemporaryError(
                            "OpenAI request deadline exceeded",
                            category="deadline_exceeded",
                            provider=self.provider_name,
                            model=self.model,
                        )
                    )
                    break

                try:
                    response = self.client.responses.parse(
                        model=self.model,
                        instructions=system,
                        input=user,
                        text_format=schema,
                        store=False,
                        timeout=request_timeout(self.request_timeout),
                    )
                    parsed = getattr(response, "output_parsed", None)
                    if parsed is None:
                        raise LLMInvalidResponseError(
                            "OpenAI returned no structured output",
                            category="empty_response",
                            provider=self.provider_name,
                            model=self.model,
                        )
                    return parsed
                except LLMInvalidResponseError:
                    raise
                except (
                    APIResponseValidationError,
                    ContentFilterFinishReasonError,
                    LengthFinishReasonError,
                    ValidationError,
                ) as exc:
                    raise LLMInvalidResponseError(
                        "OpenAI returned invalid structured output",
                        category="schema_invalid",
                        provider=self.provider_name,
                        model=self.model,
                    ) from exc
                except (APITimeoutError, APIConnectionError, APIStatusError) as exc:
                    error = self._classify_exception(exc)
                    errors.append(error)
                    if error.is_configuration or attempt >= self.max_retries:
                        break

                    delay = backoff_delay(
                        attempt,
                        self.backoff_base,
                        self.backoff_max,
                        retry_after=error.retry_after,
                    )
                    if not can_wait(delay):
                        break
                    if delay > 0:
                        self.sleep(delay)

        raise LLMProviderExhaustedError(errors)

    def _classify_exception(self, exc: Exception) -> LLMProviderError:
        if isinstance(exc, APITimeoutError):
            return classify_status(
                408, provider=self.provider_name, model=self.model, detail="request timed out"
            )
        if isinstance(exc, APIConnectionError):
            return LLMTemporaryError(
                "OpenAI connection failed",
                category="connection_error",
                provider=self.provider_name,
                model=self.model,
            )
        if isinstance(exc, APIStatusError):
            status = exc.status_code
            retry_after = None
            if exc.response is not None:
                try:
                    retry_after = float(exc.response.headers.get("retry-after", ""))
                except (TypeError, ValueError):
                    pass
            return classify_status(
                status,
                provider=self.provider_name,
                model=self.model,
                detail="OpenAI request rejected",
                retry_after=retry_after,
            )
        return LLMProviderError(
            "OpenAI request failed",
            category="provider_error",
            provider=self.provider_name,
            model=self.model,
        )
