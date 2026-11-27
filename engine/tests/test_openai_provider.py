from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.core.exceptions import LLMConfigurationError, LLMProviderExhaustedError
from app.llm.openai_provider import OpenAIProvider
from app.llm.resilient import build_llm_provider
from app.llm.schemas import CandidateValidation, SemanticExtraction
from tests.helpers import POSITIVE_TEXT, concept_texts, positive_payload


class FakeResponses:
    def __init__(self, parsed=None, error=None):
        self.parsed = parsed
        self.error = error
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(output_parsed=self.parsed)


def provider(parsed, **kwargs):
    responses = FakeResponses(parsed=parsed, error=kwargs.pop("error", None))
    client = SimpleNamespace(responses=responses)
    instance = OpenAIProvider(api_key="not-a-real-key", client=client, **kwargs)
    return instance, responses


def test_semantic_extraction_uses_responses_api_and_real_schema_prompt():
    payload = SemanticExtraction.model_validate(positive_payload())
    instance, responses = provider(payload)

    result = instance.extract_semantics(POSITIVE_TEXT)

    assert concept_texts(result) == ["lower back pain"]
    call = responses.calls[0]
    assert call["model"] == "gpt-6-luna"
    assert call["text_format"] is SemanticExtraction
    assert call["store"] is False
    assert "You are the ANAHAT semantic extraction component" in call["instructions"]
    assert POSITIVE_TEXT in call["input"]


def test_candidate_validation_uses_existing_candidate_schema_and_prompt():
    payload = CandidateValidation.model_validate(
        {"judgements": [{"indicator_id": "pain-1", "match": "exact"}]}
    )
    instance, responses = provider(payload)

    result = instance.validate_candidates(
        POSITIVE_TEXT,
        {"concept": "lower back pain"},
        [{"indicator_id": "pain-1", "term": "Lower back pain", "domain": "symptom"}],
    )

    assert result.judgements[0].indicator_id == "pain-1"
    assert responses.calls[0]["text_format"] is CandidateValidation
    assert "You are a strict matching checker" in responses.calls[0]["instructions"]
    assert "pain-1" in responses.calls[0]["input"]


def test_factory_registers_openai_with_mistral_and_local_fallbacks():
    config = Settings(
        _env_file=None,
        llm_provider="openai",
        openai_api_key="not-a-real-key",
        openai_model="gpt-6-luna",
        llm_fallback_providers="mistral,local",
        mistral_api_key="not-a-real-key",
        mistral_model="mistral-test",
    )

    result = build_llm_provider(config)

    assert result.provider_names == ["openai", "mistral", "local"]


def test_missing_openai_key_is_a_configuration_error():
    with pytest.raises(LLMConfigurationError):
        OpenAIProvider(api_key=None, model="gpt-6-luna")


def test_api_authentication_error_is_classified_as_configuration():
    from openai import AuthenticationError

    response = SimpleNamespace(status_code=401, headers={}, request=SimpleNamespace())
    error = AuthenticationError("unauthorized", response=response, body=None)
    instance, _ = provider(None, error=error, max_retries=0)

    with pytest.raises(LLMProviderExhaustedError) as captured:
        instance.extract_semantics(POSITIVE_TEXT)

    assert captured.value.is_configuration
    assert captured.value.errors[0].category == "auth_error"
    assert captured.value.errors[0].status_code == 401
