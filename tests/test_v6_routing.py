"""Explainable policy routing and high-level runtime tests."""

import asyncio
import json
from typing import ClassVar

import pytest

from llmswap.exceptions import (
    AllProvidersFailedError,
    DataPolicyViolation,
    RoutingError,
)
from llmswap.response import LLMResponse
from llmswap.routing import ModelRouter, RoutingPolicy, configured_providers
from llmswap.runtime import AsyncLLMSwap, LLMSwap


def test_balanced_profile_selects_first_configured_eligible_provider():
    router = ModelRouter(["groq", "openai"])

    decision = router.select(RoutingPolicy(profile="balanced"))

    assert decision.provider == "openai"
    assert decision.rank == 1
    assert "structured" in decision.capabilities


def test_router_honors_customer_model_override():
    router = ModelRouter(
        ["openai"], provider_models={"openai": "customer-approved-model"}
    )

    decision = router.select()

    assert decision.model == "customer-approved-model"


def test_private_profile_only_selects_local_runtime():
    router = ModelRouter(["openai", "ollama"])

    decision = router.select(RoutingPolicy(profile="private"))

    assert decision.provider == "ollama"
    assert "local" in decision.capabilities


def test_constraints_fail_closed_with_explanation():
    router = ModelRouter(["perplexity"])

    with pytest.raises(RoutingError, match="No configured provider"):
        router.select(RoutingPolicy(require_tools=True))


def test_configured_providers_recognizes_google_api_key_alias(monkeypatch):
    monkeypatch.setattr("llmswap.routing.load_customer_env", lambda: None)
    for key in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "COHERE_API_KEY",
        "PERPLEXITY_API_KEY",
        "WATSONX_API_KEY",
        "GROQ_API_KEY",
        "XAI_API_KEY",
        "SARVAM_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "secret-value")

    assert configured_providers(include_local=False) == ["gemini"]


class FakeProviderClient:
    calls: ClassVar[list] = []
    fail: ClassVar[set] = set()

    def __init__(self, provider, model, **kwargs):
        self.provider = provider
        self.model = model

    def query(self, prompt, **kwargs):
        self.__class__.calls.append((self.provider, prompt))
        if self.provider in self.__class__.fail:
            raise RuntimeError(
                "simulated provider failure with sk-secret-that-must-not-leak"
            )
        return LLMResponse(
            content="answer",
            provider=self.provider,
            model=self.model,
            usage={"total_tokens": 3},
        )


def test_runtime_routes_and_attaches_non_sensitive_evidence():
    FakeProviderClient.calls = []
    FakeProviderClient.fail = set()
    runtime = LLMSwap(available_providers=["openai"], client_factory=FakeProviderClient)

    result = runtime.run("Explain the rollout")

    assert result.content == "answer"
    assert result.provider == "openai"
    assert result.response.metadata["llmswap_v6"]["route"]["provider"] == "openai"
    assert result.policy["finding_count"] == 0


def test_runtime_falls_back_only_across_eligible_routes():
    FakeProviderClient.calls = []
    FakeProviderClient.fail = {"gemini"}
    runtime = LLMSwap(
        available_providers=["gemini", "openai"],
        client_factory=FakeProviderClient,
        max_provider_attempts=2,
    )

    result = runtime.run("Explain the rollout")

    assert result.provider == "openai"
    assert result.fallback_history == (
        {"provider": "gemini", "error_type": "RuntimeError"},
    )
    assert "sk-secret" not in json.dumps(result.to_dict())


def test_runtime_failure_does_not_expose_provider_exception_text():
    FakeProviderClient.calls = []
    FakeProviderClient.fail = {"openai"}
    runtime = LLMSwap(available_providers=["openai"], client_factory=FakeProviderClient)

    with pytest.raises(AllProvidersFailedError) as caught:
        runtime.run("Explain")

    assert "sk-secret" not in str(caught.value)


def test_runtime_applies_data_policy_to_schema_content_before_routing():
    runtime = LLMSwap(available_providers=["openai"], client_factory=FakeProviderClient)
    schema = {
        "type": "object",
        "description": "Use token sk-proj-abcdefghijklmnopqrstuvwxyz123456",
    }

    with pytest.raises(DataPolicyViolation):
        runtime.run("Extract data", schema=schema)


class FakeAsyncProviderClient(FakeProviderClient):
    async def query(self, prompt, **kwargs):
        self.__class__.calls.append((self.provider, prompt))
        return LLMResponse(
            content='{"status":"ok"}',
            provider=self.provider,
            model=self.model,
        )


def test_async_runtime_returns_the_same_validated_contract():
    FakeAsyncProviderClient.calls = []
    runtime = AsyncLLMSwap(
        available_providers=["openai"], client_factory=FakeAsyncProviderClient
    )
    schema = {
        "type": "object",
        "required": ["status"],
        "properties": {"status": {"type": "string"}},
    }

    result = asyncio.run(runtime.run("Return status", schema=schema))

    assert result.data == {"status": "ok"}
    assert result.provider == "openai"
