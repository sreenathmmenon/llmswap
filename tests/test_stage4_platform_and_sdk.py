"""Comprehensive Stage 4 verification: hardened transport, provider bug fixes, Pydantic, pooling, and OTEL telemetry."""

from __future__ import annotations

import asyncio
import json
import os
import stat
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel, Field

from llmswap.async_providers import (
    AsyncCohereProvider,
    AsyncOllamaProvider,
    AsyncOpenAIProvider,
    AsyncWatsonxProvider,
    AsyncXAIProvider,
)
from llmswap.provider_platform.presets.builtins import (
    BUILTIN_OPENAI_COMPATIBLE_PRESETS,
    custom_openai_compatible_preset,
)
from llmswap.provider_platform.transport import TransportSecurityError
from llmswap.provider_registry import DEFAULT_PROVIDER_MODELS
from llmswap.providers import (
    AnthropicProvider,
    CohereProvider,
    GeminiProvider,
    OllamaProvider,
    WatsonxProvider,
    validate_api_key,
)
from llmswap.response import LLMResponse
from llmswap.runtime import AsyncLLMSwap, LLMSwap


def test_late_2026_default_models_and_cohere_aliases():
    assert DEFAULT_PROVIDER_MODELS["anthropic"] == "claude-sonnet-5-6"
    assert DEFAULT_PROVIDER_MODELS["openai"] == "gpt-6-sol"
    assert DEFAULT_PROVIDER_MODELS["gemini"] == "gemini-3.8-flash"
    assert DEFAULT_PROVIDER_MODELS["xai"] == "grok-4.7"
    assert CohereProvider is not None
    assert AsyncCohereProvider is not None


def test_validate_api_key_allows_real_keys_containing_xxx_or_abc123():
    validate_api_key("sk-proj-realkeywithxxxandabc123inside000", "openai")
    validate_api_key("sk-ant-validtokeninvalidwordinside99999", "anthropic")


def test_anthropic_chat_extracts_system_messages_to_top_level_param():
    provider = AnthropicProvider(api_key="a" * 32, model="claude-sonnet-5-6")
    provider.client = Mock()
    provider.client.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(text="hello")],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )
    response = provider.chat(
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hi"},
        ]
    )
    assert response.content == "hello"
    kwargs = provider.client.messages.create.call_args.kwargs
    assert kwargs["system"] == "Be concise."
    assert kwargs["messages"] == [{"role": "user", "content": "Hi"}]
    assert response.usage == {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
    }


def test_gemini_chat_extracts_system_instruction_into_config():
    provider = GeminiProvider(api_key="g" * 32, model="gemini-3.8-flash")
    provider.client = Mock()
    provider._types = SimpleNamespace(
        GenerateContentConfig=lambda **kw: SimpleNamespace(**kw)
    )
    provider.client.models.generate_content.return_value = SimpleNamespace(
        text="ok", usage_metadata=None
    )

    response = provider.chat(
        [
            {"role": "system", "content": "You are a linter."},
            {"role": "user", "content": "Check this."},
        ]
    )
    assert response.content == "ok"
    kwargs = provider.client.models.generate_content.call_args.kwargs
    assert kwargs["config"].system_instruction == "You are a linter."
    assert kwargs["contents"] == [{"role": "user", "parts": [{"text": "Check this."}]}]


def test_async_streams_handle_empty_choices_chunks_without_crashing():
    async def run():
        async def chunk_gen():
            yield SimpleNamespace(choices=[])
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="hello"))]
            )
            yield SimpleNamespace(choices=[])

        for cls in (AsyncOpenAIProvider, AsyncXAIProvider):
            provider = object.__new__(cls)
            provider.api_key = "k" * 32
            provider.model = "test"
            provider.client = SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=AsyncMock(return_value=chunk_gen())
                    )
                )
            )
            chunks = [c async for c in provider.stream("hi")]
            assert chunks == ["hello"]

    asyncio.run(run())


def test_high03_ollama_and_watsonx_reject_ssrf_and_plaintext_remote_urls():
    with pytest.raises(TransportSecurityError):
        OllamaProvider(url="http://169.254.169.254/latest")
    with pytest.raises(TransportSecurityError):
        AsyncOllamaProvider(url="https://fd00:ec2::254")
    with pytest.raises(TransportSecurityError):
        OllamaProvider(url="http://remote.example.com:11434")
    with pytest.raises(TransportSecurityError):
        WatsonxProvider(api_key="w" * 32, project_id="p", url="http://169.254.169.254")
    with pytest.raises(TransportSecurityError):
        AsyncWatsonxProvider(
            api_key="w" * 32, project_id="p", url="https://10.0.0.5/ml"
        )


def test_declarative_openai_compatible_presets_cover_major_2026_providers():
    for expected in (
        "openai",
        "groq",
        "perplexity",
        "xai",
        "deepseek",
        "openrouter",
        "mistral",
        "together",
        "fireworks",
        "sarvam",
    ):
        assert expected in BUILTIN_OPENAI_COMPATIBLE_PRESETS

    vllm = custom_openai_compatible_preset("vllm", "http://127.0.0.1:8000")
    assert vllm.base_url == "http://127.0.0.1:8000"
    assert vllm.chat_path == "/v1/chat/completions"


class _IncidentReport(BaseModel):
    severity: str = Field(pattern="^(sev1|sev2|sev3)$")
    affected_count: int = Field(ge=0)
    summary: str


class _PooledFakeClient:
    created: ClassVar[int] = 0
    closed_count: ClassVar[int] = 0

    def __init__(self, provider, model, **kwargs):
        self.provider = provider
        self.model = model
        self.messages_seen = []
        self.__class__.created += 1

    def query(self, prompt, **kwargs):
        if "JSON Schema:" in prompt:
            return LLMResponse(
                content='{"severity":"sev2","affected_count":4,"summary":"latency spike"}',
                provider=self.provider,
                model=self.model,
                usage={"input_tokens": 20, "output_tokens": 12},
            )
        return LLMResponse(
            content=f"reply:{prompt[:16]}",
            provider=self.provider,
            model=self.model,
            usage={"input_tokens": 10, "output_tokens": 5},
            reasoning_content="step-by-step check",
        )

    def chat(self, messages, **kwargs):
        self.messages_seen.append(messages)
        return LLMResponse(
            content="chat-ok",
            provider=self.provider,
            model=self.model,
            usage={"input_tokens": 8, "output_tokens": 4},
        )

    def close(self):
        self.__class__.closed_count += 1


class _AsyncPooledFakeClient(_PooledFakeClient):
    async def query(self, prompt, **kwargs):
        return super().query(prompt, **kwargs)

    async def stream(self, prompt):
        yield "part-1 "
        yield "part-2"

    async def close(self):
        self.__class__.closed_count += 1


def test_runtime_pydantic_pooling_chat_stream_otel_and_audit_log(tmp_path):
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(tracer_provider)

    _PooledFakeClient.created = 0
    _PooledFakeClient.closed_count = 0
    audit_path = tmp_path / "audit.jsonl"

    with LLMSwap(
        available_providers=["openai"],
        client_factory=_PooledFakeClient,
        reuse_clients=True,
        audit_log_path=audit_path,
    ) as swap:
        res1 = swap.run(
            "Analyze outage",
            output_type=_IncidentReport,
            system="You are an SRE.",
        )
        res2 = swap.run("Quick check")
        chat_res = swap.chat([{"role": "user", "content": "hello"}], system="Be brief")
        streamed = "".join(swap.stream("Quick check"))

    assert isinstance(res1.data, _IncidentReport)
    assert res1.data.severity == "sev2"
    assert res1.data.affected_count == 4
    assert res2.reasoning_content == "step-by-step check"
    assert chat_res.content == "chat-ok"
    assert streamed.startswith("reply:")
    # Pooled: only ONE client created across all 4 calls, closed cleanly on context exit
    assert _PooledFakeClient.created == 1
    assert _PooledFakeClient.closed_count == 1

    # Verify secret-free 0600 JSONL audit log
    lines = audit_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4
    first_event = json.loads(lines[0])
    assert first_event["event_type"] == "llm.run"
    assert first_event["usage"]["input_tokens"] == 20
    assert "Analyze outage" not in audit_path.read_text(encoding="utf-8")
    if os.name != "nt":
        assert stat.S_IMODE(audit_path.stat().st_mode) == 0o600

    # Verify OpenTelemetry GenAI spans captured
    spans = exporter.get_finished_spans()
    assert any(s.name == "gen_ai.run" for s in spans)
    run_span = next(s for s in spans if s.name == "gen_ai.run")
    assert run_span.attributes["gen_ai.system"] == "openai"
    assert run_span.attributes["gen_ai.usage.input_tokens"] == 20


def test_async_runtime_pydantic_pooling_chat_and_stream():
    _AsyncPooledFakeClient.created = 0
    _AsyncPooledFakeClient.closed_count = 0

    async def scenario():
        async with AsyncLLMSwap(
            available_providers=["openai"],
            client_factory=_AsyncPooledFakeClient,
            reuse_clients=True,
        ) as swap:
            res = await swap.run("Analyze outage", output_type=_IncidentReport)
            chat_res = await swap.chat([{"role": "user", "content": "hi"}])
            chunks = [c async for c in swap.stream("stream this")]
            return res, chat_res, chunks

    res, chat_res, chunks = asyncio.run(scenario())
    assert isinstance(res.data, _IncidentReport)
    assert res.data.summary == "latency spike"
    assert chat_res.content.startswith("reply:")
    assert "".join(chunks) == "part-1 part-2"
    assert _AsyncPooledFakeClient.created == 1
    assert _AsyncPooledFakeClient.closed_count == 1
