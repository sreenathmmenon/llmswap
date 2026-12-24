"""Integration coverage for the legacy SDK-shaped compatibility façade."""

from __future__ import annotations

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from llmswap.async_client import AsyncLLMClient
from llmswap.async_providers import AsyncPerplexityProvider, AsyncXAIProvider
from llmswap.client import LLMClient
from llmswap.exceptions import (
    AuthenticationError,
    InvalidRequestError,
    ProviderError,
    RateLimitError,
)
from llmswap.exceptions import TimeoutError as LLMSwapTimeoutError
from llmswap.provider_platform import compatibility as compatibility_module
from llmswap.provider_platform.adapters import AdapterError
from llmswap.provider_platform.compatibility import (
    AsyncOpenAICompatibleClientFacade,
    SyncOpenAICompatibleClientFacade,
    normalized_request,
)
from llmswap.provider_platform.contracts import MessageRole
from llmswap.provider_platform.presets import (
    BUILTIN_OPENAI_COMPATIBLE_PRESETS,
    OpenAICompatiblePreset,
    get_openai_compatible_preset,
)
from llmswap.provider_platform.transport import AsyncHTTPTransport, SyncHTTPTransport
from llmswap.providers import PerplexityProvider, XAIProvider
from llmswap.tools import Tool
from tests.provider_platform.conformance import OpenAIConformanceServer


def _local_preset(server: OpenAIConformanceServer, name: str = "test"):
    return OpenAICompatiblePreset(
        preset_id=name,
        base_url=server.base_url,
        chat_path="/v1/chat/completions",
        models_path="/v1/models",
        timeout_seconds=2.0,
        connect_timeout_seconds=1.0,
        response_extra_fields=(
            ("citations", "search_results") if name == "perplexity" else ()
        ),
    )


def test_builtin_presets_are_immutable_and_pin_exact_provider_paths() -> None:
    perplexity = get_openai_compatible_preset("perplexity")
    xai = get_openai_compatible_preset("xai")
    groq = get_openai_compatible_preset("groq")

    assert (perplexity.base_url, perplexity.chat_path, perplexity.models_path) == (
        "https://api.perplexity.ai",
        "/chat/completions",
        None,
    )
    assert (xai.base_url, xai.chat_path) == (
        "https://api.x.ai",
        "/v1/chat/completions",
    )
    assert (groq.base_url, groq.chat_path) == (
        "https://api.groq.com",
        "/openai/v1/chat/completions",
    )
    with pytest.raises(TypeError):
        BUILTIN_OPENAI_COMPATIBLE_PRESETS["xai"] = perplexity  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        xai.base_url = "https://attacker.invalid"  # type: ignore[misc]


def test_migrated_provider_constructors_install_the_expected_facades() -> None:
    perplexity = PerplexityProvider(api_key="p" * 32, model="sonar-pro")
    xai = XAIProvider(api_key="x" * 32, model="grok-test")
    async_perplexity = AsyncPerplexityProvider(api_key="p" * 32)
    async_xai = AsyncXAIProvider(api_key="x" * 32)

    assert isinstance(perplexity.client, SyncOpenAICompatibleClientFacade)
    assert perplexity.client.preset.preset_id == "perplexity"
    assert isinstance(xai.client, SyncOpenAICompatibleClientFacade)
    assert xai.client.preset.preset_id == "xai"
    assert xai.client.timeout_seconds == 60.0
    assert isinstance(async_perplexity.client, AsyncOpenAICompatibleClientFacade)
    assert isinstance(async_xai.client, AsyncOpenAICompatibleClientFacade)
    perplexity.close()
    xai.close()

    async def close_async() -> None:
        await async_perplexity.close()
        await async_xai.close()

    asyncio.run(close_async())


def test_legacy_request_conversion_preserves_roles_tools_and_options() -> None:
    request = normalized_request(
        {
            "model": "opaque/model:id",
            "messages": [
                {"role": "developer", "content": "Be exact."},
                {"role": "function", "name": "legacy", "content": "result"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
            ],
            "max_tokens": 99,
            "reasoning_effort": "low",
        },
        provider_namespace="xai",
    )

    assert request.messages[0].role is MessageRole.DEVELOPER
    assert request.messages[1].role is MessageRole.FUNCTION
    assert request.messages[2].tool_calls[0].arguments_json == "{}"
    assert request.messages[3].tool_call_id == "call_1"
    assert request.provider_options["xai"]["reasoning_effort"] == "low"


def test_legacy_message_wire_details_and_explicit_none_stop_are_preserved() -> None:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "https://images.example/item.png",
                        "detail": "high",
                    },
                },
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "function_call": {"name": "legacy_lookup", "arguments": "{}"},
            "refusal": None,
        },
        {"role": "function", "name": "legacy_lookup", "content": "done"},
    ]
    with (
        OpenAIConformanceServer() as server,
        SyncOpenAICompatibleClientFacade(
            _local_preset(server, "xai"), "x" * 32
        ) as facade,
    ):
        facade.chat.completions.create(model="grok-test", messages=messages, stop=None)

    recorded = server.last_request
    assert recorded is not None
    body = recorded.json()
    assert body["messages"] == messages
    assert "stop" not in body


def test_sync_facade_uses_exact_wire_shape_and_returns_sdk_shape() -> None:
    secret = "xai-conformance-key-0123456789"
    with (
        OpenAIConformanceServer(default_scenario="usage_present") as server,
        SyncOpenAICompatibleClientFacade(
            _local_preset(server, "xai"), secret
        ) as facade,
    ):
        response = facade.chat.completions.create(
            model="opaque/model:id",
            messages=[{"role": "user", "content": "héllo"}],
            max_tokens=123,
            temperature=0.2,
        )

    recorded = server.last_request
    assert recorded is not None
    assert recorded.path == "/v1/chat/completions"
    assert recorded.header("authorization") == f"Bearer {secret}"
    assert recorded.json() == {
        "model": "opaque/model:id",
        "messages": [{"role": "user", "content": "héllo"}],
        "stream": False,
        "max_tokens": 123,
        "temperature": 0.2,
    }
    assert response.id == "chatcmpl-conformance"
    assert response.model == "conformance/chat-model"
    assert response.choices[0].message.content == "hello world"
    assert response.usage.prompt_tokens == 11
    assert response.usage.completion_tokens == 7


def test_sync_facade_reuses_one_pool_and_closes_it_once(monkeypatch) -> None:
    transports = []

    class TrackingTransport(SyncHTTPTransport):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.close_calls = 0
            transports.append(self)

        def close(self) -> None:
            self.close_calls += 1
            super().close()

    monkeypatch.setattr(compatibility_module, "SyncHTTPTransport", TrackingTransport)
    with OpenAIConformanceServer() as server:
        facade = SyncOpenAICompatibleClientFacade(
            _local_preset(server, "xai"), "x" * 32
        )
        for prompt in ("one", "two"):
            facade.chat.completions.create(
                model="grok-test",
                messages=[{"role": "user", "content": prompt}],
            )
        facade.close()
        facade.close()
        with pytest.raises(AdapterError, match="closed"):
            facade.chat.completions.create(
                model="grok-test",
                messages=[{"role": "user", "content": "three"}],
            )

    assert len(transports) == 1
    assert transports[0].close_calls == 1
    assert len(server.requests) == 2


def test_sync_facade_first_pool_creation_is_thread_safe(monkeypatch) -> None:
    transports = []

    class TrackingTransport(SyncHTTPTransport):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            transports.append(self)

    monkeypatch.setattr(compatibility_module, "SyncHTTPTransport", TrackingTransport)
    facade = SyncOpenAICompatibleClientFacade(
        OpenAICompatiblePreset(
            preset_id="test",
            base_url="http://127.0.0.1:9",
            chat_path="/v1/chat/completions",
        ),
        "x" * 32,
    )
    barrier = threading.Barrier(2)

    def get_adapter():
        barrier.wait()
        return facade._get_adapter()

    with ThreadPoolExecutor(max_workers=2) as executor:
        adapters = tuple(executor.map(lambda _: get_adapter(), range(2)))
    facade.close()

    assert adapters[0] is adapters[1]
    assert len(transports) == 1


def test_sync_facade_preserves_tool_calls_and_null_content() -> None:
    with (
        OpenAIConformanceServer(default_scenario="tools_one") as server,
        SyncOpenAICompatibleClientFacade(_local_preset(server), "k" * 32) as facade,
    ):
        response = facade.chat.completions.create(
            model="model",
            messages=[{"role": "user", "content": "weather"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {"type": "object"},
                    },
                }
            ],
        )

    message = response.choices[0].message
    assert message.content is None
    assert message.tool_calls[0].id == "call_weather"
    assert message.tool_calls[0].function.name == "get_weather"
    assert message.tool_calls[0].function.arguments == '{"city":"Zürich"}'
    assert response.choices[0].finish_reason == "tool_calls"


def test_public_perplexity_success_retains_search_evidence() -> None:
    with OpenAIConformanceServer(default_scenario="perplexity_search") as server:
        provider = PerplexityProvider(api_key="p" * 32, model="sonar-pro")
        provider.client = SyncOpenAICompatibleClientFacade(
            _local_preset(server, "perplexity"), provider.api_key
        )
        response = provider.query("Find a source")
        provider.close()

    assert response.content == "hello world"
    assert response.usage == {
        "input_tokens": 11,
        "output_tokens": 7,
        "total_tokens": 18,
    }
    assert response.metadata["citations"] == ["https://example.test/source"]
    assert response.metadata["search_results"][0]["title"] == "Source"
    recorded = server.last_request
    assert recorded is not None
    assert recorded.json()["temperature"] == 0.7
    assert recorded.json()["max_tokens"] == 4000


def test_public_xai_tool_success_uses_sanitized_sdk_shape() -> None:
    with OpenAIConformanceServer(default_scenario="tools_one") as server:
        provider = XAIProvider(api_key="x" * 32, model="grok-test")
        provider.client = SyncOpenAICompatibleClientFacade(
            _local_preset(server, "xai"), provider.api_key
        )
        response = provider.chat_with_tools(
            [{"role": "user", "content": "weather"}],
            [
                Tool(
                    name="get_weather",
                    description="Get weather",
                    parameters={"city": {"type": "string"}},
                    required=["city"],
                )
            ],
        )
        provider.close()

    assert response.content == ""
    assert response.metadata["finish_reason"] == "tool_calls"
    assert response.metadata["tool_calls"][0].arguments == {"city": "Zürich"}
    assert response.metadata["raw_response"].choices[0].message.role == "assistant"
    recorded = server.last_request
    assert recorded is not None
    assert recorded.json()["max_tokens"] == 1000
    assert recorded.json()["tools"][0]["function"]["name"] == "get_weather"


@pytest.mark.parametrize(
    ("scenario", "error_type"),
    [
        ("status_400", InvalidRequestError),
        ("status_401", AuthenticationError),
        ("status_403", AuthenticationError),
        ("status_404", ProviderError),
        ("status_408", LLMSwapTimeoutError),
        ("status_409", ProviderError),
        ("status_422", InvalidRequestError),
        ("status_429", RateLimitError),
        ("status_500", ProviderError),
        ("status_503", ProviderError),
    ],
)
def test_migrated_provider_maps_normalized_errors_to_public_errors(
    scenario: str, error_type: type[Exception]
) -> None:
    with OpenAIConformanceServer(default_scenario=scenario) as server:
        provider = PerplexityProvider(api_key="p" * 32, model="sonar-pro")
        provider.client = SyncOpenAICompatibleClientFacade(
            _local_preset(server, "perplexity"), provider.api_key
        )
        with pytest.raises(error_type) as caught:
            provider.query("hello")
        provider.close()

    assert "The request was" not in str(caught.value)
    if isinstance(caught.value, RateLimitError):
        assert caught.value.retry_after == 2
    if scenario in {"status_404", "status_409", "status_500", "status_503"}:
        assert caught.value.error_type == "unknown"
    assert len(server.requests) == 1


def test_public_provider_error_chain_never_retains_secrets_or_raw_body() -> None:
    api_key = "pplx-customer-secret-0123456789"
    with OpenAIConformanceServer(default_scenario="secret_canary_error") as server:
        provider = PerplexityProvider(api_key=api_key, model="sonar-pro")
        provider.client = SyncOpenAICompatibleClientFacade(
            _local_preset(server, "perplexity"), provider.api_key
        )
        with pytest.raises(ProviderError) as caught:
            provider.query("hello")
        provider.close()

    current: BaseException | None = caught.value
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        serialized = json.dumps(getattr(current, "__dict__", {}), default=str)
        combined = f"{current!s} {current!r} {serialized}"
        assert api_key not in combined
        assert "sk-conformance-canary-0123456789" not in combined
        assert "Upstream rejected" not in combined
        current = current.__cause__ or current.__context__
    assert len(server.requests) == 1


def test_async_facade_generate_and_text_only_stream() -> None:
    async def scenario(server: OpenAIConformanceServer):
        facade = AsyncOpenAICompatibleClientFacade(
            _local_preset(server, "xai"), "x" * 32
        )
        result = await facade.chat.completions.create(
            model="grok-test",
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=25,
        )
        server.set_scenario("stream_chunks")
        stream = await facade.chat.completions.create(
            model="grok-test",
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=25,
            stream=True,
        )
        chunks = [chunk async for chunk in stream]
        await facade.close()
        return result, chunks

    with OpenAIConformanceServer(default_scenario="usage_present") as server:
        result, chunks = asyncio.run(scenario(server))

    assert result.choices[0].message.content == "hello world"
    assert [chunk.choices[0].delta.content for chunk in chunks] == [
        "hello ",
        "world",
    ]
    assert [request.json()["stream"] for request in server.requests] == [False, True]


def test_async_public_providers_succeed_through_real_facades() -> None:
    async def scenario(server: OpenAIConformanceServer):
        perplexity = AsyncPerplexityProvider(api_key="p" * 32, model="sonar-pro")
        perplexity.client = AsyncOpenAICompatibleClientFacade(
            _local_preset(server, "perplexity"), perplexity.api_key
        )
        perplexity_response = await perplexity.query("find evidence")

        server.set_scenario("usage_present")
        xai = AsyncXAIProvider(api_key="x" * 32, model="grok-test")
        xai.client = AsyncOpenAICompatibleClientFacade(
            _local_preset(server, "xai"), xai.api_key
        )
        xai_response = await xai.query("answer")

        server.set_scenario("stream_chunks")
        chunks = [chunk async for chunk in xai.stream("stream")]
        await perplexity.close()
        await xai.close()
        return perplexity_response, xai_response, chunks

    with OpenAIConformanceServer(default_scenario="perplexity_search") as server:
        perplexity_response, xai_response, chunks = asyncio.run(scenario(server))

    assert perplexity_response.metadata["citations"] == ["https://example.test/source"]
    assert xai_response.content == "hello world"
    assert xai_response.metadata["prompt_tokens"] == 11
    assert chunks == ["hello ", "world"]
    bodies = [request.json() for request in server.requests]
    assert bodies[0]["temperature"] == 0.7
    assert bodies[0]["max_tokens"] == 4000
    assert bodies[1]["max_tokens"] == 4000
    assert bodies[2]["stream"] is True


@pytest.mark.parametrize("scenario", ["stream_malformed", "stream_early_close"])
def test_async_facade_rejects_invalid_streams(scenario: str) -> None:
    async def consume(server: OpenAIConformanceServer) -> None:
        facade = AsyncOpenAICompatibleClientFacade(
            _local_preset(server, "xai"), "x" * 32
        )
        stream = await facade.chat.completions.create(
            model="grok-test",
            messages=[{"role": "user", "content": "hello"}],
            stream=True,
        )
        with pytest.raises(AdapterError):
            _ = [chunk async for chunk in stream]
        await facade.close()

    with OpenAIConformanceServer(default_scenario=scenario) as server:
        asyncio.run(consume(server))


def test_xai_provider_closes_inner_stream_on_early_consumer_close(
    monkeypatch,
) -> None:
    transports = []

    class TrackingTransport(AsyncHTTPTransport):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.close_calls = 0
            transports.append(self)

        async def close(self) -> None:
            self.close_calls += 1
            await super().close()

    monkeypatch.setattr(compatibility_module, "AsyncHTTPTransport", TrackingTransport)

    async def consume(server: OpenAIConformanceServer):
        provider = AsyncXAIProvider(api_key="x" * 32, model="grok-test")
        provider.client = AsyncOpenAICompatibleClientFacade(
            _local_preset(server, "xai"), provider.api_key
        )
        stream = provider.stream("hello")
        first = await stream.__anext__()
        await stream.aclose()
        close_calls_before_provider_close = transports[0].close_calls
        await provider.close()
        return first, close_calls_before_provider_close

    with OpenAIConformanceServer(default_scenario="stream_delay") as server:
        first, close_calls_before_provider_close = asyncio.run(consume(server))

    assert first == "hello "
    assert len(transports) == 1
    assert close_calls_before_provider_close == 0
    assert transports[0].close_calls == 1


def test_async_client_closes_provider_stream_on_early_consumer_close() -> None:
    class ClosableStream:
        def __init__(self) -> None:
            self.closed = False
            self.sent = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.sent:
                raise StopAsyncIteration
            self.sent = True
            return "chunk"

        async def aclose(self) -> None:
            self.closed = True

    class Provider:
        provider_name = "test"
        model = "model"

        def __init__(self) -> None:
            self.result = ClosableStream()

        def stream(self, prompt: str):
            assert prompt == "hello"
            return self.result

    provider = Provider()
    client = AsyncLLMClient.__new__(AsyncLLMClient)
    client.current_provider = provider
    client.logger = None

    async def consume() -> str:
        stream = client.stream("hello")
        first = await stream.__anext__()
        await stream.aclose()
        return first

    assert asyncio.run(consume()) == "chunk"
    assert provider.result.closed is True


def test_sync_and_async_client_contexts_close_active_provider() -> None:
    sync_provider = Mock()
    client = LLMClient.__new__(LLMClient)
    client.current_provider = sync_provider
    with client:
        pass
    sync_provider.close.assert_called_once_with()

    async_provider = SimpleNamespace(close=AsyncMock())
    async_client = AsyncLLMClient.__new__(AsyncLLMClient)
    async_client.current_provider = async_provider

    async def use_client() -> None:
        async with async_client:
            pass

    asyncio.run(use_client())
    async_provider.close.assert_awaited_once_with()


def test_client_provider_switches_retain_or_close_transport_ownership() -> None:
    old_sync = Mock()
    new_sync = Mock()
    sync_client = LLMClient.__new__(LLMClient)
    sync_client.current_provider = old_sync
    sync_client._initialize_provider = Mock(return_value=new_sync)
    sync_client.set_provider("xai")
    old_sync.close.assert_called_once_with()
    assert sync_client.current_provider is new_sync

    old_async = SimpleNamespace(close=AsyncMock())
    new_async = SimpleNamespace(close=AsyncMock())
    async_client = AsyncLLMClient.__new__(AsyncLLMClient)
    async_client.current_provider = old_async
    async_client._retired_providers = []
    async_client._initialize_provider = Mock(return_value=new_async)
    async_client.set_provider("xai")
    assert async_client.current_provider is new_async
    assert async_client._retired_providers == [old_async]

    asyncio.run(async_client.close())
    old_async.close.assert_awaited_once_with()
    new_async.close.assert_awaited_once_with()
