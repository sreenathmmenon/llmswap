import asyncio
import math
from datetime import datetime
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import AsyncMock, Mock

import pytest

from llmswap.async_client import AsyncLLMClient
from llmswap.cache import InMemoryCache
from llmswap.client import LLMClient
from llmswap.exceptions import AllProvidersFailedError
from llmswap.response import LLMResponse
from llmswap.runtime import AsyncLLMSwap, LLMSwap


class FakeSyncProvider:
    def __init__(self, name, model=None, *, failure=None):
        self.name = name
        self.model = model or f"{name}-model"
        self.failure = failure
        self.calls = 0
        self.closed = False

    def is_available(self):
        return True

    def query(self, prompt):
        self.calls += 1
        if self.failure is not None:
            raise self.failure
        return LLMResponse(
            content=f"{self.name}-{self.calls}",
            provider=self.name,
            model=self.model,
        )

    def chat_with_tools(self, messages, tools):
        return self.query(messages[-1]["content"])

    def close(self):
        self.closed = True


class FakeAsyncProvider(FakeSyncProvider):
    async def query(self, prompt):
        self.calls += 1
        if self.failure is not None:
            raise self.failure
        return LLMResponse(
            content=f"{self.name}-{self.calls}",
            provider=self.name,
            model=self.model,
        )

    async def close(self):
        self.closed = True


def test_response_content_has_a_non_optional_string_contract():
    assert LLMResponse(content=None).content == ""
    assert LLMResponse(content="answer").content == "answer"
    with pytest.raises(TypeError, match="content"):
        LLMResponse(content=123)


def test_client_close_is_idempotent_for_sync_and_async_providers():
    sync_provider = Mock()
    sync_client = object.__new__(LLMClient)
    sync_client.current_provider = sync_provider
    sync_client._mcp_servers = {}
    sync_client.close()
    sync_client.close()
    sync_provider.close.assert_called_once_with()

    async def close_async():
        async_provider = SimpleNamespace(close=AsyncMock())
        async_client = object.__new__(AsyncLLMClient)
        async_client.current_provider = async_provider
        async_client._mcp_servers = {}
        async_client._retired_providers = []
        await async_client.close()
        await async_client.close()
        async_provider.close.assert_awaited_once_with()

    asyncio.run(close_async())


def test_switching_provider_reopens_a_closed_client_without_double_close(monkeypatch):
    first = Mock()
    second = Mock()
    client = object.__new__(LLMClient)
    client.current_provider = first
    client._mcp_servers = {}
    client.close()
    monkeypatch.setattr(client, "_initialize_provider", lambda *args, **kwargs: second)
    client.set_provider("openai")
    client.close()
    first.close.assert_called_once_with()
    second.close.assert_called_once_with()

    async def async_scenario():
        async_first = SimpleNamespace(close=AsyncMock())
        async_second = SimpleNamespace(close=AsyncMock())
        async_client = object.__new__(AsyncLLMClient)
        async_client.current_provider = async_first
        async_client._mcp_servers = {}
        async_client._retired_providers = []
        await async_client.close()
        monkeypatch.setattr(
            async_client,
            "_initialize_provider",
            lambda *args, **kwargs: async_second,
        )
        async_client.set_provider("openai")
        await async_client.close()
        async_first.close.assert_awaited_once_with()
        async_second.close.assert_awaited_once_with()

    asyncio.run(async_scenario())


def test_provider_availability_probes_close_temporary_clients(monkeypatch):
    sync_provider = FakeSyncProvider("openai")
    sync_client = object.__new__(LLMClient)
    monkeypatch.setattr(
        sync_client,
        "_initialize_provider",
        lambda *args, **kwargs: sync_provider,
    )
    assert sync_client.is_provider_available("openai") is True
    assert sync_provider.closed is True

    async_provider = FakeAsyncProvider("openai")
    async_client = object.__new__(AsyncLLMClient)
    monkeypatch.setattr(
        async_client,
        "_initialize_provider",
        lambda *args, **kwargs: async_provider,
    )
    assert async_client.is_provider_available("openai") is True
    assert async_provider.closed is True


def test_cache_key_isolates_all_behavior_inputs():
    base = InMemoryCache.create_cache_key(
        "prompt",
        {"tenant": "one"},
        provider="openai",
        model="model-a",
        request_kind="query",
        tools=[{"name": "read"}],
        options={"temperature": 0},
    )
    variants = {
        InMemoryCache.create_cache_key(
            "prompt",
            {"tenant": "one"},
            provider=provider,
            model=model,
            request_kind=kind,
            tools=tools,
            options=options,
        )
        for provider, model, kind, tools, options in (
            ("anthropic", "model-a", "query", [{"name": "read"}], {"temperature": 0}),
            ("openai", "model-b", "query", [{"name": "read"}], {"temperature": 0}),
            ("openai", "model-a", "chat", [{"name": "read"}], {"temperature": 0}),
            ("openai", "model-a", "query", [{"name": "write"}], {"temperature": 0}),
            ("openai", "model-a", "query", [{"name": "read"}], {"temperature": 1}),
        )
    }

    assert base not in variants
    assert len(variants) == 5


def test_cache_owns_values_and_enforces_nested_memory_limit():
    cache = InMemoryCache(max_memory_mb=1)
    original = {"usage": {"input_tokens": 4}, "items": ["first"]}

    assert cache.set("safe", original)
    original["usage"]["input_tokens"] = 99
    first = cache.get("safe")
    first["items"].append("mutated")

    assert cache.get("safe") == {
        "usage": {"input_tokens": 4},
        "items": ["first"],
    }
    assert cache.set("too-large", {"nested": ["x" * (2 * 1024 * 1024)]}) is False
    assert cache.get_stats()["memory_used_mb"] <= 1


def test_cache_rejects_nonfinite_limits_and_ttls():
    with pytest.raises(ValueError, match="max_memory_mb"):
        InMemoryCache(max_memory_mb=math.nan)
    with pytest.raises(ValueError, match="default_ttl"):
        InMemoryCache(default_ttl=math.inf)

    cache = InMemoryCache()
    for ttl in (math.nan, math.inf, -math.inf, 0, True):
        with pytest.raises(ValueError, match="ttl"):
            cache.set("key", {"value": "safe"}, ttl=ttl)


def test_cache_key_handles_datetime_cycles_and_mixed_mapping_keys():
    context = {"when": datetime(2026, 8, 8), 1: "numeric key"}
    context["self"] = context

    first = InMemoryCache.create_cache_key("prompt", context)
    second = InMemoryCache.create_cache_key("prompt", context)

    assert first == second
    assert len(first) == 64


def test_cache_evicts_enough_entries_for_valid_admission():
    cache = InMemoryCache(max_memory_mb=0.002)
    for index in range(6):
        assert cache.set(str(index), {"value": "x" * 100})

    assert cache.set("large", {"value": "y" * 700}) is True
    assert cache.get_stats()["memory_used_mb"] <= 0.002


def test_sync_client_cache_isolated_across_provider_and_mcp_options(monkeypatch):
    providers = []

    def build(self, provider_name, model=None, api_key=None):
        provider = FakeSyncProvider(provider_name, model)
        providers.append(provider)
        return provider

    monkeypatch.setattr(LLMClient, "_initialize_provider", build)
    client = LLMClient(
        provider="cohere", model="command", cache_enabled=True, workspace_enabled=False
    )

    assert client.get_current_provider() == "cohere"
    assert client.query("same").content == "cohere-1"
    assert client.query("same").from_cache is True

    client.set_provider("openai", model="gpt")
    assert client.query("same").content == "openai-1"
    client._mcp_enabled = True
    client._mcp_tools = {
        "read": {
            "server": "files",
            "remote_name": "read_file",
            "definition": object(),
            "execution_definition": SimpleNamespace(definition_digest="digest-one"),
        }
    }
    assert client.query("same", use_mcp=True).content == "openai-2"
    assert client.query("same", use_local_knowledge=True).content == "openai-3"


def test_sync_fallback_does_not_swallow_keyboard_interrupt(monkeypatch):
    primary = FakeSyncProvider("openai", failure=RuntimeError("primary failed"))
    interrupting = FakeSyncProvider("anthropic", failure=KeyboardInterrupt())

    def build(self, provider_name, model=None, api_key=None):
        return primary if provider_name == "openai" else interrupting

    monkeypatch.setattr(LLMClient, "_initialize_provider", build)
    client = LLMClient(provider="openai", workspace_enabled=False)
    client.provider_order = ["openai", "anthropic"]

    with pytest.raises(KeyboardInterrupt):
        client.query("stop")


def test_sync_fallback_reports_last_failure_without_secret(monkeypatch):
    secret = "sk-proj-abcdefghijklmnopqrstuvwxyz123456"
    primary = FakeSyncProvider("openai", failure=RuntimeError("first failure"))
    fallback = FakeSyncProvider(
        "anthropic", failure=RuntimeError(f"last failure contained {secret}")
    )

    def build(self, provider_name, model=None, api_key=None):
        return primary if provider_name == "openai" else fallback

    monkeypatch.setattr(LLMClient, "_initialize_provider", build)
    client = LLMClient(provider="openai", workspace_enabled=False)
    client.provider_order = ["openai", "anthropic"]

    with pytest.raises(AllProvidersFailedError) as caught:
        client.query("fail")

    assert "last failure" in str(caught.value)
    assert secret not in str(caught.value)


def test_async_client_cache_and_identity_are_provider_isolated(monkeypatch):
    def build(self, provider_name, model=None, api_key=None):
        return FakeAsyncProvider(provider_name, model)

    monkeypatch.setattr(AsyncLLMClient, "_initialize_provider", build)

    async def exercise():
        client = AsyncLLMClient(provider="cohere", model="command", cache_enabled=True)
        assert client.get_current_provider() == "cohere"
        assert (await client.query("same")).content == "cohere-1"
        assert (await client.query("same")).from_cache is True
        assert client.invalidate_cache("same") is True
        assert (await client.query("same")).content == "cohere-2"
        client.set_provider("openai", model="gpt")
        assert (await client.query("same")).content == "openai-1"
        await client.close()

    asyncio.run(exercise())


class RoutedSyncClient:
    instances: ClassVar[list] = []
    failures: ClassVar[set[str]] = set()

    def __init__(self, provider, model, **kwargs):
        self.provider = provider
        self.model = model
        self.closed = False
        self.__class__.instances.append(self)

    def query(self, prompt, **kwargs):
        if self.provider in self.__class__.failures:
            raise RuntimeError("route failed")
        return LLMResponse(content="ok", provider=self.provider, model=self.model)

    def close(self):
        self.closed = True


class RoutedAsyncClient(RoutedSyncClient):
    async def query(self, prompt, **kwargs):
        if self.provider in self.__class__.failures:
            raise RuntimeError("route failed")
        return LLMResponse(content="ok", provider=self.provider, model=self.model)

    async def close(self):
        self.closed = True


def test_runtime_closes_every_attempt_on_success_and_failure():
    RoutedSyncClient.instances = []
    RoutedSyncClient.failures = {"gemini"}
    runtime = LLMSwap(
        available_providers=["gemini", "openai"],
        client_factory=RoutedSyncClient,
        max_provider_attempts=2,
    )

    assert runtime.run("run").provider == "openai"
    assert len(RoutedSyncClient.instances) == 2
    assert all(client.closed for client in RoutedSyncClient.instances)


def test_async_runtime_closes_every_attempt_on_success_and_failure():
    RoutedAsyncClient.instances = []
    RoutedAsyncClient.failures = {"gemini"}
    runtime = AsyncLLMSwap(
        available_providers=["gemini", "openai"],
        client_factory=RoutedAsyncClient,
        max_provider_attempts=2,
    )

    result = asyncio.run(runtime.run("run"))
    assert result.provider == "openai"
    assert len(RoutedAsyncClient.instances) == 2
    assert all(client.closed for client in RoutedAsyncClient.instances)
