import asyncio
import os
import threading
from unittest.mock import Mock

import pytest

from llmswap import AsyncLLMClient, LLMClient
from llmswap.exceptions import ConfigurationError
from llmswap.response import LLMResponse


class CountingChatProvider:
    model = "test-chat-model"

    def __init__(self):
        self.calls = 0

    def chat(self, messages):
        self.calls += 1
        return LLMResponse(
            content=f"answer-{self.calls}",
            provider="openai",
            model=self.model,
            metadata={"conversation_size": len(messages)},
            usage={"total_tokens": self.calls},
        )


def cached_chat_client(monkeypatch):
    provider = CountingChatProvider()
    monkeypatch.setattr(
        LLMClient,
        "_initialize_provider",
        lambda self, provider_name, model=None, api_key=None: provider,
    )
    client = LLMClient(provider="openai", cache_enabled=True, workspace_enabled=False)
    return client, provider


def test_client_initialization():
    """Test that client can be initialized"""
    if not any(
        [
            os.getenv("ANTHROPIC_API_KEY"),
            os.getenv("OPENAI_API_KEY"),
            os.getenv("GEMINI_API_KEY"),
        ]
    ):
        pytest.skip("No API keys available")
    client = LLMClient()
    assert client is not None


def test_client_with_specific_provider():
    """Test client with specific provider"""
    client = LLMClient(provider="openai", api_key="o" * 32)
    assert client.get_current_provider() == "openai"


def test_client_provider_detection(setup_anthropic_env):
    """Test automatic provider detection"""
    client = LLMClient()
    assert client.get_current_provider() == "anthropic"


def test_sync_auto_detection_closes_rejected_provider(monkeypatch):
    rejected = Mock()
    rejected.is_available.return_value = False
    winner = Mock()
    winner.is_available.return_value = True
    providers = iter([rejected, winner])
    monkeypatch.setattr(
        LLMClient,
        "_initialize_provider",
        lambda self, provider_name, model=None, api_key=None: next(providers),
    )

    client = LLMClient(provider="auto", workspace_enabled=False)

    rejected.close.assert_called_once_with()
    winner.close.assert_not_called()
    client.close()
    winner.close.assert_called_once_with()


def test_async_auto_detection_closes_rejected_provider(monkeypatch):
    rejected_closed = threading.Event()

    class Rejected:
        def is_available(self):
            return False

        async def close(self):
            rejected_closed.set()

    class Winner:
        def __init__(self):
            self.closed = 0
            self.model = "winner-model"

        def is_available(self):
            return True

        async def close(self):
            self.closed += 1

    winner = Winner()
    providers = iter([Rejected(), winner])
    monkeypatch.setattr(
        AsyncLLMClient,
        "_initialize_provider",
        lambda self, provider_name, model=None, api_key=None: next(providers),
    )

    async def scenario():
        client = AsyncLLMClient(provider="auto", workspace_enabled=False)

        assert await asyncio.to_thread(rejected_closed.wait, 1)
        assert winner.closed == 0
        await client.close()
        assert winner.closed == 1

    asyncio.run(scenario())


def test_client_provider_switching():
    """Test switching between providers"""
    client = LLMClient(provider="openai", api_key="o" * 32)
    assert client.get_current_provider() == "openai"

    client.set_provider("gemini", api_key="g" * 32)
    assert client.get_current_provider() == "gemini"


def test_client_fallback_disabled():
    """Test client with fallback disabled"""
    if not any(
        [
            os.getenv("ANTHROPIC_API_KEY"),
            os.getenv("OPENAI_API_KEY"),
            os.getenv("GEMINI_API_KEY"),
        ]
    ):
        pytest.skip("No API keys available")
    client = LLMClient(fallback=False)
    assert client.fallback_enabled is False


def test_list_available_providers(setup_anthropic_env, setup_openai_env):
    """Test listing available providers"""
    client = LLMClient()
    providers = client.list_available_providers()
    assert "anthropic" in providers
    assert "openai" in providers


def test_is_provider_available():
    """Test checking provider availability"""
    if not any(
        [
            os.getenv("ANTHROPIC_API_KEY"),
            os.getenv("OPENAI_API_KEY"),
            os.getenv("GEMINI_API_KEY"),
        ]
    ):
        pytest.skip("No API keys available")
    client = LLMClient(provider="openai", api_key="o" * 32)
    assert client.is_provider_available("openai") == True


def test_no_providers_error(mock_env_vars, monkeypatch):
    """Test error when no providers available"""
    monkeypatch.setattr(
        "llmswap.providers.OllamaProvider.is_available", lambda self: False
    )
    with pytest.raises(ConfigurationError):
        client = LLMClient()
        client.query("test")


def test_client_with_custom_model():
    """Test client with custom model"""
    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OpenAI API key not available")
    client = LLMClient(provider="openai", api_key="o" * 32, model="gpt-4")
    # Client created successfully with custom model
    assert client is not None


def test_chat_session_cost_uses_estimator_argument_order(monkeypatch, tmp_path):
    """Regression: token counts must not be passed as the provider name."""
    monkeypatch.setenv("HOME", str(tmp_path))

    class OpenAIProvider:
        model = "gpt-5.6"

        def chat(self, messages):
            return LLMResponse(
                content="answer",
                provider="openai",
                model=self.model,
                usage={"prompt_tokens": 100, "completion_tokens": 50},
            )

    client = LLMClient(
        provider="openai",
        api_key="o" * 32,
        model="gpt-5.6",
        analytics_enabled=True,
        workspace_enabled=False,
    )
    client.current_provider = OpenAIProvider()
    client.start_chat_session()

    response = client.chat("hello")

    assert response.content == "answer"
    assert client.get_session_tokens() == 150


def test_chat_cache_returns_an_isolated_hit(monkeypatch):
    client, provider = cached_chat_client(monkeypatch)

    first = client.chat("hello")
    first.metadata["mutated"] = True
    second = client.chat("hello")

    assert provider.calls == 1
    assert second.content == "answer-1"
    assert second.from_cache is True
    assert "mutated" not in second.metadata


def test_chat_cache_bypass_refreshes_the_cached_response(monkeypatch):
    client, provider = cached_chat_client(monkeypatch)

    assert client.chat("hello").content == "answer-1"
    assert client.chat("hello", cache_bypass=True).content == "answer-2"
    refreshed = client.chat("hello")

    assert provider.calls == 2
    assert refreshed.content == "answer-2"
    assert refreshed.from_cache is True


def test_chat_cache_ttl_expires(monkeypatch):
    import llmswap.cache as cache_module

    clock = [100.0]
    monkeypatch.setattr(cache_module.time, "monotonic", lambda: clock[0])
    client, provider = cached_chat_client(monkeypatch)

    assert client.chat("hello", cache_ttl=2).content == "answer-1"
    clock[0] = 101.0
    assert client.chat("hello").from_cache is True
    clock[0] = 103.0
    expired = client.chat("hello")

    assert provider.calls == 2
    assert expired.content == "answer-2"
    assert expired.from_cache is False


def test_chat_cache_isolates_complete_conversation_history(monkeypatch):
    client, provider = cached_chat_client(monkeypatch)
    first_history = [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "first context"},
        {"role": "user", "content": "continue"},
    ]
    second_history = [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "different context"},
        {"role": "user", "content": "continue"},
    ]

    assert client.chat(first_history).content == "answer-1"
    assert client.chat(second_history).content == "answer-2"
    assert client.chat(first_history).from_cache is True

    assert provider.calls == 2


def test_chat_cache_does_not_replay_actionable_tool_calls(monkeypatch):
    class ToolCallProvider(CountingChatProvider):
        def chat(self, messages):
            self.calls += 1
            return LLMResponse(
                content="",
                provider="openai",
                model=self.model,
                metadata={
                    "tool_calls": [{"id": f"call-{self.calls}", "name": "write_record"}]
                },
            )

    provider = ToolCallProvider()
    monkeypatch.setattr(
        LLMClient,
        "_initialize_provider",
        lambda self, provider_name, model=None, api_key=None: provider,
    )
    client = LLMClient(provider="openai", cache_enabled=True, workspace_enabled=False)

    first = client.chat("write this")
    second = client.chat("write this")

    assert provider.calls == 2
    assert first.tool_calls[0]["id"] == "call-1"
    assert second.tool_calls[0]["id"] == "call-2"
    assert second.from_cache is False


def test_public_analytics_methods_forward_window_and_export(tmp_path):
    tracker = Mock()
    tracker.get_cost_analysis.return_value = {"period": {"days": 7}}
    tracker.export_usage_report.return_value = "exported"
    client = object.__new__(LLMClient)
    client._analytics_enabled = True
    client._usage_tracker = tracker

    assert client.get_cost_breakdown(days=7) == {"period": {"days": 7}}
    assert client.export_analytics(str(tmp_path / "report.json"), "json", 14) == (
        "exported"
    )
    tracker.get_cost_analysis.assert_called_once_with(7)
    tracker.export_usage_report.assert_called_once_with(
        str(tmp_path / "report.json"), "json", 14
    )
