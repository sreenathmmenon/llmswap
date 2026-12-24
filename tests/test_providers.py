import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from llmswap.async_providers import (
    AsyncOpenAIProvider,
    AsyncPerplexityProvider,
    AsyncWatsonxProvider,
)
from llmswap.exceptions import (
    AuthenticationError,
    ConfigurationError,
    InvalidRequestError,
)
from llmswap.exceptions import TimeoutError as LLMSwapTimeoutError
from llmswap.provider_platform.adapters.base import AdapterError
from llmswap.provider_platform.contracts import ErrorCategory, NormalizedError
from llmswap.providers import (
    AnthropicProvider,
    GeminiProvider,
    OllamaProvider,
    OpenAIProvider,
    SarvamProvider,
    WatsonxProvider,
    classify_and_raise_error,
)
from llmswap.tools import Tool


def test_anthropic_provider_initialization():
    """Test Anthropic provider initialization (Nov 2025 models)"""
    provider = AnthropicProvider(api_key="a" * 32)
    assert provider.api_key == "a" * 32
    assert provider.model is None  # No default when not specified


def test_openai_provider_initialization():
    """Test OpenAI provider initialization (Nov 2025 models)"""
    provider = OpenAIProvider(api_key="o" * 32)
    assert provider.api_key == "o" * 32
    assert provider.model is None  # No default when not specified


def test_gemini_provider_initialization():
    """Test Gemini provider initialization (Nov 2025 models)"""
    provider = GeminiProvider(api_key="g" * 32)
    assert provider.api_key == "g" * 32
    assert provider.model is None  # No default when not specified


def test_gemini_provider_accepts_google_api_key_alias(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "g" * 32)

    provider = GeminiProvider()

    assert provider.api_key == "g" * 32


def test_ollama_provider_initialization():
    """Test Ollama provider initialization"""
    provider = OllamaProvider()
    assert provider.model is None  # No default when not specified


def test_watsonx_fails_clearly_on_python_39(monkeypatch):
    class Python39(tuple):
        major = 3
        minor = 9

    monkeypatch.setattr(sys, "version_info", Python39((3, 9, 0)))

    with pytest.raises(ConfigurationError, match="Python 3.10"):
        WatsonxProvider(api_key="w" * 32, project_id="project")
    with pytest.raises(ConfigurationError, match="Python 3.10"):
        AsyncWatsonxProvider(api_key="w" * 32, project_id="project")


def test_anthropic_provider_custom_model():
    """Test Anthropic provider with current Sonnet model"""
    provider = AnthropicProvider(api_key="a" * 32, model="claude-sonnet-5")
    assert provider.model == "claude-sonnet-5"


def test_openai_provider_custom_model():
    """Test OpenAI provider with current flagship model"""
    provider = OpenAIProvider(api_key="o" * 32, model="gpt-5.6")
    assert provider.model == "gpt-5.6"


def test_provider_query_method_exists():
    """Test that all providers have query method"""
    providers = [
        AnthropicProvider(api_key="a" * 32),
        OpenAIProvider(api_key="o" * 32),
        GeminiProvider(api_key="g" * 32),
        OllamaProvider(),
    ]

    for provider in providers:
        assert hasattr(provider, "query")
        assert callable(provider.query)


def test_openai_current_models_use_completion_token_parameter():
    provider = OpenAIProvider(api_key="o" * 32, model="gpt-5.6")
    provider.client = Mock()
    provider.client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")
        ],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
    )

    provider.query("hello")

    kwargs = provider.client.chat.completions.create.call_args.kwargs
    assert kwargs["max_completion_tokens"] == 4000
    assert "max_tokens" not in kwargs


def test_openai_gpt5_tool_calls_do_not_force_disable_reasoning():
    provider = OpenAIProvider(api_key="o" * 32, model="gpt-5.6")
    provider.client = Mock()
    provider.client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="ok", tool_calls=[]),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
    )
    tool = Tool(
        name="list_files",
        description="List files",
        parameters={},
    )

    provider.chat_with_tools([{"role": "user", "content": "list files"}], [tool])

    kwargs = provider.client.chat.completions.create.call_args.kwargs
    assert "reasoning_effort" not in kwargs


def test_invalid_request_error_is_not_misclassified_as_authentication():
    error = Exception(
        "Error code: 400 - {'error': {'type': 'invalid_request_error', "
        "'message': 'Function tools are not supported'}}"
    )

    with pytest.raises(InvalidRequestError):
        classify_and_raise_error("openai", error, "o" * 32)


def test_gemini_invalid_key_preserves_google_http_status():
    error = Exception("API key not valid: API_KEY_INVALID")
    error.code = 400

    with pytest.raises(AuthenticationError) as caught:
        classify_and_raise_error("gemini", error, "g" * 32)

    assert caught.value.status_code == 400
    assert "GOOGLE_API_KEY" in str(caught.value)


def test_sync_provider_error_drops_raw_exception_chain_and_secret():
    secret = "sk-proj-abcdefghijklmnopqrstuvwxyz123456"
    provider = OpenAIProvider(api_key="o" * 32, model="gpt-5.6")
    provider.client = Mock()
    provider.client.chat.completions.create.side_effect = RuntimeError(
        f"raw provider body {secret}"
    )

    with pytest.raises(Exception) as caught:
        provider.query("hello")

    assert secret not in str(caught.value)
    assert caught.value.__context__ is None
    assert caught.value.__cause__ is None


def test_async_provider_has_typed_error_parity_without_raw_chain():
    async def scenario():
        provider = object.__new__(AsyncPerplexityProvider)
        provider.api_key = "p" * 32
        provider.model = "sonar-pro"
        create = AsyncMock(
            side_effect=AdapterError(
                NormalizedError(
                    category=ErrorCategory.AUTHENTICATION,
                    safe_message="Authentication rejected",
                    retryable=False,
                    status_code=401,
                )
            )
        )
        provider.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        with pytest.raises(AuthenticationError) as caught:
            await provider.query("hello")
        return caught.value

    failure = asyncio.run(scenario())
    assert failure.status_code == 401
    assert failure.__context__ is None
    assert failure.__cause__ is None


def test_async_openai_stream_closes_underlying_stream_after_early_close():
    class Stream:
        def __init__(self):
            self.closed = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            return SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="chunk"))]
            )

        async def aclose(self):
            self.closed = True

    async def scenario():
        stream = Stream()
        provider = object.__new__(AsyncOpenAIProvider)
        provider.api_key = "o" * 32
        provider.model = "gpt-5.6"
        provider.client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=AsyncMock(return_value=stream))
            )
        )
        output = provider.stream("hello")
        assert await output.__anext__() == "chunk"
        await output.aclose()
        return stream.closed

    assert asyncio.run(scenario()) is True


def test_gemini_uses_google_genai_models_api():
    provider = GeminiProvider(api_key="g" * 32, model="gemini-3.6-flash")
    provider.client = Mock()
    provider.client.models.generate_content.return_value = SimpleNamespace(
        text="ok", usage_metadata=None
    )

    response = provider.query("hello")

    assert response.content == "ok"
    provider.client.models.generate_content.assert_called_once_with(
        model="gemini-3.6-flash", contents="hello"
    )


def test_sarvam_disables_reasoning_by_default_to_preserve_visible_answer():
    provider = SarvamProvider(api_key="s" * 32, model="sarvam-105b")
    payload = {
        "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
    }
    http_response = Mock(status_code=200)
    http_response.json.return_value = payload

    with patch.object(
        provider._transport, "request", return_value=http_response
    ) as req:
        response = provider.query("Say OK")

    assert response.content == "OK"
    assert response.usage["total_tokens"] == 3
    assert "reasoning_effort" not in req.call_args.kwargs["json"]
    assert provider._transport.config.timeout_seconds == 60.0


def test_sarvam_enforces_total_deadline_when_http_call_ignores_timeout():
    from llmswap.provider_platform.transport import TransportTimeoutError

    provider = SarvamProvider(api_key="s" * 32, model="sarvam-105b")
    provider.REQUEST_TIMEOUT_SECONDS = 0.02

    with patch.object(
        provider._transport,
        "request",
        side_effect=TransportTimeoutError(
            "Provider request exceeded its total deadline"
        ),
    ):
        with pytest.raises(LLMSwapTimeoutError, match="total deadline"):
            provider.query("Say OK")


def test_sarvam_timeout_workers_are_capacity_bounded_until_they_exit():
    provider = SarvamProvider(api_key="s" * 32, model="sarvam-105b")
    for _ in range(provider.MAX_CONCURRENT_WORKERS):
        assert provider._worker_slots.acquire(blocking=False)
    try:
        with pytest.raises(Exception, match="capacity is exhausted"):
            provider.query("Say OK")
    finally:
        for _ in range(provider.MAX_CONCURRENT_WORKERS):
            provider._worker_slots.release()


def test_sarvam_allows_callers_to_enable_reasoning():
    provider = SarvamProvider(api_key="s" * 32, model="sarvam-105b")
    http_response = Mock(status_code=200)
    http_response.json.return_value = {
        "choices": [{"message": {"content": "Reasoned answer"}}]
    }

    with patch.object(
        provider._transport, "request", return_value=http_response
    ) as req:
        provider.chat(
            [{"role": "user", "content": "Solve this"}], reasoning_effort="high"
        )

    assert req.call_args.kwargs["json"]["reasoning_effort"] == "high"


def test_sarvam_rejects_empty_visible_response():
    provider = SarvamProvider(api_key="s" * 32, model="sarvam-105b")
    http_response = Mock(status_code=200)
    http_response.json.return_value = {
        "choices": [
            {
                "message": {"content": None, "reasoning_content": "hidden"},
                "finish_reason": "length",
            }
        ]
    }

    with patch.object(provider._transport, "request", return_value=http_response):
        with pytest.raises(Exception, match="empty response"):
            provider.query("Say OK")
