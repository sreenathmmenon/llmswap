"""Golden behavior for existing providers migrated during Phase 3."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from llmswap.async_providers import AsyncPerplexityProvider, AsyncXAIProvider
from llmswap.exceptions import (
    AuthenticationError,
    ConfigurationError,
    RateLimitError,
)
from llmswap.providers import PerplexityProvider, XAIProvider
from llmswap.tools import Tool


def _usage(prompt: int = 11, completion: int = 7):
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion)


def _response(
    content="answer",
    *,
    usage=True,
    finish_reason="stop",
    tool_calls=None,
):
    message = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    return SimpleNamespace(
        id="chatcmpl-golden",
        model="provider-returned-model",
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
        usage=_usage() if usage else None,
    )


def _sync_provider(provider_class, *, model):
    provider = provider_class(api_key="k" * 32, model=model)
    provider.client = Mock()
    return provider


def _async_provider(provider_class, *, model):
    provider = provider_class(api_key="k" * 32, model=model)
    provider.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock()))
    )
    return provider


def test_sync_constructor_key_precedence_and_exact_missing_key_errors(monkeypatch):
    monkeypatch.delenv("PERPLEXITY_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("GROK_X_AI_API_KEY", raising=False)

    with pytest.raises(
        ConfigurationError,
        match="PERPLEXITY_API_KEY not found in environment variables",
    ):
        PerplexityProvider()
    with pytest.raises(
        ConfigurationError,
        match="XAI_API_KEY or GROK_X_AI_API_KEY not found",
    ):
        XAIProvider()

    monkeypatch.setenv("PERPLEXITY_API_KEY", "p" * 32)
    monkeypatch.setenv("XAI_API_KEY", "x" * 32)
    monkeypatch.setenv("GROK_X_AI_API_KEY", "g" * 32)
    assert PerplexityProvider().api_key == "p" * 32
    assert XAIProvider().api_key == "x" * 32
    assert XAIProvider(api_key="e" * 32).api_key == "e" * 32


def test_perplexity_query_and_chat_request_and_response_shape():
    provider = _sync_provider(PerplexityProvider, model="sonar/customer:model")
    provider.client.chat.completions.create.return_value = _response()

    query = provider.query("héllo")
    assert provider.client.chat.completions.create.call_args.kwargs == {
        "model": "sonar/customer:model",
        "messages": [{"role": "user", "content": "héllo"}],
        "max_tokens": 4000,
        "temperature": 0.7,
    }
    assert query.content == "answer"
    assert query.provider == "perplexity"
    assert query.model == "sonar/customer:model"
    assert query.usage == {
        "input_tokens": 11,
        "output_tokens": 7,
        "total_tokens": 18,
    }
    assert query.metadata == {"input_tokens": 11, "output_tokens": 7}

    provider.client.reset_mock()
    provider.client.chat.completions.create.return_value = _response(usage=False)
    messages = [
        {"role": "system", "content": "Be precise"},
        {"role": "user", "content": "Question"},
    ]
    chat = provider.chat(messages)
    assert provider.client.chat.completions.create.call_args.kwargs == {
        "model": "sonar/customer:model",
        "messages": messages,
        "max_tokens": 4000,
        "temperature": 0.7,
    }
    assert chat.usage == {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    assert chat.metadata == {"input_tokens": 0, "output_tokens": 0}


def test_xai_query_chat_and_tool_response_shapes_are_frozen():
    provider = _sync_provider(XAIProvider, model="grok/customer:model")
    provider.client.chat.completions.create.return_value = _response(content=None)

    response = provider.query("hello")
    assert provider.client.chat.completions.create.call_args.kwargs == {
        "model": "grok/customer:model",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 4000,
    }
    assert response.content == ""
    assert response.usage == {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "input_tokens": 11,
        "output_tokens": 7,
        "total_tokens": 18,
    }
    assert response.metadata == {}

    provider.client.reset_mock()
    provider.client.chat.completions.create.return_value = _response()
    messages = [{"role": "user", "content": "hello"}]
    provider.chat(messages)
    assert provider.client.chat.completions.create.call_args.kwargs == {
        "model": "grok/customer:model",
        "messages": messages,
        "max_tokens": 1000,
    }

    function = SimpleNamespace(name="weather", arguments='{"city":"Pune"}')
    call = SimpleNamespace(id="call_weather", function=function)
    raw = _response(content=None, finish_reason="tool_calls", tool_calls=[call])
    provider.client.chat.completions.create.return_value = raw
    tool = Tool(
        name="weather",
        description="Get weather",
        parameters={"city": {"type": "string"}},
        required=["city"],
    )
    result = provider.chat_with_tools(messages, [tool])
    request = provider.client.chat.completions.create.call_args.kwargs
    assert request["max_tokens"] == 1000
    assert request["tools"] == [tool.to_openai_format()]
    assert result.content == ""
    assert result.metadata["finish_reason"] == "tool_calls"
    assert result.metadata["raw_response"] is raw
    assert result.metadata["tool_calls"][0].arguments == {"city": "Pune"}


@pytest.mark.parametrize(
    ("message", "exception"),
    [
        ("Error code: 401 - unauthorized", AuthenticationError),
        ("Error code: 429 - rate limit", RateLimitError),
    ],
)
def test_sync_legacy_error_classes_are_preserved(message, exception):
    provider = _sync_provider(PerplexityProvider, model="sonar-pro")
    provider.client.chat.completions.create.side_effect = RuntimeError(message)
    with pytest.raises(exception):
        provider.query("hello")


def test_async_constructor_defaults_and_missing_key_errors(monkeypatch):
    monkeypatch.delenv("PERPLEXITY_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    with pytest.raises(ConfigurationError, match="Perplexity API key required"):
        AsyncPerplexityProvider()
    with pytest.raises(ConfigurationError, match="xAI API key required"):
        AsyncXAIProvider()
    assert AsyncPerplexityProvider(api_key="p" * 32).model == "sonar-pro"
    assert AsyncXAIProvider(api_key="x" * 32).model == "grok-4.7"


def test_async_perplexity_query_shape_and_wire_parameters():
    async def scenario():
        provider = _async_provider(AsyncPerplexityProvider, model="sonar-pro")
        provider.client.chat.completions.create.return_value = _response()
        response = await provider.query("hello")
        return provider, response

    provider, response = asyncio.run(scenario())
    assert provider.client.chat.completions.create.call_args.kwargs == {
        "model": "sonar-pro",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 4000,
        "temperature": 0.7,
    }
    assert response.usage == {
        "input_tokens": 11,
        "output_tokens": 7,
        "total_tokens": 18,
    }
    assert response.metadata == {"input_tokens": 11, "output_tokens": 7}


def test_async_xai_query_and_string_only_stream_contracts():
    async def chunks():
        for content in ("hello ", None, "world"):
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content=content))]
            )

    async def scenario():
        provider = _async_provider(AsyncXAIProvider, model="grok-4.5")
        provider.client.chat.completions.create.return_value = _response(content=None)
        response = await provider.query("hello")
        query_args = provider.client.chat.completions.create.call_args.kwargs
        provider.client.chat.completions.create.reset_mock()
        provider.client.chat.completions.create.return_value = chunks()
        streamed = [item async for item in provider.stream("hello")]
        stream_args = provider.client.chat.completions.create.call_args.kwargs
        return response, query_args, streamed, stream_args

    response, query_args, streamed, stream_args = asyncio.run(scenario())
    assert query_args == {
        "model": "grok-4.5",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 4000,
    }
    assert response.content == ""
    assert response.usage == {
        "input_tokens": 11,
        "output_tokens": 7,
        "total_tokens": 18,
    }
    assert response.metadata == {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "finish_reason": "stop",
    }
    assert streamed == ["hello ", "world"]
    assert stream_args == {
        "model": "grok-4.5",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 4000,
        "stream": True,
    }


def test_async_perplexity_stream_remains_explicitly_unsupported():
    async def scenario():
        provider = AsyncPerplexityProvider(api_key="p" * 32)
        with pytest.raises(NotImplementedError, match="doesn't support streaming"):
            await provider.stream("hello")

    asyncio.run(scenario())
