"""Phase 3 migration decisions for providers that intentionally stay native."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from llmswap.async_providers import (
    AsyncAnthropicProvider,
    AsyncGeminiProvider,
    AsyncGroqProvider,
    AsyncOpenAIProvider,
    AsyncSarvamProvider,
)
from llmswap.exceptions import ProviderError
from llmswap.provider_platform.compatibility import SyncOpenAICompatibleClientFacade
from llmswap.provider_platform.presets import get_openai_compatible_preset
from llmswap.providers import GroqProvider, SarvamProvider
from llmswap.tools import Tool
from tests.provider_platform.conformance import OpenAIConformanceServer


def _openai_shaped_response(content: str = "answer") -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=[]),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7),
    )


def test_sync_groq_native_contract_is_frozen_before_any_later_migration() -> None:
    provider = GroqProvider(api_key="g" * 32, model="openai/gpt-oss-120b")
    provider.client = Mock()
    provider.client.chat.completions.create.return_value = _openai_shaped_response()

    response = provider.query("hello")

    assert provider.client.chat.completions.create.call_args.kwargs == {
        "model": "openai/gpt-oss-120b",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 4000,
        "temperature": 0.7,
    }
    assert response.content == "answer"
    assert response.usage == {
        "input_tokens": 11,
        "output_tokens": 7,
        "total_tokens": 18,
    }
    assert response.metadata == {"input_tokens": 11, "output_tokens": 7}


def test_async_groq_native_contract_is_frozen_before_any_later_migration() -> None:
    async def scenario():
        provider = AsyncGroqProvider(api_key="g" * 32, model="openai/gpt-oss-120b")
        provider.client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=AsyncMock(return_value=_openai_shaped_response())
                )
            )
        )
        response = await provider.query("hello")
        return provider, response

    provider, response = asyncio.run(scenario())
    assert provider.client.chat.completions.create.call_args.kwargs == {
        "model": "openai/gpt-oss-120b",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 4000,
        "temperature": 0.7,
    }
    assert response.usage == {
        "input_tokens": 11,
        "output_tokens": 7,
        "total_tokens": 18,
    }


def test_async_native_providers_report_normalized_usage() -> None:
    async def scenario():
        openai = AsyncOpenAIProvider(api_key="o" * 32, model="gpt-test")
        openai.client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=AsyncMock(return_value=_openai_shaped_response())
                )
            )
        )
        anthropic = AsyncAnthropicProvider(api_key="a" * 32, model="claude-test")
        anthropic.client = SimpleNamespace(
            messages=SimpleNamespace(
                create=AsyncMock(
                    return_value=SimpleNamespace(
                        content=[SimpleNamespace(text="answer")],
                        usage=SimpleNamespace(input_tokens=5, output_tokens=3),
                        stop_reason="end_turn",
                    )
                )
            )
        )
        gemini = AsyncGeminiProvider(api_key="g" * 32, model="gemini-test")
        gemini.client = SimpleNamespace(
            aio=SimpleNamespace(
                models=SimpleNamespace(
                    generate_content=AsyncMock(
                        return_value=SimpleNamespace(
                            text="answer",
                            candidates=[
                                SimpleNamespace(
                                    finish_reason=SimpleNamespace(name="STOP")
                                )
                            ],
                            usage_metadata=SimpleNamespace(
                                prompt_token_count=7,
                                candidates_token_count=4,
                                total_token_count=11,
                            ),
                        )
                    )
                )
            )
        )
        return (
            await openai.query("hello"),
            await anthropic.query("hello"),
            await gemini.query("hello"),
        )

    openai_response, anthropic_response, gemini_response = asyncio.run(scenario())
    assert openai_response.usage == {
        "input_tokens": 11,
        "output_tokens": 7,
        "total_tokens": 18,
    }
    assert anthropic_response.usage == {
        "input_tokens": 5,
        "output_tokens": 3,
        "total_tokens": 8,
    }
    assert gemini_response.usage == {
        "input_tokens": 7,
        "output_tokens": 4,
        "total_tokens": 11,
    }


def test_groq_common_adapter_candidate_matches_native_text_and_usage() -> None:
    native = GroqProvider(api_key="g" * 32, model="openai/gpt-oss-120b")
    native.client = Mock()
    native.client.chat.completions.create.return_value = _openai_shaped_response(
        "hello world"
    )
    native_response = native.query("hello")

    with OpenAIConformanceServer(default_scenario="usage_present") as server:
        candidate_preset = replace(
            get_openai_compatible_preset("groq"),
            base_url=server.base_url,
            chat_path="/v1/chat/completions",
            models_path="/v1/models",
            timeout_seconds=2.0,
            connect_timeout_seconds=1.0,
        )
        candidate = GroqProvider(api_key="g" * 32, model="openai/gpt-oss-120b")
        candidate.client = SyncOpenAICompatibleClientFacade(
            candidate_preset, candidate.api_key
        )
        candidate_response = candidate.query("hello")

        tool = Tool(
            name="get_weather",
            description="Get weather",
            parameters={"city": {"type": "string"}},
            required=["city"],
        )
        server.set_scenario("tools_one")
        candidate_tool_response = candidate.chat_with_tools(
            [{"role": "user", "content": "weather"}], [tool]
        )
        candidate.client.close()

    assert candidate_response.content == native_response.content
    assert candidate_response.usage == native_response.usage
    assert candidate_response.metadata == native_response.metadata
    recorded = server.last_request
    assert recorded is not None
    assert recorded.header("authorization") == f"Bearer {'g' * 32}"
    first_request = server.requests[0]
    assert first_request.json() == {
        "model": "openai/gpt-oss-120b",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": False,
        "max_tokens": 4000,
        "temperature": 0.7,
    }
    assert candidate_tool_response.metadata["finish_reason"] == "tool_calls"
    assert candidate_tool_response.metadata["tool_calls"][0].arguments == {
        "city": "Zürich"
    }
    assert recorded.json()["tools"][0]["function"]["name"] == "get_weather"


def test_sync_sarvam_chat_and_translation_remain_separate_capabilities() -> None:
    chat = SarvamProvider(api_key="s" * 32, model="sarvam-105b")
    chat_http = Mock(status_code=200)
    chat_http.json.return_value = {
        "choices": [{"message": {"content": "नमस्ते"}}],
        "usage": {"total_tokens": 3},
    }
    with patch.object(chat._transport, "request", return_value=chat_http) as req:
        chat_response = chat.query("Hello")
    chat_call = req.call_args
    assert chat_call.args == ("POST", "/chat/completions")
    assert chat_call.kwargs["json"] == {
        "model": "sarvam-105b",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 4000,
    }
    assert chat_response.metadata["model_type"] == "chat"

    translation = SarvamProvider(api_key="s" * 32, model="mayura")
    translation_http = Mock(status_code=200)
    translation_http.json.return_value = {"translated_text": "नमस्ते"}
    with patch.object(
        translation._transport, "request", return_value=translation_http
    ) as req:
        translated = translation.query(
            "Hello",
            source_language="en-IN",
            target_language="hi-IN",
            enable_preprocessing=False,
        )
    translation_call = req.call_args
    assert translation_call.args == ("POST", "/translate")
    assert translation_call.kwargs["json"] == {
        "input": "Hello",
        "source_language_code": "en-IN",
        "target_language_code": "hi-IN",
        "model": "mayura",
        "enable_preprocessing": False,
    }
    assert translated.content == "नमस्ते"
    assert translated.metadata["model_type"] == "translation"


def test_async_sarvam_translation_keeps_native_endpoint_and_payload() -> None:
    calls = []

    async def fake_request(method, path, **kwargs):
        calls.append((method, path, kwargs))
        resp = Mock(status_code=200)
        resp.json.return_value = {"translated_text": "வணக்கம்"}
        return resp

    async def scenario():
        provider = AsyncSarvamProvider(api_key="s" * 32, model="mayura")
        with patch.object(provider._transport, "request", side_effect=fake_request):
            return await provider.query(
                "Hello", source_language="en-IN", target_language="ta-IN"
            )

    response = asyncio.run(scenario())
    method, path, kwargs = calls[0]
    assert (method, path) == ("POST", "/translate")
    assert kwargs["json"]["target_language_code"] == "ta-IN"
    assert kwargs["json"]["enable_preprocessing"] is True
    assert response.content == "வணக்கம்"
    assert response.metadata["model_type"] == "translation"


def test_sarvam_rejects_oversized_provider_response_before_json_parsing():
    from llmswap.provider_platform.transport import ResponseTooLargeError

    provider = SarvamProvider(api_key="s" * 32, model="sarvam-105b")
    with (
        patch.object(
            provider._transport,
            "request",
            side_effect=ResponseTooLargeError("Provider response exceeded byte limit"),
        ),
        pytest.raises(ProviderError, match="exceeded"),
    ):
        provider.query("hello")
