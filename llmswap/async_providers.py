"""Async provider implementations for llmswap."""

import asyncio
import inspect
import json
import os
import time
from abc import ABC, abstractmethod
from contextlib import suppress
from typing import Any, AsyncIterator, Mapping, Optional

from .capabilities import (
    adapt_anthropic_sdk_kwargs,
    build_anthropic_kwargs,
    build_cohere_kwargs,
    build_gemini_config_kwargs,
    build_ollama_payload_options,
    build_openai_kwargs,
    normalize_reasoning_effort,
    resolve_env_reasoning_effort,
    sanitize_provider_options,
)

from .exceptions import ConfigurationError, ProviderError
from .provider_registry import DEFAULT_PROVIDER_MODELS, resolve_provider_api_key
from .providers import (
    _cohere_token_usage,
    _extract_reasoning_content,
    _response_text,
    _token_count,
    classify_provider_error,
)
from .response import LLMResponse


class AsyncBaseProvider(ABC):
    """Base class for async LLM providers."""

    default_model: str

    def __init__(self, api_key: Optional[str], model: Optional[str]):
        """Initialize provider with API key and model."""
        self.api_key = api_key
        self.model = model or self.default_model
        self.provider_name = (
            self.__class__.__name__.replace("Async", "").replace("Provider", "").lower()
        )

    @abstractmethod
    async def query(self, prompt: str) -> LLMResponse:
        """Send query to LLM provider."""

    @abstractmethod
    def is_available(self) -> bool:
        """Check if provider is available and configured."""

    def stream(self, prompt: str) -> AsyncIterator[str]:
        """Stream response from provider. Override in subclasses that support it."""
        raise NotImplementedError(f"{self.provider_name} doesn't support streaming yet")

    async def close(self) -> None:
        """Close an SDK transport when the provider owns one."""
        client = getattr(self, "client", None)
        close = getattr(client, "aclose", None) or getattr(client, "close", None)
        if close is None:
            return
        result = close()
        if inspect.isawaitable(result):
            await result


def _openai_usage(response) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    input_tokens = _token_count(getattr(usage, "prompt_tokens", 0))
    output_tokens = _token_count(getattr(usage, "completion_tokens", 0))
    reported_total = _token_count(getattr(usage, "total_tokens", 0))
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": reported_total or input_tokens + output_tokens,
    }


class AsyncOpenAIProvider(AsyncBaseProvider):
    """Async provider for OpenAI models."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.default_model = DEFAULT_PROVIDER_MODELS["openai"]

        # Use provided key or get from environment
        if not api_key:
            api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ConfigurationError(
                "OpenAI API key required. Set OPENAI_API_KEY environment variable."
            )

        super().__init__(api_key, model)

        try:
            from openai import AsyncOpenAI

            self.client = AsyncOpenAI(api_key=self.api_key)
        except ImportError:
            raise ConfigurationError(
                "openai package not installed. Run: pip install openai"
            )

    async def query(
        self,
        prompt: str,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> LLMResponse:
        start_time = time.time()
        try:
            req_kwargs = build_openai_kwargs(
                model=self.model,
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
                max_tokens_field="max_completion_tokens",
                provider_name="openai",
            )
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                **req_kwargs,
            )

            latency = time.time() - start_time
            content = _response_text(response.choices[0].message.content)
            usage = _openai_usage(response)

            return LLMResponse(
                content=content,
                provider="openai",
                model=self.model,
                latency=latency,
                usage=usage,
                metadata={
                    "prompt_tokens": usage["input_tokens"],
                    "completion_tokens": usage["output_tokens"],
                    "finish_reason": response.choices[0].finish_reason,
                },
                reasoning_content=_extract_reasoning_content(response, "openai"),
            )
        except Exception as e:
            failure = classify_provider_error("openai", e, self.api_key)
        raise failure from None

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        """Stream response from OpenAI."""
        stream = None
        failure = None
        try:
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=4000,
                stream=True,
            )

            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content

        except asyncio.CancelledError:
            raise
        except Exception as e:
            failure = classify_provider_error("openai", e, self.api_key)
        finally:
            close = getattr(stream, "aclose", None)
            if close is not None:
                with suppress(Exception):
                    await close()
        if failure is not None:
            raise failure from None

    def is_available(self) -> bool:
        return self.api_key is not None


class AsyncAnthropicProvider(AsyncBaseProvider):
    """Async provider for Anthropic Claude models."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.default_model = DEFAULT_PROVIDER_MODELS["anthropic"]

        # Use provided key or get from environment
        if not api_key:
            api_key = os.getenv("ANTHROPIC_API_KEY")

        if not api_key:
            raise ConfigurationError(
                "Anthropic API key required. Set ANTHROPIC_API_KEY environment variable."
            )

        super().__init__(api_key, model)

        try:
            from anthropic import AsyncAnthropic

            self.client = AsyncAnthropic(api_key=self.api_key)
        except ImportError:
            raise ConfigurationError(
                "anthropic package not installed. Run: pip install anthropic"
            )

    async def query(
        self,
        prompt: str,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> LLMResponse:
        start_time = time.time()
        try:
            req_kwargs = build_anthropic_kwargs(
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
            )
            sdk_kwargs = adapt_anthropic_sdk_kwargs(
                self.client.messages.create,
                {
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    **req_kwargs,
                },
            )
            response = await self.client.messages.create(**sdk_kwargs)

            latency = time.time() - start_time
            content = _response_text(response.content)
            input_tokens = _token_count(getattr(response.usage, "input_tokens", 0))
            output_tokens = _token_count(getattr(response.usage, "output_tokens", 0))
            usage = {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            }

            return LLMResponse(
                content=content,
                provider="anthropic",
                model=self.model,
                latency=latency,
                usage=usage,
                metadata={
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "stop_reason": response.stop_reason,
                },
                reasoning_content=_extract_reasoning_content(response, "anthropic"),
            )
        except Exception as e:
            failure = classify_provider_error("anthropic", e, self.api_key)
        raise failure from None

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        """Stream response from Anthropic."""
        failure = None
        try:
            async with self.client.messages.stream(
                model=self.model,
                max_tokens=4000,
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                async for text in stream.text_stream:
                    yield text

        except asyncio.CancelledError:
            raise
        except Exception as e:
            failure = classify_provider_error("anthropic", e, self.api_key)
        if failure is not None:
            raise failure from None

    def is_available(self) -> bool:
        return self.api_key is not None


class AsyncGeminiProvider(AsyncBaseProvider):
    """Async provider for Google Gemini models."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.default_model = DEFAULT_PROVIDER_MODELS["gemini"]

        if not api_key:
            api_key = resolve_provider_api_key("gemini")

        if not api_key:
            raise ConfigurationError(
                "Gemini API key required. Set GOOGLE_API_KEY or GEMINI_API_KEY."
            )

        super().__init__(api_key, model)

        try:
            from google import genai

            self.client = genai.Client(api_key=self.api_key)
        except ImportError:
            raise ConfigurationError(
                "google-genai package not installed. Run: pip install google-genai"
            )

    async def query(
        self,
        prompt: str,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> LLMResponse:
        start_time = time.time()
        try:
            types_module = None
            try:
                from google.genai import types as types_module
            except ImportError:
                types_module = None
            config_kwargs = build_gemini_config_kwargs(
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
                types_module=types_module,
            )
            call_kwargs: dict[str, Any] = {"model": self.model, "contents": prompt}
            if config_kwargs:
                if types_module is not None and hasattr(
                    types_module, "GenerateContentConfig"
                ):
                    call_kwargs["config"] = types_module.GenerateContentConfig(
                        **config_kwargs
                    )
                else:
                    call_kwargs["config"] = config_kwargs
            response = await self.client.aio.models.generate_content(**call_kwargs)

            latency = time.time() - start_time
            content = _response_text(response.text)
            usage_metadata = getattr(response, "usage_metadata", None)
            input_tokens = _token_count(
                getattr(usage_metadata, "prompt_token_count", 0)
            )
            output_tokens = _token_count(
                getattr(usage_metadata, "candidates_token_count", 0)
            )
            reported_total = _token_count(
                getattr(usage_metadata, "total_token_count", 0)
            )
            usage = {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": reported_total or input_tokens + output_tokens,
            }

            return LLMResponse(
                content=content,
                provider="gemini",
                model=self.model,
                latency=latency,
                usage=usage,
                metadata={
                    "finish_reason": (
                        getattr(response.candidates[0].finish_reason, "name", "unknown")
                        if response.candidates
                        else "unknown"
                    ),
                },
                reasoning_content=_extract_reasoning_content(response, "gemini"),
            )
        except Exception as e:
            failure = classify_provider_error("gemini", e, self.api_key)
        raise failure from None

    def is_available(self) -> bool:
        return self.api_key is not None


class AsyncOllamaProvider(AsyncBaseProvider):
    """Async provider for local Ollama models using hardened DNS-pinned HTTP transport."""

    def __init__(
        self, model: Optional[str] = None, url: str = "http://localhost:11434"
    ):
        self.default_model = DEFAULT_PROVIDER_MODELS["ollama"]
        super().__init__(None, model)
        from .provider_platform.transport import (
            AsyncHTTPTransport,
            HTTPTransportConfig,
            validate_endpoint_url,
        )

        self.url = validate_endpoint_url(url.rstrip("/"))
        self._transport = AsyncHTTPTransport(
            HTTPTransportConfig(self.url, timeout_seconds=120.0)
        )

    async def query(
        self,
        prompt: str,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> LLMResponse:
        start_time = time.time()
        try:
            payload: dict[str, Any] = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
            }
            if (
                reasoning_effort is not None
                or max_tokens is not None
                or temperature is not None
                or provider_options is not None
                or resolve_env_reasoning_effort() is not None
            ):
                top_level, options = build_ollama_payload_options(
                    max_tokens=max_tokens,
                    temperature=temperature,
                    reasoning_effort=reasoning_effort,
                    provider_options=provider_options,
                )
                payload["options"] = options
                payload.update(top_level)
            response = await self._transport.request(
                "POST",
                "/api/generate",
                json=payload,
            )
            if response.status_code >= 400:
                raise ProviderError(
                    "ollama", f"Ollama returned HTTP {response.status_code}"
                )
            result = response.json()
            latency = time.time() - start_time
            content = _response_text(result.get("response"))

            return LLMResponse(
                content=content,
                provider="ollama",
                model=self.model,
                latency=latency,
                metadata={
                    "done": result.get("done", False),
                    "context": result.get("context", []),
                },
                reasoning_content=_extract_reasoning_content(result, "ollama"),
            )
        except Exception as e:
            failure = classify_provider_error("ollama", e, self.api_key)
        raise failure from None

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        """Stream response from Ollama."""
        failure = None
        try:
            async with self._transport.stream(
                "POST",
                "/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": True},
            ) as response:
                if response.status_code >= 400:
                    raise ProviderError(
                        "ollama", f"Ollama returned HTTP {response.status_code}"
                    )
                async for line in response.aiter_lines():
                    if line.strip():
                        try:
                            data = json.loads(line)
                            content = _response_text(data.get("response"))
                            if content:
                                yield content
                            if data.get("done", False):
                                break
                        except json.JSONDecodeError:
                            continue

        except asyncio.CancelledError:
            raise
        except Exception as e:
            failure = classify_provider_error("ollama", e, self.api_key)
        if failure is not None:
            raise failure from None

    def is_available(self) -> bool:
        from .provider_registry import probe_ollama

        ok, _status = probe_ollama(self.url, timeout=5.0)
        return ok

    async def close(self) -> None:
        await self._transport.close()


class AsyncCoherProvider(AsyncBaseProvider):
    """Async provider for Cohere Command models."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.default_model = DEFAULT_PROVIDER_MODELS["cohere"]

        if not api_key:
            api_key = os.getenv("COHERE_API_KEY")

        if not api_key:
            raise ConfigurationError(
                "Cohere API key required. Set COHERE_API_KEY environment variable."
            )

        super().__init__(api_key, model)

        try:
            import cohere

            self.client = cohere.AsyncClientV2(api_key=self.api_key)
            self.UserChatMessageV2 = cohere.UserChatMessageV2
        except ImportError:
            raise ConfigurationError(
                "cohere package not installed. Run: pip install cohere"
            )

    async def query(
        self,
        prompt: str,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> LLMResponse:
        start_time = time.time()
        try:
            req_kwargs = build_cohere_kwargs(
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
            )
            response = await self.client.chat(
                model=self.model,
                messages=[self.UserChatMessageV2(content=prompt)],
                **req_kwargs,
            )

            latency = time.time() - start_time
            content = _response_text(response.message.content)
            usage = _cohere_token_usage(response)

            return LLMResponse(
                content=content,
                provider="cohere",
                model=self.model,
                latency=latency,
                usage=usage,
                metadata=usage.copy(),
            )
        except Exception as e:
            failure = classify_provider_error("cohere", e, self.api_key)
        raise failure from None

    def is_available(self) -> bool:
        return self.api_key is not None


class AsyncGroqProvider(AsyncBaseProvider):
    """Async provider for Groq high-performance inference models."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.default_model = DEFAULT_PROVIDER_MODELS["groq"]

        if not api_key:
            api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ConfigurationError(
                "Groq API key required. Set GROQ_API_KEY environment variable."
            )

        super().__init__(api_key, model)

        try:
            from groq import AsyncGroq

            self.client = AsyncGroq(api_key=self.api_key)
        except ImportError:
            raise ConfigurationError(
                "groq package not installed. Run: pip install groq"
            )

    async def query(
        self,
        prompt: str,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> LLMResponse:
        start_time = time.time()
        try:
            req_kwargs = build_openai_kwargs(
                model=self.model,
                max_tokens=max_tokens,
                temperature=0.7 if temperature is None else temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
                max_tokens_field="max_tokens",
                provider_name="groq",
            )
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                **req_kwargs,
            )

            latency = time.time() - start_time
            content = _response_text(response.choices[0].message.content)

            return LLMResponse(
                content=content,
                provider="groq",
                model=self.model,
                latency=latency,
                usage={
                    "input_tokens": (
                        response.usage.prompt_tokens if response.usage else 0
                    ),
                    "output_tokens": (
                        response.usage.completion_tokens if response.usage else 0
                    ),
                },
                metadata={
                    "input_tokens": (
                        response.usage.prompt_tokens if response.usage else 0
                    ),
                    "output_tokens": (
                        response.usage.completion_tokens if response.usage else 0
                    ),
                },
            )
        except Exception as e:
            failure = classify_provider_error("groq", e, self.api_key)
        raise failure from None

    def is_available(self) -> bool:
        return self.api_key is not None


class AsyncPerplexityProvider(AsyncBaseProvider):
    """Async provider for Perplexity online models."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.default_model = DEFAULT_PROVIDER_MODELS["perplexity"]

        if not api_key:
            api_key = os.getenv("PERPLEXITY_API_KEY")

        if not api_key:
            raise ConfigurationError(
                "Perplexity API key required. Set PERPLEXITY_API_KEY environment variable."
            )

        super().__init__(api_key, model)

        from .provider_platform.compatibility import (
            AsyncOpenAICompatibleClientFacade,
        )
        from .provider_platform.presets import get_openai_compatible_preset

        self.client = AsyncOpenAICompatibleClientFacade(
            get_openai_compatible_preset("perplexity"), api_key
        )

    async def query(
        self,
        prompt: str,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> LLMResponse:
        start_time = time.time()
        try:
            req_kwargs = build_openai_kwargs(
                model=self.model,
                max_tokens=max_tokens,
                temperature=0.7 if temperature is None else temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
                max_tokens_field="max_tokens",
                provider_name="perplexity",
            )
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                **req_kwargs,
            )

            latency = time.time() - start_time
            content = _response_text(response.choices[0].message.content)
            metadata = {
                "input_tokens": (response.usage.prompt_tokens if response.usage else 0),
                "output_tokens": (
                    response.usage.completion_tokens if response.usage else 0
                ),
            }
            for field in ("citations", "search_results"):
                if hasattr(response, field):
                    metadata[field] = getattr(response, field)

            return LLMResponse(
                content=content,
                provider="perplexity",
                model=self.model,
                latency=latency,
                usage={
                    "input_tokens": (
                        response.usage.prompt_tokens if response.usage else 0
                    ),
                    "output_tokens": (
                        response.usage.completion_tokens if response.usage else 0
                    ),
                },
                metadata=metadata,
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            failure = classify_provider_error("perplexity", e, self.api_key)
        raise failure from None

    def is_available(self) -> bool:
        return self.api_key is not None

    async def close(self) -> None:
        """Close the reusable provider transport."""
        await self.client.close()


class AsyncWatsonxProvider(AsyncBaseProvider):
    """Async provider for IBM watsonx models."""

    def __init__(
        self,
        api_key: str,
        model: Optional[str] = None,
        project_id: Optional[str] = None,
        url: str = "https://eu-de.ml.cloud.ibm.com",
    ):
        import sys

        if sys.version_info < (3, 10):
            raise ConfigurationError(
                "IBM watsonx requires Python 3.10 or newer; use another "
                "provider on Python 3.9"
            )
        self.default_model = DEFAULT_PROVIDER_MODELS["watsonx"]
        super().__init__(api_key, model)
        self.project_id = project_id
        from .provider_platform.transport import validate_endpoint_url

        self.url = validate_endpoint_url(url)

        # Note: watsonx SDK doesn't have async support yet
        # Execute watsonx sync call in thread executor
        try:
            from ibm_watsonx_ai import Credentials
            from ibm_watsonx_ai.foundation_models import ModelInference
            from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams

            credentials = Credentials(url=self.url, api_key=self.api_key)

            self.model_instance = ModelInference(
                model_id=self.model,
                params={
                    GenParams.DECODING_METHOD: "greedy",
                    GenParams.MAX_NEW_TOKENS: 1000,
                    GenParams.TEMPERATURE: 0.7,
                    GenParams.TOP_P: 1,
                },
                credentials=credentials,
                project_id=self.project_id,
            )
        except ImportError:
            raise ConfigurationError(
                "ibm-watsonx-ai package not installed. Run: pip install ibm-watsonx-ai"
            )

    async def query(self, prompt: str) -> LLMResponse:
        start_time = time.time()
        try:
            # Run in executor since watsonx doesn't have native async support
            loop = asyncio.get_running_loop()
            response = await loop.run_in_executor(
                None, self.model_instance.generate_text, prompt
            )

            latency = time.time() - start_time

            return LLMResponse(
                content=_response_text(response),
                provider="watsonx",
                model=self.model,
                latency=latency,
                metadata={
                    "project_id": self.project_id,
                },
            )
        except Exception as e:
            failure = classify_provider_error("watsonx", e, self.api_key)
        raise failure from None

    def is_available(self) -> bool:
        return self.api_key is not None and self.project_id is not None


class AsyncXAIProvider(AsyncBaseProvider):
    """Async provider for xAI Grok models."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.default_model = DEFAULT_PROVIDER_MODELS["xai"]

        if not api_key:
            api_key = os.getenv("XAI_API_KEY") or os.getenv("GROK_X_AI_API_KEY")

        if not api_key:
            raise ConfigurationError(
                "xAI API key required. Set XAI_API_KEY or GROK_X_AI_API_KEY environment variable."
            )

        super().__init__(api_key, model)

        from .provider_platform.compatibility import (
            AsyncOpenAICompatibleClientFacade,
        )
        from .provider_platform.presets import get_openai_compatible_preset

        self.client = AsyncOpenAICompatibleClientFacade(
            get_openai_compatible_preset("xai"), api_key
        )

    async def query(
        self,
        prompt: str,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> LLMResponse:
        start_time = time.time()
        try:
            req_kwargs = build_openai_kwargs(
                model=self.model,
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
                max_tokens_field="max_tokens",
                provider_name="xai",
            )
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                **req_kwargs,
            )

            latency = time.time() - start_time
            content = _response_text(response.choices[0].message.content)
            usage = _openai_usage(response)

            return LLMResponse(
                content=content,
                provider="xai",
                model=self.model,
                latency=latency,
                usage=usage,
                metadata={
                    "prompt_tokens": usage["input_tokens"],
                    "completion_tokens": usage["output_tokens"],
                    "finish_reason": response.choices[0].finish_reason,
                },
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            failure = classify_provider_error("xai", e, self.api_key)
        raise failure from None

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        """Stream response from xAI."""
        stream = None
        failure = None
        try:
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=4000,
                stream=True,
            )

            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content

        except asyncio.CancelledError:
            raise
        except Exception as e:
            failure = classify_provider_error("xai", e, self.api_key)
        finally:
            close = getattr(stream, "aclose", None)
            if close is not None:
                with suppress(Exception):
                    await close()
        if failure is not None:
            raise failure from None

    def is_available(self) -> bool:
        return self.api_key is not None

    async def close(self) -> None:
        """Close the reusable provider transport."""
        await self.client.close()


class AsyncSarvamProvider(AsyncBaseProvider):
    """Async provider for Sarvam AI models using hardened DNS-pinned HTTP transport."""

    MAX_RESPONSE_BYTES = 10 * 1024 * 1024

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.default_model = DEFAULT_PROVIDER_MODELS["sarvam"]

        if not api_key:
            api_key = os.getenv("SARVAM_API_KEY")

        if not api_key:
            raise ConfigurationError(
                "Sarvam API key required. Set SARVAM_API_KEY environment variable."
            )

        super().__init__(api_key, model)
        self.base_url = "https://api.sarvam.ai/v1"
        from .provider_platform.transport import AsyncHTTPTransport, HTTPTransportConfig

        self._transport = AsyncHTTPTransport(
            HTTPTransportConfig(
                self.base_url,
                timeout_seconds=60.0,
                max_response_bytes=self.MAX_RESPONSE_BYTES,
            ),
            sensitive_values=(str(self.api_key or ""),),
        )

    async def query(self, prompt: str, **kwargs) -> LLMResponse:
        """Query Sarvam AI models asynchronously via hardened HTTP transport."""
        start_time = time.time()

        try:
            if self.model in ["mayura", "sarvam-translate"]:
                path = "/translate"
                endpoint = f"{self.base_url}{path}"
                payload = {
                    "input": prompt,
                    "source_language_code": kwargs.get("source_language", "en-IN"),
                    "target_language_code": kwargs.get("target_language", "hi-IN"),
                    "model": self.model,
                    "enable_preprocessing": kwargs.get("enable_preprocessing", True),
                }
            else:
                path = "/chat/completions"
                endpoint = f"{self.base_url}{path}"
                effort = normalize_reasoning_effort(
                    kwargs.get("reasoning_effort")
                    if kwargs.get("reasoning_effort") is not None
                    else resolve_env_reasoning_effort()
                )
                extra = sanitize_provider_options(
                    kwargs.get("provider_options"), "sarvam"
                )
                payload = {
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": kwargs.get("max_tokens") or 4000,
                }
                if kwargs.get("temperature") is not None:
                    payload["temperature"] = float(kwargs["temperature"])
                if effort is not None and "reasoning_effort" not in extra:
                    payload["reasoning_effort"] = effort
                payload.update(extra)

            api_key = self.api_key
            if api_key is None:
                raise ConfigurationError("Sarvam API key is not configured")
            headers = {
                "api-subscription-key": api_key,
                "Content-Type": "application/json",
            }

            response = await self._transport.request(
                "POST",
                path,
                headers=headers,
                json=payload,
            )
            if response.status_code >= 400:
                raise ProviderError(
                    "sarvam", f"Sarvam returned HTTP {response.status_code}"
                )
            result = response.json()
            if not isinstance(result, dict):
                raise ProviderError(
                    "sarvam", "Provider returned an invalid JSON object"
                )

            latency = time.time() - start_time

            if self.model in ["mayura", "sarvam-translate"]:
                content = _response_text(result.get("translated_text"))
            else:
                content = _response_text(
                    result.get("choices", [{}])[0].get("message", {}).get("content")
                )
            if not content.strip():
                raise ProviderError("sarvam", "Provider returned an empty response")

            raw_usage = result.get("usage")
            usage = raw_usage if isinstance(raw_usage, dict) else {}

            return LLMResponse(
                content=content,
                provider="sarvam",
                model=self.model,
                latency=latency,
                usage=usage,
                metadata={
                    "endpoint": endpoint,
                    "model_type": (
                        "translation"
                        if self.model in ["mayura", "sarvam-translate"]
                        else "chat"
                    ),
                },
            )
        except Exception as e:
            failure = classify_provider_error("sarvam", e, self.api_key)
        raise failure from None

    def stream(self, prompt: str) -> AsyncIterator[str]:
        """Sarvam AI currently does not support streaming."""
        raise ProviderError("sarvam", "Streaming not supported by Sarvam AI")

    def is_available(self) -> bool:
        return self.api_key is not None

    async def close(self) -> None:
        await self._transport.close()


AsyncCohereProvider = AsyncCoherProvider
