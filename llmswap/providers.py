"""LLM provider implementations."""

import os
import threading
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Mapping, Optional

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

from .exceptions import (
    AuthenticationError,
    ConfigurationError,
    InvalidRequestError,
    ProviderError,
    QuotaExceededError,
    RateLimitError,
    TimeoutError,
)
from .provider_registry import (
    get_provider_credential_env_label,
    resolve_provider_api_key,
)
from .response import LLMResponse

_SARVAM_GLOBAL_WORKER_SLOTS = threading.BoundedSemaphore(16)


def _require_model(model: Optional[str], provider_name: str) -> str:
    """Return a configured model or fail before entering a provider SDK."""
    if not isinstance(model, str) or not model.strip():
        raise ConfigurationError(
            f"A model is required for the {provider_name} provider."
        )
    return model


def _response_text(content: object) -> str:
    """Extract only explicit text from provider response content.

    Several SDKs represent content as a nullable string or a heterogeneous list
    of text, reasoning, and tool blocks.  Tool/reasoning payloads must not be
    stringified into a customer-facing answer, so only ``text`` fields are used.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        text = content.get("text")
        return text if isinstance(text, str) else ""
    if isinstance(content, (list, tuple)):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
                continue
            if isinstance(block, dict):
                text = block.get("text")
            else:
                text = getattr(block, "text", None)
            if isinstance(text, str):
                parts.append(text)
        return "".join(parts)
    text = getattr(content, "text", None)
    return text if isinstance(text, str) else ""


def _extract_reasoning_content(response: object, provider_name: str) -> Optional[str]:
    """Extract provider-specific reasoning or thinking traces without altering answer text."""
    parts: list[str] = []
    if provider_name == "anthropic":
        content = getattr(response, "content", None)
        if isinstance(content, (list, tuple)):
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "thinking" and isinstance(
                        block.get("thinking"), str
                    ):
                        parts.append(block["thinking"])
                elif getattr(block, "type", None) == "thinking":
                    thinking = getattr(block, "thinking", None)
                    if isinstance(thinking, str):
                        parts.append(thinking)
    elif provider_name == "gemini":
        candidates = getattr(response, "candidates", None)
        if isinstance(candidates, (list, tuple)) and candidates:
            content_obj = getattr(candidates[0], "content", None)
            cand_parts = getattr(content_obj, "parts", None)
            if isinstance(cand_parts, (list, tuple)):
                for part in cand_parts:
                    is_thought = (
                        part.get("thought", False)
                        if isinstance(part, dict)
                        else getattr(part, "thought", False)
                    )
                    if is_thought:
                        text = (
                            part.get("text")
                            if isinstance(part, dict)
                            else getattr(part, "text", None)
                        )
                        if isinstance(text, str) and text:
                            parts.append(text)
    elif provider_name == "ollama":
        if isinstance(response, dict):
            thinking = response.get("thinking")
            if not isinstance(thinking, str):
                msg = response.get("message")
                if isinstance(msg, dict):
                    thinking = msg.get("thinking")
            if isinstance(thinking, str) and thinking:
                parts.append(thinking)
    elif provider_name in {"openai", "xai", "groq", "perplexity", "sarvam"}:
        # Chat Completions shape: choices[0].message.reasoning_content / .reasoning
        choices = getattr(response, "choices", None)
        if isinstance(choices, (list, tuple)) and choices:
            msg = getattr(choices[0], "message", None)
            for attr in ("reasoning_content", "reasoning"):
                val = getattr(msg, attr, None)
                if isinstance(val, str) and val:
                    parts.append(val)
                    break
        # OpenAI / xAI Responses API shape: output items with type == "reasoning"
        output_items = getattr(response, "output", None)
        if isinstance(output_items, (list, tuple)):
            for item in output_items:
                item_type = (
                    item.get("type")
                    if isinstance(item, dict)
                    else getattr(item, "type", None)
                )
                if item_type == "reasoning":
                    summaries = (
                        item.get("summary")
                        if isinstance(item, dict)
                        else getattr(item, "summary", None)
                    )
                    if isinstance(summaries, (list, tuple)):
                        for summary in summaries:
                            text = (
                                summary.get("text")
                                if isinstance(summary, dict)
                                else getattr(summary, "text", None)
                            )
                            if isinstance(text, str) and text:
                                parts.append(text)
        # Raw dict fallback (e.g., Sarvam JSON)
        if not parts and isinstance(response, dict):
            raw_choices = response.get("choices")
            if isinstance(raw_choices, list) and raw_choices:
                msg = raw_choices[0].get("message", {})
                if isinstance(msg, dict):
                    for key in ("reasoning_content", "reasoning"):
                        val = msg.get(key)
                        if isinstance(val, str) and val:
                            parts.append(val)
                            break
    joined = "\n".join(p for p in parts if p)
    return joined if joined else None


def _token_count(value: object) -> int:
    """Normalize an SDK token counter without accepting booleans/negatives."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, float) and value.is_integer():
        return max(0, int(value))
    return 0


def _openai_token_usage(response: object) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    return {
        "prompt_tokens": _token_count(getattr(usage, "prompt_tokens", 0)),
        "completion_tokens": _token_count(getattr(usage, "completion_tokens", 0)),
    }


def _cohere_token_usage(response: object) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    billed_units = getattr(usage, "billed_units", None)
    return {
        "input_tokens": _token_count(getattr(billed_units, "input_tokens", 0)),
        "output_tokens": _token_count(getattr(billed_units, "output_tokens", 0)),
    }


def _safe_status_code(value: object) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
        return value
    return None


def _safe_retry_after(value: object) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and 0 <= value <= 86_400:
        return int(value)
    return None


def _rate_limit_error(provider_name: str, retry_after: object) -> RateLimitError:
    message = "Rate limit exceeded. Wait before retrying or switch providers."
    retry_seconds = _safe_retry_after(retry_after)
    if retry_seconds is None:
        return RateLimitError(provider_name, message)
    return RateLimitError(provider_name, message, retry_after=retry_seconds)


def _generic_provider_error(
    provider_name: str, status_code: object = None
) -> ProviderError:
    message = "Provider request failed. Retry or switch providers."
    public_status = _safe_status_code(status_code)
    if public_status is None:
        return ProviderError(provider_name, message, error_type="unknown")
    return ProviderError(
        provider_name,
        message,
        error_type="unknown",
        status_code=public_status,
    )


_TRUSTED_LOCAL_PROVIDER_MESSAGES = frozenset(
    {
        "Translation models do not support chat method",
        "Request worker capacity is exhausted; wait for timed-out requests to finish",
        "Global Sarvam request capacity is exhausted; retry later",
        "Request did not complete",
        "Request failed without an exception",
        "Provider returned an invalid JSON object",
        "Provider response exceeded 10 MiB",
        "Provider returned an empty response",
        "Streaming not supported by Sarvam AI",
    }
)


def _trusted_local_message(error: ProviderError) -> Optional[str]:
    """Return only messages authored locally, never provider-supplied text."""
    message = getattr(error, "safe_message", None)
    if isinstance(message, str) and message in _TRUSTED_LOCAL_PROVIDER_MESSAGES:
        return message
    if isinstance(error, TimeoutError) and isinstance(message, str):
        if message.startswith("Request exceeded the ") and message.endswith(
            "s total deadline"
        ):
            return "Request exceeded the configured total deadline"
        if message == "Response exceeded the total deadline":
            return message
    return None


def clean_api_key(api_key: Optional[str]) -> Optional[str]:
    """Clean API key by removing quotes, whitespace, and invalid characters."""
    if not api_key:
        return api_key

    # Strip whitespace
    api_key = api_key.strip()

    # Remove all non-ASCII characters (API keys are ASCII only)
    # This removes Unicode quotes and any other invalid characters
    api_key = api_key.encode("ascii", errors="ignore").decode("ascii")

    # Remove any remaining ASCII quotes and whitespace
    api_key = api_key.strip().strip('"').strip("'").strip()

    return api_key


def validate_api_key(api_key: Optional[str], provider_name: str) -> None:
    """
    Validate API key format and basic checks before making API calls.

    Args:
        api_key: The API key to validate
        provider_name: Name of the provider (for error messages)

    Raises:
        AuthenticationError: If API key is invalid or improperly formatted
    """
    try:
        credential_label = get_provider_credential_env_label(provider_name)
    except KeyError:
        credential_label = f"{provider_name.upper()}_API_KEY"

    if not api_key:
        raise AuthenticationError(
            provider_name,
            f"{credential_label} not found or empty. "
            f"Set the environment variable or pass api_key parameter.",
        )

    # Check minimum length (most API keys are at least 20 chars)
    if len(api_key) < 20:
        raise AuthenticationError(
            provider_name,
            f"API key appears invalid (too short: {len(api_key)} chars). "
            f"Check your {credential_label}.",
        )

    # Check for common placeholder/invalid values without false positives on real keys
    invalid_patterns = (
        "your_api_key",
        "your-api-key",
        "test_key",
        "placeholder",
        "sk-test",
        "demo_key",
        "changeme",
    )
    api_key_lower = api_key.lower()
    for pattern in invalid_patterns:
        if pattern in api_key_lower:
            raise AuthenticationError(
                provider_name,
                f"API key appears to be a placeholder or test value. "
                f"Please set a valid {credential_label}.",
            )


def classify_provider_error(
    provider_name: str, error: Exception, api_key: Optional[str] = None
) -> ProviderError:
    """Build a secret-safe public exception without retaining ``error``.

    Callers must leave the provider SDK's ``except`` block before raising the
    returned exception. Python automatically attaches the active exception as
    ``__context__`` even when ``raise ... from None`` is used, so raising here
    would make the raw provider response reachable to traceback collectors.

    Works for ALL providers (Anthropic, OpenAI, Gemini, Groq, Cohere,
    Perplexity, WatsonX, xAI, Ollama, Sarvam).

    Args:
        provider_name: Name of the provider (e.g., "anthropic", "openai")
        error: The original exception from any provider
        api_key: API key to remove from error messages (security)
    """
    if isinstance(error, ProviderError):
        local_message = _trusted_local_message(error)
        if isinstance(error, RateLimitError):
            return _rate_limit_error(provider_name, error.retry_after)
        if isinstance(error, AuthenticationError):
            return AuthenticationError(
                provider_name,
                "Authentication failed. Check your API key is valid and active.",
                status_code=_safe_status_code(error.status_code),
            )
        if isinstance(error, TimeoutError):
            return TimeoutError(
                provider_name,
                local_message or "Request timed out. Check your network or try again.",
            )
        if isinstance(error, InvalidRequestError):
            return InvalidRequestError(
                provider_name,
                "Invalid request. Check request parameters and model compatibility.",
            )
        if isinstance(error, QuotaExceededError):
            return QuotaExceededError(
                provider_name, "API quota exceeded. Check your account limits."
            )
        if local_message is not None:
            error_type = "capacity" if error.error_type == "capacity" else "unknown"
            public_status = _safe_status_code(error.status_code)
            if public_status is None:
                return ProviderError(
                    provider_name, local_message, error_type=error_type
                )
            return ProviderError(
                provider_name,
                local_message,
                error_type=error_type,
                status_code=public_status,
            )
        return _generic_provider_error(provider_name, error.status_code)

    # Providers migrated to the normalized adapter already carry a classified,
    # secret-safe error.  Preserve LLMSwap's established public exception
    # classes without re-classifying raw provider text.
    from .provider_platform.adapters.base import AdapterError
    from .provider_platform.contracts import ErrorCategory

    if isinstance(error, AdapterError):
        normalized = error.error
        if normalized.category in {
            ErrorCategory.AUTHENTICATION,
            ErrorCategory.PERMISSION,
        }:
            return AuthenticationError(
                provider_name,
                "Authentication failed. Check your API key is valid and active.",
                status_code=normalized.status_code,
            )
        if normalized.category is ErrorCategory.RATE_LIMIT:
            return _rate_limit_error(provider_name, normalized.retry_after_seconds)
        if normalized.category in {
            ErrorCategory.TIMEOUT,
            ErrorCategory.NETWORK,
        }:
            return TimeoutError(
                provider_name, "Request timed out. Check your network or try again."
            )
        if normalized.category in {
            ErrorCategory.INVALID_REQUEST,
        }:
            return InvalidRequestError(
                provider_name,
                "Invalid request. Check request parameters and model compatibility.",
            )
        return _generic_provider_error(provider_name, normalized.status_code)

    try:
        error_text = str(error).lower()
    except Exception:
        error_text = ""
    try:
        response = getattr(error, "response", None)
        response_status = getattr(response, "status_code", None)
        error_status = getattr(error, "status_code", None)
        error_code = getattr(error, "code", None)
    except Exception:
        response_status = error_status = error_code = None
    raw_status_code = response_status or error_status or error_code
    status_code = _safe_status_code(raw_status_code)

    # Extract retry-after from rate limit responses (if present)
    retry_after = None
    if "retry-after" in error_text or "retry after" in error_text:
        import re

        match = re.search(r"retry[- ]after[:\s]+(\d+)", error_text)
        if match:
            retry_after = int(match.group(1))

    # Check for authentication errors. Avoid broad markers such as "invalid"
    # because provider SDKs use names like "invalid_request_error" for HTTP 400.
    auth_markers = [
        "unauthorized",
        "authentication failed",
        "authentication error",
        "invalid api key",
        "api key not valid",
        "incorrect api key",
        "invalid_api_key",
        "api_key_invalid",
        "forbidden",
    ]
    if (
        status_code in (401, 403)
        or any(marker in error_text for marker in auth_markers)
        or any(code in error_text for code in ["error code: 401", "error code: 403"])
    ):
        return AuthenticationError(
            provider_name,
            "Authentication failed. Check your API key is valid and active.",
            status_code=status_code,
        )

    # Check for rate limits (429, too many requests, quota)
    if any(
        word in error_text
        for word in ["429", "rate limit", "too many requests", "requests per"]
    ):
        return _rate_limit_error(provider_name, retry_after)

    # Check for quota exceeded (different from rate limit)
    quota_markers = [
        "quota exceeded",
        "quota_exceeded",
        "insufficient quota",
        "insufficient_quota",
        "insufficient credits",
        "credit balance",
    ]
    if any(marker in error_text for marker in quota_markers):
        return QuotaExceededError(
            provider_name, "API quota exceeded. Check your account limits."
        )

    # Check for timeout/network errors
    if any(
        word in error_text
        for word in ["timeout", "connection", "network", "unreachable", "timed out"]
    ):
        return TimeoutError(
            provider_name, "Request timed out. Check your network or try again."
        )

    # Check for invalid request (400, bad request, validation)
    if any(
        word in error_text
        for word in [
            "400",
            "bad request",
            "invalid request",
            "validation",
            "invalid parameter",
        ]
    ):
        return InvalidRequestError(
            provider_name,
            "Invalid request. Check request parameters and model compatibility.",
        )

    # Unknown provider bodies may include prompts, keys, or response headers.
    # Never reflect them into public exception strings or retained attributes.
    return _generic_provider_error(provider_name, status_code)


def classify_and_raise_error(
    provider_name: str, error: Exception, api_key: Optional[str] = None
):
    """Compatibility wrapper for callers that do not have an active exception.

    Provider implementations use :func:`classify_provider_error` and raise only
    after leaving their SDK ``except`` scope. Keeping this wrapper preserves the
    long-standing test/helper API without encouraging unsafe internal use.
    """

    failure = classify_provider_error(provider_name, error, api_key)
    raise failure from None


class BaseProvider(ABC):
    """Abstract base class for LLM providers."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = clean_api_key(api_key)
        self.model = model

    @abstractmethod
    def query(self, prompt: str) -> LLMResponse:
        """Send query to the LLM provider."""

    @abstractmethod
    def is_available(self) -> bool:
        """Check if provider is available and configured."""

    def close(self) -> None:
        """Close an SDK transport when the provider owns one."""
        client = getattr(self, "client", None)
        close = getattr(client, "close", None)
        if close is not None:
            close()


class AnthropicProvider(BaseProvider):
    """Provider for Anthropic Claude models."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        super().__init__(api_key or os.getenv("ANTHROPIC_API_KEY"), model)

        # Validate API key before attempting to use it
        validate_api_key(self.api_key, "anthropic")

        try:
            import anthropic

            self.client = anthropic.Anthropic(api_key=self.api_key)
        except ImportError:
            raise ConfigurationError(
                "anthropic package not installed. Run: pip install anthropic"
            )

    def query(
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
            model = _require_model(self.model, "anthropic")
            extra_kwargs = build_anthropic_kwargs(
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
            )
            sdk_kwargs = adapt_anthropic_sdk_kwargs(
                self.client.messages.create,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    **extra_kwargs,
                },
            )
            response = self.client.messages.create(**sdk_kwargs)

            latency = time.time() - start_time
            content = _response_text(response.content)

            return LLMResponse(
                content=content,
                provider="anthropic",
                model=self.model,
                latency=latency,
                usage={
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                },
                metadata={
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                },
                reasoning_content=_extract_reasoning_content(response, "anthropic"),
            )
        except Exception as e:
            failure = classify_provider_error("anthropic", e, self.api_key)
        raise failure from None

    def is_available(self) -> bool:
        return self.api_key is not None

    @staticmethod
    def _split_system_messages(messages: list) -> tuple[Optional[str], list]:
        """Extract system role messages into Anthropic's top-level system parameter."""
        system_parts: list[str] = []
        non_system: list = []
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "system":
                content = msg.get("content", "")
                if isinstance(content, str) and content.strip():
                    system_parts.append(content)
                elif isinstance(content, list):
                    text_bits = [
                        part.get("text", "")
                        for part in content
                        if isinstance(part, dict) and isinstance(part.get("text"), str)
                    ]
                    if text_bits:
                        system_parts.append("\n".join(text_bits))
            else:
                non_system.append(msg)
        return ("\n\n".join(system_parts) if system_parts else None), non_system

    def chat(
        self,
        messages: list,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> LLMResponse:
        """Send conversation with full message history."""
        start_time = time.time()
        try:
            model = _require_model(self.model, "anthropic")
            system_prompt, filtered_messages = self._split_system_messages(messages)
            extra_kwargs = build_anthropic_kwargs(
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
            )
            create_kwargs: Dict[str, Any] = {
                "model": model,
                "messages": filtered_messages,
                **extra_kwargs,
            }
            if system_prompt is not None:
                create_kwargs["system"] = system_prompt
            sdk_kwargs = adapt_anthropic_sdk_kwargs(
                self.client.messages.create, create_kwargs
            )
            response = self.client.messages.create(**sdk_kwargs)

            latency = time.time() - start_time
            content = _response_text(response.content)

            return LLMResponse(
                content=content,
                provider="anthropic",
                model=self.model,
                latency=latency,
                usage={
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                },
                metadata={
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                },
                reasoning_content=_extract_reasoning_content(response, "anthropic"),
            )
        except Exception as e:
            failure = classify_provider_error("anthropic", e, self.api_key)
        raise failure from None

    def chat_with_tools(self, messages: list, tools: list) -> LLMResponse:
        """Send conversation with tool calling support."""
        from .tools.response import create_enhanced_response

        start_time = time.time()
        try:
            model = _require_model(self.model, "anthropic")
            # Convert Tool objects to Anthropic format
            anthropic_tools = [tool.to_anthropic_format() for tool in tools]
            system_prompt, filtered_messages = self._split_system_messages(messages)
            create_kwargs: Dict[str, Any] = {
                "model": model,
                "max_tokens": 4000,
                "messages": filtered_messages,
                "tools": anthropic_tools,
            }
            if system_prompt is not None:
                create_kwargs["system"] = system_prompt

            response = self.client.messages.create(**create_kwargs)

            latency = time.time() - start_time

            # Use enhanced response to extract tool calls
            enhanced = create_enhanced_response(response, "anthropic")

            return LLMResponse(
                content=enhanced.content,
                provider="anthropic",
                model=self.model,
                latency=latency,
                usage={
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                },
                metadata={
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                    "tool_calls": enhanced.tool_calls,
                    "finish_reason": enhanced.finish_reason,
                    "raw_response": response,
                },
            )
        except Exception as e:
            failure = classify_provider_error("anthropic", e, self.api_key)
        raise failure from None


class OpenAIProvider(BaseProvider):
    """Provider for OpenAI GPT models."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        super().__init__(api_key or os.getenv("OPENAI_API_KEY"), model)

        # Validate API key before attempting to use it
        validate_api_key(self.api_key, "openai")

        try:
            import openai

            self.client = openai.OpenAI(api_key=self.api_key)
        except ImportError:
            raise ConfigurationError(
                "openai package not installed. Run: pip install openai"
            )

    def _query_via_responses_api(
        self,
        model: str,
        input_payload: Any,
        *,
        max_tokens: Optional[int],
        temperature: Optional[float],
        reasoning_effort: Optional[str],
        extra: dict[str, Any],
    ) -> LLMResponse:
        start_time = time.time()
        effort = normalize_reasoning_effort(
            reasoning_effort
            if reasoning_effort is not None
            else resolve_env_reasoning_effort()
        )
        req_kwargs: Dict[str, Any] = {"model": model, "input": input_payload}
        if max_tokens is not None:
            req_kwargs["max_output_tokens"] = max_tokens
        if temperature is not None:
            req_kwargs["temperature"] = float(temperature)
        if effort is not None and "reasoning" not in extra:
            req_kwargs["reasoning"] = {"effort": effort}
        req_kwargs.update(extra)
        response = self.client.responses.create(**req_kwargs)
        latency = time.time() - start_time
        content = getattr(response, "output_text", None)
        if not isinstance(content, str):
            content = _response_text(getattr(response, "output", ""))
        usage_obj = getattr(response, "usage", None)
        input_tokens = _token_count(
            getattr(usage_obj, "input_tokens", getattr(usage_obj, "prompt_tokens", 0))
        )
        output_tokens = _token_count(
            getattr(
                usage_obj, "output_tokens", getattr(usage_obj, "completion_tokens", 0)
            )
        )
        return LLMResponse(
            content=content,
            provider="openai",
            model=self.model,
            latency=latency,
            usage={
                "prompt_tokens": input_tokens,
                "completion_tokens": output_tokens,
            },
            metadata={
                "prompt_tokens": input_tokens,
                "completion_tokens": output_tokens,
                "api_surface": "responses",
                "response_id": getattr(response, "id", None),
            },
            reasoning_content=_extract_reasoning_content(response, "openai"),
        )

    def query(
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
            model = _require_model(self.model, "openai")
            extra_raw = sanitize_provider_options(provider_options, "openai")
            if extra_raw.pop("use_responses_api", False) and hasattr(
                self.client, "responses"
            ):
                return self._query_via_responses_api(
                    model,
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    reasoning_effort=reasoning_effort,
                    extra=extra_raw,
                )
            req_kwargs = build_openai_kwargs(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                provider_options=extra_raw or None,
                max_tokens_field="max_completion_tokens",
                provider_name="openai",
            )
            response = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                **req_kwargs,
            )

            latency = time.time() - start_time
            content = _response_text(response.choices[0].message.content)
            usage = _openai_token_usage(response)

            return LLMResponse(
                content=content,
                provider="openai",
                model=self.model,
                latency=latency,
                usage={
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                },
                metadata={
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "finish_reason": response.choices[0].finish_reason,
                },
                reasoning_content=_extract_reasoning_content(response, "openai"),
            )
        except Exception as e:
            failure = classify_provider_error("openai", e, self.api_key)
        raise failure from None

    def chat(
        self,
        messages: list,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> LLMResponse:
        """Send conversation with full message history."""
        start_time = time.time()
        try:
            model = _require_model(self.model, "openai")
            extra_raw = sanitize_provider_options(provider_options, "openai")
            if extra_raw.pop("use_responses_api", False) and hasattr(
                self.client, "responses"
            ):
                return self._query_via_responses_api(
                    model,
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    reasoning_effort=reasoning_effort,
                    extra=extra_raw,
                )
            req_kwargs = build_openai_kwargs(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                provider_options=extra_raw or None,
                max_tokens_field="max_completion_tokens",
                provider_name="openai",
            )
            response = self.client.chat.completions.create(
                model=model, messages=messages, **req_kwargs
            )

            latency = time.time() - start_time
            content = _response_text(response.choices[0].message.content)
            usage = _openai_token_usage(response)

            return LLMResponse(
                content=content,
                provider="openai",
                model=self.model,
                latency=latency,
                usage={
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                },
                metadata={
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "finish_reason": response.choices[0].finish_reason,
                },
                reasoning_content=_extract_reasoning_content(response, "openai"),
            )
        except Exception as e:
            failure = classify_provider_error("openai", e, self.api_key)
        raise failure from None

    def chat_with_tools(self, messages: list, tools: list) -> LLMResponse:
        """Send conversation with tool calling support."""
        from .tools.response import create_enhanced_response

        start_time = time.time()
        try:
            model = _require_model(self.model, "openai")
            # Convert Tool objects to OpenAI format
            openai_tools = [tool.to_openai_format() for tool in tools]

            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                max_completion_tokens=4000,
                tools=openai_tools,
            )

            latency = time.time() - start_time

            # Use enhanced response to extract tool calls
            enhanced = create_enhanced_response(response, "openai")
            usage = _openai_token_usage(response)

            return LLMResponse(
                content=enhanced.content,
                provider="openai",
                model=self.model,
                latency=latency,
                usage={
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                },
                metadata={
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "tool_calls": enhanced.tool_calls,
                    "finish_reason": enhanced.finish_reason,
                    "raw_response": response,
                },
            )
        except Exception as e:
            failure = classify_provider_error("openai", e, self.api_key)
        raise failure from None

    def is_available(self) -> bool:
        return self.api_key is not None


class GeminiProvider(BaseProvider):
    """Provider for Google Gemini models."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        super().__init__(api_key or resolve_provider_api_key("gemini"), model)

        # Validate API key before attempting to use it
        validate_api_key(self.api_key, "gemini")

        self.client = None
        self._types = None

    def _initialize(self):
        """Lazy initialization of Gemini client."""
        if self.client is not None:
            return

        try:
            from google import genai
            from google.genai import types

            self.client = genai.Client(api_key=self.api_key)
            self._types = types
        except ImportError:
            raise ConfigurationError(
                "google-genai package not installed. Run: pip install google-genai"
            )

    def _convert_messages(self, messages: list) -> list:
        """Convert llmswap conversation messages to google-genai contents (excluding system)."""
        _, contents = self._split_system_and_messages(messages)
        return contents

    @staticmethod
    def _split_system_and_messages(messages: list) -> tuple[Optional[str], list]:
        """Extract system instructions and convert chat messages to google-genai contents."""
        system_parts: list[str] = []
        contents = []
        for message in messages:
            role = message.get("role", "user")
            if role == "system":
                content = message.get("content", "")
                if isinstance(content, str) and content.strip():
                    system_parts.append(content)
                continue
            gemini_role = "model" if role in ("assistant", "model") else "user"
            if "parts" in message:
                parts = message["parts"]
            else:
                content = message.get("content", "")
                parts = content if isinstance(content, list) else [{"text": content}]
            contents.append({"role": gemini_role, "parts": parts})
        return ("\n\n".join(system_parts) if system_parts else None), contents

    @staticmethod
    def _usage(response) -> dict:
        usage = getattr(response, "usage_metadata", None)
        if not usage:
            return {}
        data = {
            "prompt_token_count": getattr(usage, "prompt_token_count", None),
            "candidates_token_count": getattr(usage, "candidates_token_count", None),
            "total_token_count": getattr(usage, "total_token_count", None),
        }
        if data["prompt_token_count"] is not None:
            data["input_tokens"] = data["prompt_token_count"]
        if data["candidates_token_count"] is not None:
            data["output_tokens"] = data["candidates_token_count"]
        return data

    def query(
        self,
        prompt: str,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> LLMResponse:
        self._initialize()
        start_time = time.time()
        try:
            client = self.client
            if client is None:
                raise ConfigurationError("Gemini client initialization failed")
            model = _require_model(self.model, "gemini")
            config_kwargs = build_gemini_config_kwargs(
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
                types_module=self._types,
            )
            call_kwargs: Dict[str, Any] = {"model": model, "contents": prompt}
            if config_kwargs:
                if self._types is not None and hasattr(
                    self._types, "GenerateContentConfig"
                ):
                    call_kwargs["config"] = self._types.GenerateContentConfig(
                        **config_kwargs
                    )
                else:
                    call_kwargs["config"] = config_kwargs
            response = client.models.generate_content(**call_kwargs)

            latency = time.time() - start_time
            content = _response_text(response.text)

            usage_data = self._usage(response)

            return LLMResponse(
                content=content,
                provider="gemini",
                model=self.model,
                latency=latency,
                usage=usage_data if usage_data else None,
                metadata={
                    "safety_ratings": getattr(response, "safety_ratings", None),
                    "finish_reason": getattr(response, "finish_reason", None),
                    "usage_metadata": usage_data,
                },
                reasoning_content=_extract_reasoning_content(response, "gemini"),
            )
        except Exception as e:
            failure = classify_provider_error("gemini", e, self.api_key)
        raise failure from None

    def chat(
        self,
        messages: list,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> LLMResponse:
        """Send conversation with full message history."""
        self._initialize()
        start_time = time.time()
        try:
            client = self.client
            if client is None:
                raise ConfigurationError("Gemini client initialization failed")
            model = _require_model(self.model, "gemini")
            system_instruction, contents = self._split_system_and_messages(messages)
            config_kwargs = build_gemini_config_kwargs(
                system_instruction=system_instruction,
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
                types_module=self._types,
            )
            kwargs: Dict[str, Any] = {"model": model, "contents": contents}
            if config_kwargs:
                if self._types is not None and hasattr(
                    self._types, "GenerateContentConfig"
                ):
                    kwargs["config"] = self._types.GenerateContentConfig(
                        **config_kwargs
                    )
                else:
                    kwargs["config"] = config_kwargs
            response = client.models.generate_content(**kwargs)

            latency = time.time() - start_time
            content = _response_text(response.text)

            usage_data = self._usage(response)

            return LLMResponse(
                content=content,
                provider="gemini",
                model=self.model,
                latency=latency,
                usage=usage_data if usage_data else None,
                metadata={
                    "safety_ratings": getattr(response, "safety_ratings", None),
                    "finish_reason": getattr(response, "finish_reason", None),
                    "usage_metadata": usage_data,
                },
                reasoning_content=_extract_reasoning_content(response, "gemini"),
            )
        except Exception as e:
            failure = classify_provider_error("gemini", e, self.api_key)
        raise failure from None

    def chat_with_tools(self, messages: list, tools: list) -> LLMResponse:
        """Send conversation with tool calling support."""
        from .tools.response import create_enhanced_response

        self._initialize()
        start_time = time.time()
        try:
            client = self.client
            types = self._types
            if client is None or types is None:
                raise ConfigurationError("Gemini client initialization failed")
            model = _require_model(self.model, "gemini")
            system_instruction, contents = self._split_system_and_messages(messages)
            gemini_tools = types.Tool(
                function_declarations=[tool.to_gemini_format() for tool in tools]
            )
            config_kwargs: Dict[str, Any] = {
                "tools": [gemini_tools],
                "automatic_function_calling": types.AutomaticFunctionCallingConfig(
                    disable=True
                ),
            }
            if system_instruction is not None:
                config_kwargs["system_instruction"] = system_instruction
            config = types.GenerateContentConfig(**config_kwargs)
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )

            latency = time.time() - start_time

            # Use enhanced response to extract tool calls
            enhanced = create_enhanced_response(response, "gemini")

            usage_data = self._usage(response)

            return LLMResponse(
                content=enhanced.content,
                provider="gemini",
                model=self.model,
                latency=latency,
                usage=usage_data if usage_data else None,
                metadata={
                    "safety_ratings": getattr(response, "safety_ratings", None),
                    "finish_reason": enhanced.finish_reason,
                    "usage_metadata": usage_data,
                    "tool_calls": enhanced.tool_calls,
                    "raw_response": response,
                },
            )
        except Exception as e:
            failure = classify_provider_error("gemini", e, self.api_key)
        raise failure from None

    def is_available(self) -> bool:
        return self.api_key is not None


class OllamaProvider(BaseProvider):
    """Provider for local Ollama models using hardened DNS-pinned HTTP transport."""

    def __init__(
        self, model: Optional[str] = None, url: str = "http://localhost:11434"
    ):
        super().__init__(None, model)
        from .provider_platform.transport import (
            HTTPTransportConfig,
            SyncHTTPTransport,
            validate_endpoint_url,
        )

        self.url = validate_endpoint_url(url.rstrip("/"))
        self._transport = SyncHTTPTransport(
            HTTPTransportConfig(self.url, timeout_seconds=60.0)
        )

    def query(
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
            top_level, options = build_ollama_payload_options(
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
            )
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": options,
                **top_level,
            }

            response = self._transport.request("POST", "/api/generate", json=payload)
            if response.status_code >= 400:
                raise ProviderError(
                    "ollama", f"Ollama returned HTTP {response.status_code}"
                )
            result = response.json()

            latency = time.time() - start_time
            content = _response_text(result.get("response")) or "No response generated"

            usage_data = {}
            if "prompt_eval_count" in result or "eval_count" in result:
                usage_data = {
                    "input_tokens": result.get("prompt_eval_count"),
                    "output_tokens": result.get("eval_count"),
                }

            return LLMResponse(
                content=content,
                provider="ollama",
                model=self.model,
                latency=latency,
                usage=usage_data if usage_data else None,
                metadata={
                    "total_duration": result.get("total_duration"),
                    "load_duration": result.get("load_duration"),
                    "prompt_eval_count": result.get("prompt_eval_count"),
                    "eval_count": result.get("eval_count"),
                },
                reasoning_content=_extract_reasoning_content(result, "ollama"),
            )
        except Exception as e:
            failure = classify_provider_error("ollama", e, self.api_key)
        raise failure from None

    def chat(
        self,
        messages: list,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> LLMResponse:
        """Send conversation with full message history."""
        start_time = time.time()
        try:
            top_level, options = build_ollama_payload_options(
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
            )
            payload = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": options,
                **top_level,
            }

            response = self._transport.request("POST", "/api/chat", json=payload)
            if response.status_code >= 400:
                raise ProviderError(
                    "ollama", f"Ollama returned HTTP {response.status_code}"
                )
            result = response.json()

            latency = time.time() - start_time
            content = (
                _response_text(result.get("message", {}).get("content"))
                or "No response generated"
            )

            usage_data = {}
            if "prompt_eval_count" in result or "eval_count" in result:
                usage_data = {
                    "input_tokens": result.get("prompt_eval_count"),
                    "output_tokens": result.get("eval_count"),
                }

            return LLMResponse(
                content=content,
                provider="ollama",
                model=self.model,
                latency=latency,
                usage=usage_data if usage_data else None,
                metadata={
                    "total_duration": result.get("total_duration"),
                    "load_duration": result.get("load_duration"),
                    "prompt_eval_count": result.get("prompt_eval_count"),
                    "eval_count": result.get("eval_count"),
                },
                reasoning_content=_extract_reasoning_content(result, "ollama"),
            )
        except Exception as e:
            failure = classify_provider_error("ollama", e, self.api_key)
        raise failure from None

    def is_available(self) -> bool:
        from .provider_registry import probe_ollama

        ok, _status = probe_ollama(self.url, timeout=5.0)
        return ok

    def close(self) -> None:
        self._transport.close()


class GroqProvider(BaseProvider):
    """Provider for Groq high-performance inference models."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        super().__init__(api_key or os.getenv("GROQ_API_KEY"), model)

        # Validate API key before attempting to use it
        validate_api_key(self.api_key, "groq")

        try:
            from groq import Groq

            self.client = Groq(api_key=self.api_key)
        except ImportError:
            raise ConfigurationError(
                "groq package not installed. Run: pip install groq"
            )

    def query(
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
            model = _require_model(self.model, "groq")
            req_kwargs = build_openai_kwargs(
                model=model,
                max_tokens=max_tokens,
                temperature=0.7 if temperature is None else temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
                max_tokens_field="max_tokens",
                provider_name="groq",
            )
            response = self.client.chat.completions.create(
                model=model,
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

    def chat(
        self,
        messages: list,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> LLMResponse:
        """Send conversation with full message history."""
        start_time = time.time()
        try:
            model = _require_model(self.model, "groq")
            req_kwargs = build_openai_kwargs(
                model=model,
                max_tokens=max_tokens,
                temperature=0.7 if temperature is None else temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
                max_tokens_field="max_tokens",
                provider_name="groq",
            )
            response = self.client.chat.completions.create(
                model=model, messages=messages, **req_kwargs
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

    def chat_with_tools(self, messages: list, tools: list) -> LLMResponse:
        """Send conversation with tool calling support."""
        from .tools.response import create_enhanced_response

        start_time = time.time()
        try:
            model = _require_model(self.model, "groq")
            # Convert Tool objects to OpenAI format (Groq is OpenAI-compatible)
            groq_tools = [tool.to_openai_format() for tool in tools]

            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=4000,
                temperature=0.7,
                tools=groq_tools,
            )

            latency = time.time() - start_time

            # Use enhanced response to extract tool calls
            enhanced = create_enhanced_response(response, "groq")

            return LLMResponse(
                content=enhanced.content,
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
                    "tool_calls": enhanced.tool_calls,
                    "finish_reason": enhanced.finish_reason,
                    "raw_response": response,
                },
            )
        except Exception as e:
            failure = classify_provider_error("groq", e, self.api_key)
        raise failure from None


class CoherProvider(BaseProvider):
    """Provider for Cohere Command models."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        super().__init__(api_key or os.getenv("COHERE_API_KEY"), model)
        if not self.api_key:
            raise ConfigurationError(
                "COHERE_API_KEY not found in environment variables"
            )

        try:
            import cohere

            self.client = cohere.ClientV2(api_key=self.api_key)
            self.UserChatMessageV2 = cohere.UserChatMessageV2
        except ImportError:
            raise ConfigurationError(
                "cohere package not installed. Run: pip install cohere"
            )

    def query(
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
            model = _require_model(self.model, "cohere")
            req_kwargs = build_cohere_kwargs(
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
            )
            response = self.client.chat(
                model=model,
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

    def chat(
        self,
        messages: list,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> LLMResponse:
        """Send conversation with full message history."""
        start_time = time.time()
        try:
            model = _require_model(self.model, "cohere")
            req_kwargs = build_cohere_kwargs(
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
            )
            response = self.client.chat(model=model, messages=messages, **req_kwargs)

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


class PerplexityProvider(BaseProvider):
    """Provider for Perplexity online models."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        super().__init__(api_key or os.getenv("PERPLEXITY_API_KEY"), model)
        if not self.api_key:
            raise ConfigurationError(
                "PERPLEXITY_API_KEY not found in environment variables"
            )

        from .provider_platform.compatibility import (
            SyncOpenAICompatibleClientFacade,
        )
        from .provider_platform.presets import get_openai_compatible_preset

        self.client = SyncOpenAICompatibleClientFacade(
            get_openai_compatible_preset("perplexity"), self.api_key
        )

    def query(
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
                model=self.model or "",
                max_tokens=max_tokens,
                temperature=0.7 if temperature is None else temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
                max_tokens_field="max_tokens",
                provider_name="perplexity",
            )
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                **req_kwargs,
            )

            latency = time.time() - start_time
            content = response.choices[0].message.content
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
        except Exception as e:
            failure = classify_provider_error("perplexity", e, self.api_key)
        raise failure from None

    def is_available(self) -> bool:
        return self.api_key is not None

    def close(self) -> None:
        """Close the reusable provider transport."""
        self.client.close()

    def chat(
        self,
        messages: list,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> LLMResponse:
        """Send conversation with full message history."""
        start_time = time.time()
        try:
            req_kwargs = build_openai_kwargs(
                model=self.model or "",
                max_tokens=max_tokens,
                temperature=0.7 if temperature is None else temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
                max_tokens_field="max_tokens",
                provider_name="perplexity",
            )
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, **req_kwargs
            )

            latency = time.time() - start_time
            content = response.choices[0].message.content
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
        except Exception as e:
            failure = classify_provider_error("perplexity", e, self.api_key)
        raise failure from None


class WatsonxProvider(BaseProvider):
    """Provider for IBM watsonx models."""

    def __init__(
        self,
        api_key: str,
        model: Optional[str] = None,
        project_id: Optional[str] = None,
        url: str = "https://eu-de.ml.cloud.ibm.com",
    ):
        super().__init__(api_key, model)
        self.project_id = project_id
        from .provider_platform.transport import validate_endpoint_url

        self.url = validate_endpoint_url(url)

        # Check Python version - watsonx requires 3.10+
        import sys

        if sys.version_info < (3, 10):
            raise ConfigurationError(
                f"IBM watsonx requires Python 3.10+ (you have {sys.version_info.major}.{sys.version_info.minor}). "
                "Please upgrade Python or use a different provider."
            )

        try:
            from ibm_watsonx_ai import APIClient
            from ibm_watsonx_ai.foundation_models import ModelInference
            from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams

            self.Model = ModelInference
            self.GenParams = GenParams
            self.APIClient = APIClient
        except ImportError:
            raise ConfigurationError(
                "ibm-watsonx-ai package not installed. Run: pip install 'llmswap[watsonx]'"
            )

    def query(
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
            configured_model = _require_model(self.model, "watsonx")
            # Set up credentials
            credentials = {"url": self.url, "apikey": self.api_key}
            extra = sanitize_provider_options(provider_options, "watsonx")

            # Configure generation parameters
            parameters = {
                self.GenParams.DECODING_METHOD: "greedy",
                self.GenParams.MAX_NEW_TOKENS: (
                    max_tokens if max_tokens is not None else 2000
                ),
                self.GenParams.MIN_NEW_TOKENS: 1,
                self.GenParams.TEMPERATURE: (
                    0.7 if temperature is None else float(temperature)
                ),
                self.GenParams.TOP_P: 1,
                self.GenParams.STOP_SEQUENCES: [],
            }
            parameters.update(extra)

            # Initialize model
            model = self.Model(
                model_id=configured_model,
                credentials=credentials,
                params=parameters,
                project_id=self.project_id,
            )

            # Generate text
            response_text = _response_text(model.generate_text(prompt=prompt))

            latency = time.time() - start_time

            # Extract usage data if available (watsonx provides token counts)
            usage_data: dict[str, int] = {}
            # Note: generate_text() returns just the text, not detailed usage info

            return LLMResponse(
                content=response_text,
                provider="watsonx",
                model=self.model,
                latency=latency,
                usage=usage_data if usage_data else None,
                metadata={
                    "project_id": self.project_id,
                    "url": self.url,
                    "usage_details": usage_data,
                },
            )
        except Exception as e:
            failure = classify_provider_error("watsonx", e, self.api_key)
        raise failure from None

    def chat(self, messages: list) -> LLMResponse:
        """Send conversation with full message history."""
        start_time = time.time()
        try:
            configured_model = _require_model(self.model, "watsonx")
            # Convert messages to a single prompt for watsonx
            conversation_prompt = ""
            for msg in messages:
                role = msg["role"].capitalize()
                conversation_prompt += f"{role}: {msg['content']}\n\n"

            # Set up credentials
            credentials = {"url": self.url, "apikey": self.api_key}

            # Configure generation parameters
            parameters = {
                self.GenParams.DECODING_METHOD: "greedy",
                self.GenParams.MAX_NEW_TOKENS: 2000,
                self.GenParams.MIN_NEW_TOKENS: 1,
                self.GenParams.TEMPERATURE: 0.7,
                self.GenParams.TOP_P: 1,
                self.GenParams.STOP_SEQUENCES: [],
            }

            # Initialize model
            model = self.Model(
                model_id=configured_model,
                credentials=credentials,
                params=parameters,
                project_id=self.project_id,
            )

            # Generate text
            response_text = _response_text(
                model.generate_text(prompt=conversation_prompt)
            )

            latency = time.time() - start_time

            # Extract usage data if available (watsonx provides token counts)
            usage_data: dict[str, int] = {}
            # Note: generate_text() returns just the text, not detailed usage info

            return LLMResponse(
                content=response_text,
                provider="watsonx",
                model=self.model,
                latency=latency,
                usage=usage_data if usage_data else None,
                metadata={
                    "project_id": self.project_id,
                    "url": self.url,
                    "usage_details": usage_data,
                },
            )
        except Exception as e:
            failure = classify_provider_error("watsonx", e, self.api_key)
        raise failure from None

    def is_available(self) -> bool:
        return self.api_key is not None and self.project_id is not None


class XAIProvider(BaseProvider):
    """Provider for xAI Grok models."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        # Support both XAI_API_KEY and GROK_X_AI_API_KEY for backwards compatibility
        api_key = api_key or os.getenv("XAI_API_KEY") or os.getenv("GROK_X_AI_API_KEY")
        super().__init__(api_key, model)
        if not self.api_key:
            raise ConfigurationError(
                "XAI_API_KEY or GROK_X_AI_API_KEY not found in environment variables. "
                "Set one of these environment variables with your X.AI API key."
            )

        from .provider_platform.compatibility import (
            SyncOpenAICompatibleClientFacade,
        )
        from .provider_platform.presets import get_openai_compatible_preset

        self.client = SyncOpenAICompatibleClientFacade(
            get_openai_compatible_preset("xai"),
            self.api_key,
            timeout_seconds=60.0,
        )

    def query(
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
                model=self.model or "",
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
                max_tokens_field="max_tokens",
                provider_name="xai",
            )
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                **req_kwargs,
            )

            latency = time.time() - start_time
            content = response.choices[0].message.content or ""

            return LLMResponse(
                content=content,
                provider="xai",
                model=self.model,
                latency=latency,
                usage={
                    "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                    "completion_tokens": getattr(
                        response.usage, "completion_tokens", 0
                    ),
                },
                metadata={},
                reasoning_content=_extract_reasoning_content(response, "xai"),
            )
        except Exception as e:
            failure = classify_provider_error("xai", e, self.api_key)
        raise failure from None

    def chat(
        self,
        messages: list,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> LLMResponse:
        """Send conversation with full message history."""
        start_time = time.time()
        try:
            req_kwargs = build_openai_kwargs(
                model=self.model or "",
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                provider_options=provider_options,
                default_max_tokens=1000,
                max_tokens_field="max_tokens",
                provider_name="xai",
            )
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, **req_kwargs
            )

            latency = time.time() - start_time
            content = response.choices[0].message.content or ""

            return LLMResponse(
                content=content,
                provider="xai",
                model=self.model,
                latency=latency,
                usage={
                    "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                    "completion_tokens": getattr(
                        response.usage, "completion_tokens", 0
                    ),
                },
                metadata={},
                reasoning_content=_extract_reasoning_content(response, "xai"),
            )
        except Exception as e:
            failure = classify_provider_error("xai", e, self.api_key)
        raise failure from None

    def chat_with_tools(self, messages: list, tools: list) -> LLMResponse:
        """Send conversation with tool calling support."""
        from .tools.response import create_enhanced_response

        start_time = time.time()
        try:
            # Convert Tool objects to OpenAI format (XAI is OpenAI-compatible)
            xai_tools = [tool.to_openai_format() for tool in tools]

            response = self.client.chat.completions.create(
                model=self.model, messages=messages, max_tokens=1000, tools=xai_tools
            )

            latency = time.time() - start_time

            # Use enhanced response to extract tool calls (use openai extraction)
            enhanced = create_enhanced_response(response, "openai")

            return LLMResponse(
                content=enhanced.content,
                provider="xai",
                model=self.model,
                latency=latency,
                usage={
                    "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                    "completion_tokens": getattr(
                        response.usage, "completion_tokens", 0
                    ),
                },
                metadata={
                    "tool_calls": enhanced.tool_calls,
                    "finish_reason": enhanced.finish_reason,
                    "raw_response": response,
                },
            )
        except Exception as e:
            failure = classify_provider_error("xai", e, self.api_key)
        raise failure from None

    def is_available(self) -> bool:
        return self.api_key is not None

    def close(self) -> None:
        """Close the reusable provider transport."""
        self.client.close()


class SarvamProvider(BaseProvider):
    """Provider for Sarvam AI models."""

    MAX_RESPONSE_BYTES = 10 * 1024 * 1024
    REQUEST_TIMEOUT_SECONDS = 60.0
    CONNECT_TIMEOUT_SECONDS = 10.0
    READ_TIMEOUT_SECONDS = 10.0
    MAX_CONCURRENT_WORKERS = 4

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        super().__init__(api_key or os.getenv("SARVAM_API_KEY"), model)

        # Validate API key before attempting to use it
        validate_api_key(self.api_key, "sarvam")

        self.base_url = "https://api.sarvam.ai/v1"
        self._worker_slots = threading.BoundedSemaphore(self.MAX_CONCURRENT_WORKERS)
        from .provider_platform.transport import HTTPTransportConfig, SyncHTTPTransport

        self._transport = SyncHTTPTransport(
            HTTPTransportConfig(
                self.base_url,
                timeout_seconds=float(self.REQUEST_TIMEOUT_SECONDS),
                connect_timeout_seconds=float(self.CONNECT_TIMEOUT_SECONDS),
                max_response_bytes=int(self.MAX_RESPONSE_BYTES),
            ),
            sensitive_values=(str(self.api_key or ""),),
        )

    def close(self) -> None:
        self._transport.close()

    def query(self, prompt: str, **kwargs) -> LLMResponse:
        """Query Sarvam AI models.

        Supports:
        - sarvam-105b: Flagship chat model
        - sarvam-30b: Balanced chat model
        - mayura: Translation model
        - sarvam-translate: Translation service
        """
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

            headers = {
                "api-subscription-key": str(self.api_key or ""),
                "Content-Type": "application/json",
            }

            result = self._post_json(path, payload, headers)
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

    def chat(self, messages: list, **kwargs) -> LLMResponse:
        """Send conversation with full message history (for chat models only)."""
        start_time = time.time()

        try:
            if self.model in ["mayura", "sarvam-translate"]:
                raise ProviderError(
                    "sarvam", "Translation models do not support chat method"
                )

            path = "/chat/completions"
            endpoint = f"{self.base_url}{path}"
            effort = normalize_reasoning_effort(
                kwargs.get("reasoning_effort")
                if kwargs.get("reasoning_effort") is not None
                else resolve_env_reasoning_effort()
            )
            extra = sanitize_provider_options(kwargs.get("provider_options"), "sarvam")
            payload = {
                "model": self.model,
                "messages": messages,
                "max_tokens": kwargs.get("max_tokens") or 4000,
            }
            if kwargs.get("temperature") is not None:
                payload["temperature"] = float(kwargs["temperature"])
            if effort is not None and "reasoning_effort" not in extra:
                payload["reasoning_effort"] = effort
            payload.update(extra)

            headers = {
                "api-subscription-key": str(self.api_key or ""),
                "Content-Type": "application/json",
            }

            result = self._post_json(path, payload, headers)
            latency = time.time() - start_time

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
                metadata={"endpoint": endpoint, "model_type": "chat"},
            )
        except Exception as e:
            failure = classify_provider_error("sarvam", e, self.api_key)
        raise failure from None

    def is_available(self) -> bool:
        return self.api_key is not None

    def _post_json(self, path: str, payload: dict, headers: dict) -> dict:
        """Run one bounded HTTP exchange through the hardened DNS-pinned transport."""
        from .provider_platform.transport import (
            ResponseTooLargeError,
            TransportTimeoutError,
        )

        total_timeout = float(self.REQUEST_TIMEOUT_SECONDS)
        if total_timeout <= 0:
            raise ValueError("REQUEST_TIMEOUT_SECONDS must be greater than zero")

        if not self._worker_slots.acquire(blocking=False):
            raise ProviderError(
                "sarvam",
                "Request worker capacity is exhausted; wait for timed-out requests to finish",
                error_type="capacity",
            )
        if not _SARVAM_GLOBAL_WORKER_SLOTS.acquire(blocking=False):
            self._worker_slots.release()
            raise ProviderError(
                "sarvam",
                "Global Sarvam request capacity is exhausted; retry later",
                error_type="capacity",
            )
        try:
            response = self._transport.request(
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
            return result
        except TransportTimeoutError as error:
            raise TimeoutError(
                "sarvam", f"Request exceeded the {total_timeout:g}s total deadline"
            ) from error
        except ResponseTooLargeError as error:
            raise ProviderError(
                "sarvam", "Provider response exceeded 10 MiB"
            ) from error
        finally:
            _SARVAM_GLOBAL_WORKER_SLOTS.release()
            self._worker_slots.release()


CohereProvider = CoherProvider
