"""Provider-neutral adapter for the OpenAI chat-completions wire protocol.

The implementation is deliberately preset-free.  A later phase may provide
provider definitions that configure paths, authentication and small wire
differences, but this module does not add a provider to LLMSwap's public list.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import AsyncIterator, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import httpx

from ..contracts import (
    ContentKind,
    ContentPart,
    ErrorCategory,
    FinishReason,
    MessageRole,
    NormalizedError,
    NormalizedMessage,
    NormalizedRequest,
    NormalizedResponse,
    NormalizedStreamEvent,
    StreamEventType,
    TokenUsage,
    ToolCall,
    ToolCallDelta,
)
from ..transport import (
    ResponseTooLargeError,
    TransportRequestError,
    TransportSecurityError,
    TransportTimeoutError,
)
from .base import (
    AdapterError,
    AsyncStreamingTransport,
    SyncStreamingTransport,
)

_TOKEN = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,511}$")
_SECRET_VALUE = re.compile(
    r"(?i)(?:bearer[ ._-]|basic\s+[A-Za-z0-9+/=]{8,}|aws4-|"
    r"sk-(?:proj-)?|sk_(?:live|test)_|rk_(?:live|test)_|sk-ant-|pplx-|xai-|gsk_|"
    r"AIza[A-Za-z0-9_-]{16,}|(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{16,}|"
    r"github_pat_[A-Za-z0-9_]{16,}|glpat-[A-Za-z0-9_-]{16,}|"
    r"xox[baprs]-[A-Za-z0-9-]{10,}|hf_[A-Za-z0-9]{16,}|"
    r"(?:AKIA|ASIA)[A-Z0-9]{16}|eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.)"
)
_NAMESPACE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_SENSITIVE_KEY = re.compile(
    r"(?i)(?:api.?key|subscription.?key|credential|authorization|bearer|client.?secret|password|token|cookie)"
)
_CORE_BODY_FIELDS = frozenset(
    {
        "model",
        "messages",
        "stream",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "stop",
        "tools",
        "response_format",
    }
)
_SUPPORTED_PARAMETER_KEYS = frozenset(
    {"max_output_tokens", "temperature", "top_p", "stop", "tools", "response_format"}
)
_DEFAULT_PARAMETER_NAMES = {
    "max_output_tokens": "max_tokens",
    "temperature": "temperature",
    "top_p": "top_p",
    "stop": "stop",
    "tools": "tools",
    "response_format": "response_format",
}
_FORBIDDEN_HEADERS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "host",
        "content-length",
        "transfer-encoding",
        "connection",
        "upgrade",
        "cookie",
        "set-cookie",
        "accept",
        "accept-encoding",
        "content-type",
    }
)


def _freeze_mapping(value: Mapping[str, Any], field_name: str) -> Mapping[str, Any]:
    try:
        encoded = json.dumps(value, allow_nan=False)
        decoded = json.loads(encoded)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"{field_name} must contain JSON-compatible values") from error
    if not isinstance(decoded, dict):
        raise TypeError(f"{field_name} must be a mapping")
    return MappingProxyType(decoded)


def _mutable_json(value: Any) -> Any:
    """Thaw immutable normalized-contract JSON without changing its values."""

    if isinstance(value, Mapping):
        return {key: _mutable_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_mutable_json(item) for item in value]
    return value


def _validate_path(value: str, field_name: str) -> None:
    if (
        not isinstance(value, str)
        or not value.startswith("/")
        or _CONTROL.search(value)
    ):
        raise ValueError(f"{field_name} must be a safe absolute path")
    if "?" in value or "#" in value or "\\" in value:
        raise ValueError(f"{field_name} must not contain a query or fragment")
    if any(part in {".", ".."} for part in value.split("/")):
        raise ValueError(f"{field_name} must not contain traversal")


def _validate_header(name: str, value: str, *, allow_auth: bool = False) -> None:
    if not isinstance(name, str) or not _TOKEN.fullmatch(name):
        raise ValueError("header names must be valid HTTP tokens")
    if not isinstance(value, str) or _CONTROL.search(value):
        raise ValueError("header values must not contain control characters")
    if name.lower() in _FORBIDDEN_HEADERS and not (
        allow_auth and name.lower() == "authorization"
    ):
        raise ValueError(f"extra header {name!r} is not allowed")
    if not allow_auth and _SENSITIVE_KEY.search(name):
        raise ValueError("credentials must use the dedicated authentication fields")
    if not allow_auth and _SECRET_VALUE.search(value):
        raise ValueError("extra header values must not contain credentials")


def _reject_sensitive_mapping(value: Any, field_name: str) -> None:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if not isinstance(key, str) or not key:
                raise TypeError(f"{field_name} keys must be non-empty strings")
            if _SENSITIVE_KEY.search(key):
                raise ValueError(f"{field_name} must not contain credentials")
            _reject_sensitive_mapping(nested, field_name)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            _reject_sensitive_mapping(nested, field_name)


@dataclass(frozen=True)
class OpenAICompatibleConfig:
    """Declarative wire differences for one deployment.

    ``api_key`` is runtime-only and is never included in repr output.  Provider
    presets and persisted deployment configuration must continue to store a
    credential reference instead of the secret itself.
    """

    deployment_alias: str
    api_key: str | None = field(default=None, repr=False)
    auth_header: str = "Authorization"
    auth_scheme: str = "Bearer"
    chat_path: str = "/v1/chat/completions"
    models_path: str | None = "/v1/models"
    provider_namespace: str = "openai_compatible"
    extra_headers: Mapping[str, str] = field(default_factory=dict)
    parameter_aliases: Mapping[str, str] = field(default_factory=dict)
    unsupported_fields: frozenset[str] = frozenset()
    extra_request_fields: Mapping[str, Any] = field(default_factory=dict)
    response_extra_fields: tuple[str, ...] = ()
    stream_include_usage: bool = True
    require_stream_done: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.deployment_alias, str) or not _NAMESPACE.fullmatch(
            self.deployment_alias
        ):
            raise ValueError("deployment_alias must be a lowercase identifier")
        if self.api_key is not None:
            if not isinstance(self.api_key, str) or not self.api_key:
                raise ValueError("api_key must be a non-empty string when provided")
            if _CONTROL.search(self.api_key):
                raise ValueError("api_key must not contain control characters")
        _validate_header(self.auth_header, "placeholder", allow_auth=True)
        if (
            not isinstance(self.auth_scheme, str)
            or _CONTROL.search(self.auth_scheme)
            or (self.auth_scheme and not _TOKEN.fullmatch(self.auth_scheme))
        ):
            raise ValueError(
                "auth_scheme must be empty or a valid authentication token"
            )
        _validate_path(self.chat_path, "chat_path")
        if self.models_path is not None:
            _validate_path(self.models_path, "models_path")
        if not _NAMESPACE.fullmatch(self.provider_namespace):
            raise ValueError("provider_namespace must be a lowercase identifier")
        if not isinstance(self.extra_headers, Mapping):
            raise TypeError("extra_headers must be a mapping")
        for name, value in self.extra_headers.items():
            _validate_header(name, value)
        object.__setattr__(
            self, "extra_headers", MappingProxyType(dict(self.extra_headers))
        )
        if not isinstance(self.parameter_aliases, Mapping):
            raise TypeError("parameter_aliases must be a mapping")
        aliases: dict[str, str] = {}
        for source, target in self.parameter_aliases.items():
            if source not in _SUPPORTED_PARAMETER_KEYS:
                raise ValueError(f"unsupported parameter alias source: {source}")
            if not isinstance(target, str) or not _TOKEN.fullmatch(target):
                raise ValueError("parameter alias targets must be safe field names")
            if target in {"model", "messages", "stream"}:
                raise ValueError("parameter aliases cannot replace core request fields")
            aliases[source] = target
        object.__setattr__(self, "parameter_aliases", MappingProxyType(aliases))
        wire_targets = {
            source: aliases.get(source, target)
            for source, target in _DEFAULT_PARAMETER_NAMES.items()
        }
        if len(set(wire_targets.values())) != len(wire_targets):
            raise ValueError("parameter aliases must map to unique wire fields")
        if (
            not isinstance(self.unsupported_fields, frozenset)
            or not self.unsupported_fields <= _SUPPORTED_PARAMETER_KEYS
        ):
            raise ValueError("unsupported_fields contains an unknown normalized field")
        if not isinstance(self.extra_request_fields, Mapping):
            raise TypeError("extra_request_fields must be a mapping")
        if _CORE_BODY_FIELDS.intersection(self.extra_request_fields):
            raise ValueError("extra_request_fields cannot replace core request fields")
        if set(wire_targets.values()).intersection(self.extra_request_fields):
            raise ValueError(
                "extra_request_fields cannot replace aliased request fields"
            )
        _reject_sensitive_mapping(self.extra_request_fields, "extra_request_fields")
        object.__setattr__(
            self,
            "extra_request_fields",
            _freeze_mapping(self.extra_request_fields, "extra_request_fields"),
        )
        if not isinstance(self.response_extra_fields, tuple):
            raise TypeError("response_extra_fields must be a tuple")
        if len(set(self.response_extra_fields)) != len(self.response_extra_fields):
            raise ValueError("response_extra_fields must not contain duplicates")
        for name in self.response_extra_fields:
            if not isinstance(name, str) or not _TOKEN.fullmatch(name):
                raise ValueError("response_extra_fields must contain safe field names")
            if _SENSITIVE_KEY.search(name):
                raise ValueError("response_extra_fields must not include credentials")
        if not isinstance(self.stream_include_usage, bool) or not isinstance(
            self.require_stream_done, bool
        ):
            raise TypeError("stream flags must be bool values")

    def headers(self) -> dict[str, str]:
        headers = {"accept": "application/json", **dict(self.extra_headers)}
        if self.api_key is not None:
            value = (
                f"{self.auth_scheme} {self.api_key}"
                if self.auth_scheme
                else self.api_key
            )
            _validate_header(self.auth_header, value, allow_auth=True)
            headers[self.auth_header] = value
        return headers


def _wire_content(message: NormalizedMessage) -> Any:
    if len(message.content) == 1 and message.content[0].kind is ContentKind.TEXT:
        return message.content[0].text
    parts: list[dict[str, Any]] = []
    for part in message.content:
        if part.kind is ContentKind.TEXT:
            parts.append({"type": "text", "text": part.text})
        elif part.kind is ContentKind.IMAGE_URL:
            parts.append({"type": "image_url", "image_url": {"url": part.url}})
        else:
            value: dict[str, Any] = {"url": part.url}
            if part.media_type is not None:
                value["media_type"] = part.media_type
            parts.append({"type": "audio_url", "audio_url": value})
    return parts or None


def _wire_message(
    message: NormalizedMessage, config: OpenAICompatibleConfig
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "role": message.role.value,
        "content": _wire_content(message),
    }
    if message.name is not None:
        result["name"] = message.name
    if message.tool_call_id is not None:
        result["tool_call_id"] = message.tool_call_id
    if message.tool_calls:
        result["tool_calls"] = [
            {
                "id": call.call_id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": call.arguments_json,
                },
            }
            for call in message.tool_calls
        ]
    extensions = message.provider_fields.get(config.provider_namespace, {})
    if extensions:
        if not isinstance(extensions, Mapping):  # guarded by the contract
            raise _adapter_failure(
                ErrorCategory.INVALID_REQUEST,
                "Provider message fields were invalid.",
            )
        unknown = set(extensions) - {"wire_content", "extra_fields"}
        extra_fields = extensions.get("extra_fields", {})
        if unknown or not isinstance(extra_fields, Mapping):
            raise _adapter_failure(
                ErrorCategory.INVALID_REQUEST,
                "Provider message fields were invalid.",
            )
        blocked = {"role", "content", "name", "tool_call_id", "tool_calls"}
        if blocked.intersection(extra_fields):
            raise _adapter_failure(
                ErrorCategory.INVALID_REQUEST,
                "Provider message fields cannot replace normalized fields.",
            )
        if "wire_content" in extensions:
            result["content"] = _mutable_json(extensions["wire_content"])
        result.update(_mutable_json(extra_fields))
    return result


def _field_is_present(request: NormalizedRequest, name: str) -> bool:
    value = getattr(request, name)
    return bool(value) if name in {"stop", "tools"} else value is not None


def _request_body(
    request: NormalizedRequest, config: OpenAICompatibleConfig, *, stream: bool
) -> dict[str, Any]:
    if request.stream != stream:
        expected = "stream" if request.stream else "generate"
        raise _adapter_failure(
            ErrorCategory.INVALID_REQUEST,
            f"Use the adapter {expected} method for this normalized request.",
        )
    for name in config.unsupported_fields:
        if _field_is_present(request, name):
            raise _adapter_failure(
                ErrorCategory.INVALID_REQUEST,
                f"This deployment does not support normalized field {name!r}.",
            )

    body: dict[str, Any] = dict(config.extra_request_fields)
    body.update(
        {
            "model": request.model_id,
            "messages": [
                _wire_message(message, config) for message in request.messages
            ],
            "stream": stream,
        }
    )
    values: dict[str, Any] = {
        "max_output_tokens": request.max_output_tokens,
        "temperature": request.temperature,
        "top_p": request.top_p,
        "stop": list(request.stop) if request.stop else None,
    }
    for name, value in values.items():
        if value is not None:
            body[config.parameter_aliases.get(name, _DEFAULT_PARAMETER_NAMES[name])] = (
                value
            )
    if request.tools:
        body[config.parameter_aliases.get("tools", "tools")] = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": _mutable_json(tool.input_schema),
                },
            }
            for tool in request.tools
        ]
    if request.response_format is not None:
        body[config.parameter_aliases.get("response_format", "response_format")] = {
            "type": "json_schema",
            "json_schema": {
                "name": request.response_format.name,
                "strict": request.response_format.strict,
                "schema": _mutable_json(request.response_format.schema),
            },
        }
    if stream and config.stream_include_usage:
        body["stream_options"] = {"include_usage": True}

    options = request.provider_options.get(config.provider_namespace, {})
    if options:
        if not isinstance(options, Mapping):  # guarded by contract; keeps type narrow
            raise _adapter_failure(
                ErrorCategory.INVALID_REQUEST, "Provider options are invalid."
            )
        aliased_fields = {
            config.parameter_aliases.get(source, target)
            for source, target in _DEFAULT_PARAMETER_NAMES.items()
        }
        blocked = (
            _CORE_BODY_FIELDS
            | aliased_fields
            | set(config.extra_request_fields)
            | {"stream_options"}
        ).intersection(options)
        if blocked:
            raise _adapter_failure(
                ErrorCategory.INVALID_REQUEST,
                "Provider options cannot replace normalized request fields.",
            )
        body.update(_mutable_json(options))
    return body


def _as_mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _adapter_failure(
            ErrorCategory.INVALID_RESPONSE,
            f"Provider returned an invalid {field_name} value.",
        )
    return value


def _safe_string(value: Any, *, empty: bool = False) -> str | None:
    if (
        not isinstance(value, str)
        or (not empty and not value)
        or _CONTROL.search(value)
    ):
        return None
    return value


def _finish_reason(value: Any) -> FinishReason:
    aliases = {
        "stop": FinishReason.STOP,
        "length": FinishReason.LENGTH,
        "max_tokens": FinishReason.LENGTH,
        "tool_calls": FinishReason.TOOL_CALLS,
        "function_call": FinishReason.TOOL_CALLS,
        "content_filter": FinishReason.CONTENT_FILTER,
        "error": FinishReason.ERROR,
        "cancelled": FinishReason.CANCELLED,
    }
    return aliases.get(value, FinishReason.UNKNOWN)


def _usage(value: Any) -> TokenUsage | None:
    if value is None:
        return None
    data = _as_mapping(value, "usage")

    def integer(name: str) -> int | None:
        item = data.get(name)
        return (
            item
            if isinstance(item, int) and not isinstance(item, bool) and item >= 0
            else None
        )

    prompt_details = data.get("prompt_tokens_details")
    completion_details = data.get("completion_tokens_details")
    cached = (
        prompt_details.get("cached_tokens")
        if isinstance(prompt_details, Mapping)
        else None
    )
    reasoning = (
        completion_details.get("reasoning_tokens")
        if isinstance(completion_details, Mapping)
        else None
    )
    cached_value = cached if isinstance(cached, int) and cached >= 0 else None
    reasoning_value = (
        reasoning if isinstance(reasoning, int) and reasoning >= 0 else None
    )
    return TokenUsage(
        input_tokens=integer("prompt_tokens"),
        output_tokens=integer("completion_tokens"),
        total_tokens=integer("total_tokens"),
        cached_input_tokens=cached_value,
        reasoning_tokens=reasoning_value,
    )


def _tool_calls(value: Any) -> tuple[ToolCall, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise _adapter_failure(
            ErrorCategory.INVALID_RESPONSE, "Provider returned invalid tool calls."
        )
    calls: list[ToolCall] = []
    for item in value:
        call = _as_mapping(item, "tool call")
        function = _as_mapping(call.get("function"), "tool function")
        call_id = _safe_string(call.get("id"))
        name = _safe_string(function.get("name"))
        arguments = _safe_string(function.get("arguments"), empty=True)
        if call_id is None or name is None or arguments is None:
            raise _adapter_failure(
                ErrorCategory.INVALID_RESPONSE,
                "Provider returned an invalid tool call.",
            )
        calls.append(ToolCall(call_id=call_id, name=name, arguments_json=arguments))
    return tuple(calls)


def _json_body(response: httpx.Response) -> Mapping[str, Any]:
    try:
        value = response.json()
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        raise _adapter_failure(
            ErrorCategory.INVALID_RESPONSE,
            "Provider returned a malformed or empty JSON response.",
            status_code=response.status_code,
        ) from None
    return _as_mapping(value, "response")


def _response(
    response: httpx.Response, config: OpenAICompatibleConfig
) -> NormalizedResponse:
    if response.status_code >= 400:
        error_data: Mapping[str, Any] | None = None
        try:
            candidate = response.json()
            if isinstance(candidate, Mapping):
                error_data = candidate
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
            pass
        raise AdapterError(
            _http_error(response.status_code, response.headers, error_data)
        )
    data = _json_body(response)
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise _adapter_failure(
            ErrorCategory.INVALID_RESPONSE,
            "Provider response did not contain a choice.",
        )
    choice = _as_mapping(choices[0], "choice")
    message_data = _as_mapping(choice.get("message"), "message")
    content = message_data.get("content")
    if content is None:
        text = ""
    elif isinstance(content, str):
        text = content
    else:
        raise _adapter_failure(
            ErrorCategory.INVALID_RESPONSE,
            "Provider returned invalid assistant content.",
        )
    calls = _tool_calls(message_data.get("tool_calls"))
    message = NormalizedMessage(
        role=MessageRole.ASSISTANT,
        content=(ContentPart.from_text(text),) if text or not calls else (),
        tool_calls=calls,
    )
    response_id = _safe_string(data.get("id"))
    model_id = _safe_string(data.get("model"))
    if response_id is None or model_id is None:
        raise _adapter_failure(
            ErrorCategory.INVALID_RESPONSE, "Provider response identity was invalid."
        )
    request_id = _request_id(response.headers)
    provider_fields: dict[str, Any] = {}
    if content is None:
        provider_fields["content_was_null"] = True
    if isinstance(choice.get("finish_reason"), str):
        provider_fields["wire_finish_reason"] = choice["finish_reason"]
    for key in ("object", "created", "system_fingerprint", "service_tier"):
        if key in data:
            provider_fields[key] = data[key]
    for key in config.response_extra_fields:
        if key in data:
            provider_fields[key] = data[key]
    for key in ("refusal", "reasoning_content"):
        if key in message_data:
            provider_fields[key] = message_data[key]
    return NormalizedResponse(
        response_id=response_id,
        deployment_alias=config.deployment_alias,
        model_id=model_id,
        message=message,
        finish_reason=_finish_reason(choice.get("finish_reason")),
        usage=_usage(data.get("usage")),
        provider_request_id=request_id,
        provider_fields={config.provider_namespace: provider_fields},
    )


def _request_id(headers: Mapping[str, str]) -> str | None:
    for name in ("x-request-id", "request-id", "x-correlation-id"):
        value = _safe_string(headers.get(name))
        if (
            value is not None
            and _SAFE_IDENTIFIER.fullmatch(value)
            and not _SECRET_VALUE.search(value)
        ):
            return value
    return None


def _retry_after(headers: Mapping[str, str]) -> float | None:
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        result = float(value)
    except ValueError:
        return None
    return result if math.isfinite(result) and result >= 0 else None


def _http_error(
    status: int, headers: Mapping[str, str], data: Mapping[str, Any] | None = None
) -> NormalizedError:
    categories = {
        400: ErrorCategory.INVALID_REQUEST,
        401: ErrorCategory.AUTHENTICATION,
        403: ErrorCategory.PERMISSION,
        404: ErrorCategory.MODEL_NOT_FOUND,
        408: ErrorCategory.TIMEOUT,
        409: ErrorCategory.CONFLICT,
        422: ErrorCategory.INVALID_REQUEST,
        429: ErrorCategory.RATE_LIMIT,
    }
    category = categories.get(
        status, ErrorCategory.UNAVAILABLE if status >= 500 else ErrorCategory.PROVIDER
    )
    messages = {
        ErrorCategory.AUTHENTICATION: "Provider authentication failed.",
        ErrorCategory.PERMISSION: "Provider permission was denied.",
        ErrorCategory.MODEL_NOT_FOUND: "The requested provider model was not found.",
        ErrorCategory.RATE_LIMIT: "Provider rate limit was exceeded.",
        ErrorCategory.TIMEOUT: "Provider request timed out.",
        ErrorCategory.CONFLICT: "Provider request conflicted with current state.",
        ErrorCategory.INVALID_REQUEST: "Provider rejected the request.",
        ErrorCategory.UNAVAILABLE: "Provider service is unavailable.",
        ErrorCategory.PROVIDER: "Provider request failed.",
    }
    provider_code = None
    if data is not None:
        error_value = data.get("error")
        if isinstance(error_value, Mapping):
            candidate = error_value.get("code") or error_value.get("type")
            if (
                isinstance(candidate, str)
                and _SAFE_IDENTIFIER.fullmatch(candidate)
                and not _SECRET_VALUE.search(candidate)
            ):
                provider_code = candidate
    return NormalizedError(
        category=category,
        safe_message=messages[category],
        retryable=status in {408, 409, 429} or status >= 500,
        status_code=status,
        provider_code=provider_code,
        request_id=_request_id(headers),
        retry_after_seconds=_retry_after(headers),
    )


def _adapter_failure(
    category: ErrorCategory,
    message: str,
    *,
    retryable: bool = False,
    status_code: int | None = None,
) -> AdapterError:
    return AdapterError(
        NormalizedError(
            category=category,
            safe_message=message,
            retryable=retryable,
            status_code=status_code,
        )
    )


def _transport_failure(error: Exception) -> AdapterError:
    if isinstance(error, asyncio.CancelledError):
        return _adapter_failure(
            ErrorCategory.CANCELLED, "Provider request was cancelled."
        )
    if isinstance(error, ResponseTooLargeError):
        return _adapter_failure(
            ErrorCategory.INVALID_RESPONSE,
            "Provider response exceeded the configured safety limit.",
        )
    if isinstance(error, TransportTimeoutError):
        return _adapter_failure(
            ErrorCategory.TIMEOUT,
            "Provider request timed out.",
            retryable=True,
        )
    if isinstance(error, TransportSecurityError):
        return _adapter_failure(
            ErrorCategory.INVALID_REQUEST,
            "Provider endpoint failed the configured network security policy.",
        )
    message = str(error).lower()
    category = (
        ErrorCategory.TIMEOUT
        if "timeout" in message or "timed out" in message
        else ErrorCategory.NETWORK
    )
    return _adapter_failure(
        category,
        (
            "Provider request timed out."
            if category is ErrorCategory.TIMEOUT
            else "Provider network request failed."
        ),
        retryable=True,
    )


def _invalid_provider_value() -> AdapterError:
    return _adapter_failure(
        ErrorCategory.INVALID_RESPONSE,
        "Provider returned a value outside the normalized response contract.",
    )


def _stream_error(
    status: int, headers: Mapping[str, str], lines: list[str]
) -> AdapterError:
    data: Mapping[str, Any] | None = None
    try:
        parsed = json.loads("\n".join(lines))
        if isinstance(parsed, Mapping):
            data = parsed
    except (json.JSONDecodeError, ValueError):
        pass
    return AdapterError(_http_error(status, headers, data))


class _SSEDecoder:
    def __init__(self, config: OpenAICompatibleConfig) -> None:
        self.config = config
        self.sequence = 0
        self.started = False
        self.done = False
        self.finish_reason: FinishReason | None = None
        self.response_id: str | None = None
        self.model_id: str | None = None

    def feed(self, line: str) -> tuple[NormalizedStreamEvent, ...]:
        if not line or line.startswith(":") or not line.startswith("data:"):
            return ()
        payload = line[5:].lstrip()
        if payload == "[DONE]":
            self.done = True
            return (
                self._event(
                    StreamEventType.COMPLETE,
                    finish_reason=self.finish_reason or FinishReason.UNKNOWN,
                ),
            )
        try:
            value = json.loads(payload)
        except (json.JSONDecodeError, ValueError):
            return (self.error_event("Provider stream contained malformed JSON."),)
        if not isinstance(value, Mapping):
            return (self.error_event("Provider stream contained an invalid event."),)
        self.response_id = _safe_string(value.get("id")) or self.response_id
        self.model_id = _safe_string(value.get("model")) or self.model_id
        events: list[NormalizedStreamEvent] = []
        if not self.started:
            self.started = True
            events.append(self._event(StreamEventType.START))
        usage = _usage(value.get("usage"))
        if usage is not None:
            events.append(self._event(StreamEventType.USAGE, usage=usage))
        # A provider can report a failure over SSE after sending HTTP 200,
        # including frames where "choices" is null or omitted. Reject the
        # entire frame before forwarding any deltas.
        if value.get("error") is not None:
            events.append(
                self.error_event(
                    "Provider stream reported an error.",
                    category=ErrorCategory.PROVIDER,
                )
            )
            return tuple(events)
        choices = value.get("choices", [])
        if not isinstance(choices, list):
            events.append(self.error_event("Provider stream choices were invalid."))
            return tuple(events)
        if any(
            isinstance(choice, Mapping) and choice.get("finish_reason") == "error"
            for choice in choices
        ):
            events.append(
                self.error_event(
                    "Provider stream reported an error.",
                    category=ErrorCategory.PROVIDER,
                )
            )
            return tuple(events)
        for raw_choice in choices:
            if not isinstance(raw_choice, Mapping):
                events.append(self.error_event("Provider stream choice was invalid."))
                return tuple(events)
            delta = raw_choice.get("delta", {})
            if not isinstance(delta, Mapping):
                events.append(self.error_event("Provider stream delta was invalid."))
                return tuple(events)
            content = delta.get("content")
            if isinstance(content, str) and content:
                events.append(
                    self._event(StreamEventType.CONTENT_DELTA, content_delta=content)
                )
            elif content is not None and not isinstance(content, str):
                events.append(self.error_event("Provider stream content was invalid."))
                return tuple(events)
            raw_calls = delta.get("tool_calls", [])
            if not isinstance(raw_calls, list):
                events.append(
                    self.error_event("Provider tool-call stream delta was invalid.")
                )
                return tuple(events)
            for raw_call in raw_calls:
                if not isinstance(raw_call, Mapping):
                    events.append(
                        self.error_event("Provider tool-call stream delta was invalid.")
                    )
                    return tuple(events)
                index = raw_call.get("index")
                function = raw_call.get("function", {})
                if (
                    not isinstance(index, int)
                    or isinstance(index, bool)
                    or index < 0
                    or not isinstance(function, Mapping)
                ):
                    events.append(
                        self.error_event("Provider tool-call stream delta was invalid.")
                    )
                    return tuple(events)
                events.append(
                    self._event(
                        StreamEventType.TOOL_CALL_DELTA,
                        tool_call_delta=ToolCallDelta(
                            index=index,
                            call_id=_safe_string(raw_call.get("id")),
                            name_delta=_safe_string(function.get("name"), empty=True)
                            or "",
                            arguments_delta=_safe_string(
                                function.get("arguments"), empty=True
                            )
                            or "",
                        ),
                    )
                )
            reason = raw_choice.get("finish_reason")
            if reason is not None and not isinstance(reason, str):
                events.append(
                    self.error_event("Provider stream finish reason was invalid.")
                )
                return tuple(events)
            if reason is not None:
                self.finish_reason = _finish_reason(reason)
        return tuple(events)

    def finish(self) -> tuple[NormalizedStreamEvent, ...]:
        if self.done:
            return ()
        if self.config.require_stream_done:
            return (
                self.error_event(
                    "Provider stream closed before its completion marker."
                ),
            )
        return (
            self._event(
                StreamEventType.COMPLETE,
                finish_reason=self.finish_reason or FinishReason.UNKNOWN,
            ),
        )

    def error_event(
        self, message: str, *, category: ErrorCategory = ErrorCategory.INVALID_RESPONSE
    ) -> NormalizedStreamEvent:
        self.done = True
        return self._event(
            StreamEventType.ERROR,
            error=NormalizedError(
                category=category,
                safe_message=message,
                retryable=False,
            ),
        )

    def _event(
        self, event_type: StreamEventType, **kwargs: Any
    ) -> NormalizedStreamEvent:
        event = NormalizedStreamEvent(
            event_type=event_type,
            sequence=self.sequence,
            response_id=self.response_id,
            model_id=self.model_id,
            **kwargs,
        )
        self.sequence += 1
        return event


def _model_ids(response: httpx.Response) -> tuple[str, ...]:
    if response.status_code >= 400:
        error_data: Mapping[str, Any] | None = None
        try:
            candidate = response.json()
            if isinstance(candidate, Mapping):
                error_data = candidate
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
            pass
        raise AdapterError(
            _http_error(response.status_code, response.headers, error_data)
        )
    data = _json_body(response)
    records = data.get("data")
    if not isinstance(records, list):
        raise _adapter_failure(
            ErrorCategory.INVALID_RESPONSE, "Provider model catalog was invalid."
        )
    result: list[str] = []
    for record in records:
        if not isinstance(record, Mapping):
            raise _adapter_failure(
                ErrorCategory.INVALID_RESPONSE, "Provider model record was invalid."
            )
        model_id = _safe_string(record.get("id"))
        if model_id is None:
            raise _adapter_failure(
                ErrorCategory.INVALID_RESPONSE, "Provider model ID was invalid."
            )
        result.append(model_id)
    return tuple(result)


class SyncOpenAICompatibleAdapter:
    """Synchronous normalized adapter over a bounded request transport."""

    def __init__(
        self, transport: SyncStreamingTransport, config: OpenAICompatibleConfig
    ):
        self.transport = transport
        self.config = config

    def generate(self, request: NormalizedRequest) -> NormalizedResponse:
        body = _request_body(request, self.config, stream=False)
        try:
            response = self.transport.request(
                "POST", self.config.chat_path, headers=self.config.headers(), json=body
            )
            return _response(response, self.config)
        except AdapterError:
            raise
        except (
            TransportRequestError,
            TransportSecurityError,
            ResponseTooLargeError,
            httpx.HTTPError,
        ) as error:
            raise _transport_failure(error) from None
        except (KeyError, TypeError, ValueError):
            raise _invalid_provider_value() from None

    def stream(self, request: NormalizedRequest) -> Iterator[NormalizedStreamEvent]:
        body = _request_body(request, self.config, stream=True)
        try:
            with self.transport.stream(
                "POST", self.config.chat_path, headers=self.config.headers(), json=body
            ) as response:
                if response.status_code >= 400:
                    raise _stream_error(
                        response.status_code,
                        response.headers,
                        [
                            line.decode() if isinstance(line, bytes) else line
                            for line in response.iter_lines()
                        ],
                    )
                decoder = _SSEDecoder(self.config)
                for line in response.iter_lines():
                    yield from decoder.feed(
                        line.decode() if isinstance(line, bytes) else line
                    )
                    if decoder.done:
                        break
                yield from decoder.finish()
        except AdapterError:
            raise
        except (
            TransportRequestError,
            TransportSecurityError,
            ResponseTooLargeError,
            httpx.HTTPError,
        ) as error:
            raise _transport_failure(error) from None
        except (KeyError, TypeError, ValueError):
            raise _invalid_provider_value() from None

    def list_models(self) -> tuple[str, ...]:
        if self.config.models_path is None:
            raise _adapter_failure(
                ErrorCategory.INVALID_REQUEST,
                "Model discovery is disabled for this deployment.",
            )
        try:
            return _model_ids(
                self.transport.request(
                    "GET", self.config.models_path, headers=self.config.headers()
                )
            )
        except AdapterError:
            raise
        except (
            TransportRequestError,
            TransportSecurityError,
            ResponseTooLargeError,
            httpx.HTTPError,
        ) as error:
            raise _transport_failure(error) from None
        except (KeyError, TypeError, ValueError):
            raise _invalid_provider_value() from None


class AsyncOpenAICompatibleAdapter:
    """Asynchronous adapter with normalized-result parity."""

    def __init__(
        self, transport: AsyncStreamingTransport, config: OpenAICompatibleConfig
    ):
        self.transport = transport
        self.config = config

    async def generate(self, request: NormalizedRequest) -> NormalizedResponse:
        body = _request_body(request, self.config, stream=False)
        try:
            response = await self.transport.request(
                "POST", self.config.chat_path, headers=self.config.headers(), json=body
            )
            return _response(response, self.config)
        except AdapterError:
            raise
        except asyncio.CancelledError:
            raise
        except (
            TransportRequestError,
            TransportSecurityError,
            ResponseTooLargeError,
            httpx.HTTPError,
        ) as error:
            raise _transport_failure(error) from None
        except (KeyError, TypeError, ValueError):
            raise _invalid_provider_value() from None

    async def stream(
        self, request: NormalizedRequest
    ) -> AsyncIterator[NormalizedStreamEvent]:
        body = _request_body(request, self.config, stream=True)
        try:
            async with self.transport.stream(
                "POST", self.config.chat_path, headers=self.config.headers(), json=body
            ) as response:
                if response.status_code >= 400:
                    lines = [line async for line in response.aiter_lines()]
                    raise _stream_error(
                        response.status_code,
                        response.headers,
                        [
                            line.decode() if isinstance(line, bytes) else line
                            for line in lines
                        ],
                    )
                decoder = _SSEDecoder(self.config)
                async for line in response.aiter_lines():
                    yield_events = decoder.feed(
                        line.decode() if isinstance(line, bytes) else line
                    )
                    for event in yield_events:
                        yield event
                    if decoder.done:
                        break
                for event in decoder.finish():
                    yield event
        except AdapterError:
            raise
        except asyncio.CancelledError:
            raise
        except (
            TransportRequestError,
            TransportSecurityError,
            ResponseTooLargeError,
            httpx.HTTPError,
        ) as error:
            raise _transport_failure(error) from None
        except (KeyError, TypeError, ValueError):
            raise _invalid_provider_value() from None

    async def list_models(self) -> tuple[str, ...]:
        if self.config.models_path is None:
            raise _adapter_failure(
                ErrorCategory.INVALID_REQUEST,
                "Model discovery is disabled for this deployment.",
            )
        try:
            response = await self.transport.request(
                "GET", self.config.models_path, headers=self.config.headers()
            )
            return _model_ids(response)
        except AdapterError:
            raise
        except asyncio.CancelledError:
            raise
        except (
            TransportRequestError,
            TransportSecurityError,
            ResponseTooLargeError,
            httpx.HTTPError,
        ) as error:
            raise _transport_failure(error) from None
        except (KeyError, TypeError, ValueError):
            raise _invalid_provider_value() from None


__all__ = [
    "AsyncOpenAICompatibleAdapter",
    "OpenAICompatibleConfig",
    "SyncOpenAICompatibleAdapter",
]
