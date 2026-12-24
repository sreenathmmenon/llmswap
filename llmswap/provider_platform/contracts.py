"""Provider-neutral request, response, stream, and error contracts.

The contracts are immutable value objects. They describe normalized data but
perform no provider translation, transport, retries, or routing.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any


class MessageRole(str, Enum):
    SYSTEM = "system"
    DEVELOPER = "developer"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    FUNCTION = "function"


class ContentKind(str, Enum):
    TEXT = "text"
    IMAGE_URL = "image_url"
    AUDIO_URL = "audio_url"


class FinishReason(str, Enum):
    STOP = "stop"
    LENGTH = "length"
    TOOL_CALLS = "tool_calls"
    CONTENT_FILTER = "content_filter"
    ERROR = "error"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


class StreamEventType(str, Enum):
    START = "start"
    CONTENT_DELTA = "content_delta"
    TOOL_CALL_DELTA = "tool_call_delta"
    USAGE = "usage"
    COMPLETE = "complete"
    ERROR = "error"


class ErrorCategory(str, Enum):
    AUTHENTICATION = "authentication"
    PERMISSION = "permission"
    INVALID_REQUEST = "invalid_request"
    MODEL_NOT_FOUND = "model_not_found"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    CONFLICT = "conflict"
    NETWORK = "network"
    UNAVAILABLE = "unavailable"
    INVALID_RESPONSE = "invalid_response"
    CANCELLED = "cancelled"
    PROVIDER = "provider"
    UNKNOWN = "unknown"


_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_NAMESPACE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_SENSITIVE_KEY = re.compile(
    r"(?:^|[_-])(?:api[_-]?key|token|secret|password|authorization|cookie)(?:$|[_-])",
    re.IGNORECASE,
)
_SENSITIVE_KEY_NAMES = frozenset(
    {
        "apikey",
        "accesstoken",
        "authtoken",
        "authorization",
        "clientsecret",
        "cookie",
        "password",
        "secret",
        "token",
    }
)
_SECRET_PATTERNS = (
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{12,}={0,2}"),
    re.compile(r"\b(?:sk-(?:proj-)?|sk-ant-|pplx-|xai-|gsk_)[A-Za-z0-9_-]{12,}\b"),
    re.compile(
        r"(?i)\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|password)"
        r"\s*[:=]\s*['\"]?[^\s,'\"]{8,}"
    ),
)

# Normalized content must be large enough for modern long-context models while
# remaining bounded before provider serialization. Character and UTF-8 byte
# limits are both enforced because a character can occupy up to four bytes.
MAX_CONTENT_PART_CHARACTERS = 1_000_000
MAX_MESSAGE_CONTENT_BYTES = 8 * 1024 * 1024
MAX_REQUEST_CONTENT_BYTES = 8 * 1024 * 1024


def _require_string(
    value: object,
    field: str,
    *,
    allow_empty: bool = False,
    max_length: int = 1_000_000,
) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if not allow_empty and not value:
        raise ValueError(f"{field} must be non-empty")
    if len(value) > max_length:
        raise ValueError(f"{field} must not exceed {max_length} characters")
    if _CONTROL_CHARACTERS.search(value):
        raise ValueError(f"{field} must not contain unsafe control characters")
    return value


def _optional_string(
    value: object,
    field: str,
    *,
    allow_empty: bool = False,
    max_length: int = 1_000_000,
) -> None:
    if value is not None:
        _require_string(value, field, allow_empty=allow_empty, max_length=max_length)


def _require_enum(value: object, expected: type, field: str) -> None:
    if not isinstance(value, expected):
        raise TypeError(f"{field} must be a {expected.__name__}")


def _freeze_json(value: Any, path: str = "value") -> Any:
    """Validate and deeply freeze JSON-like data."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must not contain non-finite numbers")
        return value
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise TypeError(f"{path} keys must be non-empty strings")
            result[key] = _freeze_json(item, f"{path}.{key}")
        return MappingProxyType(result)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item, f"{path}[]") for item in value)
    raise TypeError(f"{path} must contain JSON-compatible values")


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _redact_text(value: str) -> str:
    result = value
    for pattern in _SECRET_PATTERNS:
        result = pattern.sub("[REDACTED]", result)
    return result


def _is_sensitive_key(value: str) -> bool:
    if _SENSITIVE_KEY.search(value):
        return True
    normalized = re.sub(r"[^a-z0-9]", "", value.lower())
    return any(
        normalized.endswith((marker, f"{marker}value"))
        for marker in _SENSITIVE_KEY_NAMES
    )


def _sanitize_diagnostics(value: Any) -> Any:
    """Remove likely credentials before retaining diagnostic provider data."""

    if isinstance(value, str):
        return _redact_text(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, Mapping):
        sanitized = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise TypeError("diagnostic mapping keys must be non-empty strings")
            sanitized[key] = (
                "[REDACTED]" if _is_sensitive_key(key) else _sanitize_diagnostics(item)
            )
        return sanitized
    if isinstance(value, (list, tuple)):
        return [_sanitize_diagnostics(item) for item in value]
    raise TypeError("diagnostic data must contain JSON-compatible values")


def _reject_credentials(value: Any, path: str) -> None:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if not isinstance(key, str) or not key:
                raise TypeError(f"{path} keys must be non-empty strings")
            if _is_sensitive_key(key):
                raise ValueError(
                    "provider_options must not contain credentials; use a "
                    "Deployment credential reference"
                )
            _reject_credentials(nested, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for nested in value:
            _reject_credentials(nested, f"{path}[]")


def _validate_provider_options(value: Mapping[str, Any]) -> None:
    for namespace, options in value.items():
        if not _NAMESPACE.fullmatch(namespace):
            raise ValueError(
                "provider_options keys must be protocol or provider namespaces"
            )
        if not isinstance(options, Mapping):
            raise TypeError("each provider_options namespace must contain a mapping")
        _reject_credentials(options, f"provider_options.{namespace}")


@dataclass(frozen=True)
class ContentPart:
    """One normalized text or remotely referenced media content part."""

    kind: ContentKind
    text: str | None = None
    url: str | None = None
    media_type: str | None = None

    def __post_init__(self) -> None:
        _require_enum(self.kind, ContentKind, "kind")
        _optional_string(
            self.text,
            "text",
            allow_empty=True,
            max_length=MAX_CONTENT_PART_CHARACTERS,
        )
        _optional_string(self.url, "url", max_length=8192)
        _optional_string(self.media_type, "media_type", max_length=128)
        if self.kind is ContentKind.TEXT:
            if self.text is None or self.url is not None or self.media_type is not None:
                raise ValueError("text content requires text and cannot contain media")
        elif self.url is None or self.text is not None:
            raise ValueError("media content requires url and cannot contain text")

    @classmethod
    def from_text(cls, text: str) -> ContentPart:
        return cls(kind=ContentKind.TEXT, text=text)

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {"type": self.kind.value}
        if self.text is not None:
            result["text"] = self.text
        if self.url is not None:
            result["url"] = self.url
        if self.media_type is not None:
            result["media_type"] = self.media_type
        return result


@dataclass(frozen=True)
class ToolCall:
    """A complete normalized tool call with opaque JSON arguments text."""

    call_id: str
    name: str
    arguments_json: str

    def __post_init__(self) -> None:
        _require_string(self.call_id, "call_id", max_length=512)
        _require_string(self.name, "name", max_length=256)
        _require_string(
            self.arguments_json,
            "arguments_json",
            allow_empty=True,
            max_length=1_000_000,
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.call_id,
            "name": self.name,
            "arguments_json": self.arguments_json,
        }


@dataclass(frozen=True)
class NormalizedMessage:
    """One provider-neutral conversation message."""

    role: MessageRole
    content: tuple[ContentPart, ...] = ()
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    provider_fields: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_enum(self.role, MessageRole, "role")
        if not isinstance(self.content, tuple) or not all(
            isinstance(item, ContentPart) for item in self.content
        ):
            raise TypeError("content must be a tuple of ContentPart values")
        if not isinstance(self.tool_calls, tuple) or not all(
            isinstance(item, ToolCall) for item in self.tool_calls
        ):
            raise TypeError("tool_calls must be a tuple of ToolCall values")
        content_bytes = sum(
            len(value.encode("utf-8"))
            for part in self.content
            for value in (part.text, part.url, part.media_type)
            if value is not None
        ) + sum(
            len(call.arguments_json.encode("utf-8"))
            + len(call.call_id.encode("utf-8"))
            + len(call.name.encode("utf-8"))
            for call in self.tool_calls
        )
        if content_bytes > MAX_MESSAGE_CONTENT_BYTES:
            raise ValueError(
                f"message content must not exceed {MAX_MESSAGE_CONTENT_BYTES} UTF-8 bytes"
            )
        if not isinstance(self.provider_fields, Mapping):
            raise TypeError("provider_fields must be a mapping")
        for namespace, fields in self.provider_fields.items():
            if not isinstance(namespace, str) or not _NAMESPACE.fullmatch(namespace):
                raise ValueError(
                    "provider_fields keys must be protocol or provider namespaces"
                )
            if not isinstance(fields, Mapping):
                raise TypeError("each provider_fields namespace must contain a mapping")
        object.__setattr__(
            self,
            "provider_fields",
            _freeze_json(self.provider_fields, "provider_fields"),
        )
        _optional_string(self.name, "name", max_length=256)
        _optional_string(self.tool_call_id, "tool_call_id", max_length=512)
        if self.role is MessageRole.TOOL and self.tool_call_id is None:
            raise ValueError("tool messages require tool_call_id")
        if self.role is not MessageRole.TOOL and self.tool_call_id is not None:
            raise ValueError("only tool messages may specify tool_call_id")
        if self.tool_calls and self.role is not MessageRole.ASSISTANT:
            raise ValueError("only assistant messages may contain tool_calls")
        if not self.content and not self.tool_calls:
            raise ValueError("messages require content or an assistant tool call")

    @classmethod
    def text(cls, role: MessageRole, text: str, **kwargs: Any) -> NormalizedMessage:
        return cls(role=role, content=(ContentPart.from_text(text),), **kwargs)

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "role": self.role.value,
            "content": [part.to_dict() for part in self.content],
        }
        if self.name is not None:
            result["name"] = self.name
        if self.tool_call_id is not None:
            result["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            result["tool_calls"] = [item.to_dict() for item in self.tool_calls]
        if self.provider_fields:
            result["provider_fields"] = _thaw_json(self.provider_fields)
        return result


@dataclass(frozen=True)
class ToolDefinition:
    """A normalized callable tool and its JSON Schema input contract."""

    name: str
    input_schema: Mapping[str, Any]
    description: str | None = None

    def __post_init__(self) -> None:
        _require_string(self.name, "name", max_length=256)
        _optional_string(self.description, "description", max_length=8192)
        if not isinstance(self.input_schema, Mapping):
            raise TypeError("input_schema must be a mapping")
        object.__setattr__(
            self, "input_schema", _freeze_json(self.input_schema, "input_schema")
        )

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "name": self.name,
            "input_schema": _thaw_json(self.input_schema),
        }
        if self.description is not None:
            result["description"] = self.description
        return result


@dataclass(frozen=True)
class ResponseFormat:
    """A named JSON Schema requested as structured output."""

    name: str
    schema: Mapping[str, Any]
    strict: bool = True

    def __post_init__(self) -> None:
        _require_string(self.name, "name", max_length=256)
        if not isinstance(self.schema, Mapping):
            raise TypeError("schema must be a mapping")
        object.__setattr__(self, "schema", _freeze_json(self.schema, "schema"))
        if not isinstance(self.strict, bool):
            raise TypeError("strict must be a bool")

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "schema": _thaw_json(self.schema),
            "strict": self.strict,
        }


@dataclass(frozen=True)
class NormalizedRequest:
    """A provider-neutral generation request."""

    model_id: str
    messages: tuple[NormalizedMessage, ...]
    stream: bool = False
    max_output_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stop: tuple[str, ...] = ()
    tools: tuple[ToolDefinition, ...] = ()
    response_format: ResponseFormat | None = None
    provider_options: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_string(self.model_id, "model_id", max_length=512)
        if not isinstance(self.messages, tuple) or not self.messages:
            raise TypeError("messages must be a non-empty tuple")
        if not all(isinstance(item, NormalizedMessage) for item in self.messages):
            raise TypeError("messages must contain NormalizedMessage values")
        request_content_bytes = sum(
            len(value.encode("utf-8"))
            for message in self.messages
            for part in message.content
            for value in (part.text, part.url, part.media_type)
            if value is not None
        ) + sum(
            len(call.arguments_json.encode("utf-8"))
            + len(call.call_id.encode("utf-8"))
            + len(call.name.encode("utf-8"))
            for message in self.messages
            for call in message.tool_calls
        )
        if request_content_bytes > MAX_REQUEST_CONTENT_BYTES:
            raise ValueError(
                f"request content must not exceed {MAX_REQUEST_CONTENT_BYTES} UTF-8 bytes"
            )
        if not isinstance(self.stream, bool):
            raise TypeError("stream must be a bool")
        if self.max_output_tokens is not None:
            if isinstance(self.max_output_tokens, bool) or not isinstance(
                self.max_output_tokens, int
            ):
                raise TypeError("max_output_tokens must be an integer")
            if self.max_output_tokens <= 0:
                raise ValueError("max_output_tokens must be greater than zero")
        for field_name, value in (
            ("temperature", self.temperature),
            ("top_p", self.top_p),
        ):
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError(f"{field_name} must be a number")
                if not math.isfinite(float(value)):
                    raise ValueError(f"{field_name} must be finite")
        if self.temperature is not None and not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if self.top_p is not None and not 0 <= self.top_p <= 1:
            raise ValueError("top_p must be between 0 and 1")
        if not isinstance(self.stop, tuple) or not all(
            isinstance(item, str) and item for item in self.stop
        ):
            raise TypeError("stop must be a tuple of non-empty strings")
        if len(self.stop) > 16:
            raise ValueError("stop must contain at most 16 sequences")
        if not isinstance(self.tools, tuple) or not all(
            isinstance(item, ToolDefinition) for item in self.tools
        ):
            raise TypeError("tools must be a tuple of ToolDefinition values")
        tool_names = [item.name for item in self.tools]
        if len(set(tool_names)) != len(tool_names):
            raise ValueError("tools must have unique names")
        if self.response_format is not None and not isinstance(
            self.response_format, ResponseFormat
        ):
            raise TypeError("response_format must be a ResponseFormat")
        if not isinstance(self.provider_options, Mapping):
            raise TypeError("provider_options must be a mapping")
        _validate_provider_options(self.provider_options)
        object.__setattr__(
            self,
            "provider_options",
            _freeze_json(self.provider_options, "provider_options"),
        )
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(
            self,
            "metadata",
            _freeze_json(_sanitize_diagnostics(self.metadata), "metadata"),
        )

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "model_id": self.model_id,
            "messages": [message.to_dict() for message in self.messages],
            "stream": self.stream,
            "provider_options": _thaw_json(self.provider_options),
            "metadata": _thaw_json(self.metadata),
        }
        if self.max_output_tokens is not None:
            result["max_output_tokens"] = self.max_output_tokens
        if self.temperature is not None:
            result["temperature"] = float(self.temperature)
        if self.top_p is not None:
            result["top_p"] = float(self.top_p)
        if self.stop:
            result["stop"] = list(self.stop)
        if self.tools:
            result["tools"] = [tool.to_dict() for tool in self.tools]
        if self.response_format is not None:
            result["response_format"] = self.response_format.to_dict()
        return result


@dataclass(frozen=True)
class TokenUsage:
    """Normalized token accounting. Missing values stay unknown."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cached_input_tokens: int | None = None
    reasoning_tokens: int | None = None

    def __post_init__(self) -> None:
        for field_name, value in (
            ("input_tokens", self.input_tokens),
            ("output_tokens", self.output_tokens),
            ("total_tokens", self.total_tokens),
            ("cached_input_tokens", self.cached_input_tokens),
            ("reasoning_tokens", self.reasoning_tokens),
        ):
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise TypeError(f"{field_name} must be an integer")
                if value < 0:
                    raise ValueError(f"{field_name} must be non-negative")
        if (
            self.input_tokens is not None
            and self.output_tokens is not None
            and self.total_tokens is not None
            and self.total_tokens < self.input_tokens + self.output_tokens
        ):
            raise ValueError("total_tokens cannot be less than input plus output")

    def to_dict(self) -> dict[str, int | None]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "reasoning_tokens": self.reasoning_tokens,
        }


@dataclass(frozen=True)
class NormalizedError:
    """A secret-safe provider error record, never a raw SDK exception/body."""

    category: ErrorCategory
    safe_message: str
    retryable: bool = False
    status_code: int | None = None
    provider_code: str | None = None
    request_id: str | None = None
    retry_after_seconds: float | None = None
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_enum(self.category, ErrorCategory, "category")
        _require_string(self.safe_message, "safe_message", max_length=8192)
        object.__setattr__(self, "safe_message", _redact_text(self.safe_message))
        if not isinstance(self.retryable, bool):
            raise TypeError("retryable must be a bool")
        if self.status_code is not None:
            if isinstance(self.status_code, bool) or not isinstance(
                self.status_code, int
            ):
                raise TypeError("status_code must be an integer")
            if not 100 <= self.status_code <= 599:
                raise ValueError("status_code must be a valid HTTP status")
        _optional_string(self.provider_code, "provider_code", max_length=256)
        _optional_string(self.request_id, "request_id", max_length=512)
        if self.retry_after_seconds is not None:
            if isinstance(self.retry_after_seconds, bool) or not isinstance(
                self.retry_after_seconds, (int, float)
            ):
                raise TypeError("retry_after_seconds must be a number")
            if (
                not math.isfinite(float(self.retry_after_seconds))
                or self.retry_after_seconds < 0
            ):
                raise ValueError("retry_after_seconds must be finite and non-negative")
        if not isinstance(self.details, Mapping):
            raise TypeError("details must be a mapping")
        object.__setattr__(
            self,
            "details",
            _freeze_json(_sanitize_diagnostics(self.details), "details"),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "category": self.category.value,
            "message": self.safe_message,
            "retryable": self.retryable,
            "status_code": self.status_code,
            "provider_code": self.provider_code,
            "request_id": self.request_id,
            "retry_after_seconds": self.retry_after_seconds,
            "details": _thaw_json(self.details),
        }


@dataclass(frozen=True)
class NormalizedResponse:
    """A complete normalized generation response."""

    response_id: str
    deployment_alias: str
    model_id: str
    message: NormalizedMessage
    finish_reason: FinishReason = FinishReason.UNKNOWN
    usage: TokenUsage | None = None
    provider_request_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    provider_fields: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_string(self.response_id, "response_id", max_length=512)
        _require_string(self.deployment_alias, "deployment_alias", max_length=128)
        _require_string(self.model_id, "model_id", max_length=512)
        if not isinstance(self.message, NormalizedMessage):
            raise TypeError("message must be a NormalizedMessage")
        if self.message.role is not MessageRole.ASSISTANT:
            raise ValueError("response message must have the assistant role")
        _require_enum(self.finish_reason, FinishReason, "finish_reason")
        if self.usage is not None and not isinstance(self.usage, TokenUsage):
            raise TypeError("usage must be TokenUsage")
        _optional_string(
            self.provider_request_id, "provider_request_id", max_length=512
        )
        for field_name in ("metadata", "provider_fields"):
            value = getattr(self, field_name)
            if not isinstance(value, Mapping):
                raise TypeError(f"{field_name} must be a mapping")
            object.__setattr__(
                self,
                field_name,
                _freeze_json(_sanitize_diagnostics(value), field_name),
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "response_id": self.response_id,
            "deployment_alias": self.deployment_alias,
            "model_id": self.model_id,
            "message": self.message.to_dict(),
            "finish_reason": self.finish_reason.value,
            "usage": self.usage.to_dict() if self.usage is not None else None,
            "provider_request_id": self.provider_request_id,
            "metadata": _thaw_json(self.metadata),
            "provider_fields": _thaw_json(self.provider_fields),
        }


@dataclass(frozen=True)
class ToolCallDelta:
    """Incremental tool-call data from a stream."""

    index: int
    call_id: str | None = None
    name_delta: str = ""
    arguments_delta: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.index, bool) or not isinstance(self.index, int):
            raise TypeError("index must be an integer")
        if self.index < 0:
            raise ValueError("index must be non-negative")
        _optional_string(self.call_id, "call_id", max_length=512)
        _require_string(self.name_delta, "name_delta", allow_empty=True, max_length=256)
        _require_string(
            self.arguments_delta,
            "arguments_delta",
            allow_empty=True,
            max_length=1_000_000,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "call_id": self.call_id,
            "name_delta": self.name_delta,
            "arguments_delta": self.arguments_delta,
        }


@dataclass(frozen=True)
class NormalizedStreamEvent:
    """One ordered provider-neutral streaming event."""

    event_type: StreamEventType
    sequence: int
    response_id: str | None = None
    model_id: str | None = None
    content_delta: str = ""
    tool_call_delta: ToolCallDelta | None = None
    usage: TokenUsage | None = None
    finish_reason: FinishReason | None = None
    error: NormalizedError | None = None

    def __post_init__(self) -> None:
        _require_enum(self.event_type, StreamEventType, "event_type")
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int):
            raise TypeError("sequence must be an integer")
        if self.sequence < 0:
            raise ValueError("sequence must be non-negative")
        _optional_string(self.response_id, "response_id", max_length=512)
        _optional_string(self.model_id, "model_id", max_length=512)
        _require_string(
            self.content_delta,
            "content_delta",
            allow_empty=True,
            max_length=1_000_000,
        )
        if self.tool_call_delta is not None and not isinstance(
            self.tool_call_delta, ToolCallDelta
        ):
            raise TypeError("tool_call_delta must be a ToolCallDelta")
        if self.usage is not None and not isinstance(self.usage, TokenUsage):
            raise TypeError("usage must be TokenUsage")
        if self.finish_reason is not None:
            _require_enum(self.finish_reason, FinishReason, "finish_reason")
        if self.error is not None and not isinstance(self.error, NormalizedError):
            raise TypeError("error must be a NormalizedError")
        expected_payload = {
            StreamEventType.CONTENT_DELTA: bool(self.content_delta),
            StreamEventType.TOOL_CALL_DELTA: self.tool_call_delta is not None,
            StreamEventType.USAGE: self.usage is not None,
            StreamEventType.ERROR: self.error is not None,
        }
        if (
            self.event_type in expected_payload
            and not expected_payload[self.event_type]
        ):
            raise ValueError(f"{self.event_type.value} event requires its payload")
        if self.event_type is StreamEventType.COMPLETE and self.finish_reason is None:
            raise ValueError("complete event requires finish_reason")
        if self.event_type is not StreamEventType.ERROR and self.error is not None:
            raise ValueError("only error events may contain an error")

    def to_dict(self) -> dict[str, object]:
        return {
            "type": self.event_type.value,
            "sequence": self.sequence,
            "response_id": self.response_id,
            "model_id": self.model_id,
            "content_delta": self.content_delta,
            "tool_call_delta": (
                self.tool_call_delta.to_dict()
                if self.tool_call_delta is not None
                else None
            ),
            "usage": self.usage.to_dict() if self.usage is not None else None,
            "finish_reason": (
                self.finish_reason.value if self.finish_reason is not None else None
            ),
            "error": self.error.to_dict() if self.error is not None else None,
        }
