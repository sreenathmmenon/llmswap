"""Compatibility façades for legacy OpenAI-SDK-shaped provider classes.

The public provider classes historically call ``client.chat.completions.create``.
These façades retain that narrow observable shape while executing through the
normalized adapter and a per-operation secure transport.  They are internal;
new callers should use normalized contracts directly.
"""

from __future__ import annotations

import threading
from collections.abc import AsyncIterator, Mapping
from types import SimpleNamespace
from typing import Any, Self

from .adapters.base import AdapterError
from .adapters.openai_compatible import (
    AsyncOpenAICompatibleAdapter,
    SyncOpenAICompatibleAdapter,
)
from .contracts import (
    ContentKind,
    ContentPart,
    ErrorCategory,
    MessageRole,
    NormalizedError,
    NormalizedMessage,
    NormalizedRequest,
    NormalizedResponse,
    ResponseFormat,
    StreamEventType,
    ToolCall,
    ToolDefinition,
)
from .presets import OpenAICompatiblePreset
from .transport import AsyncHTTPTransport, SyncHTTPTransport


class LegacySDKObject(SimpleNamespace):
    """Small SDK-shaped value with the common OpenAI serialization method."""

    def model_dump(self) -> dict[str, Any]:
        def dump(value: Any) -> Any:
            if isinstance(value, LegacySDKObject):
                return {key: dump(item) for key, item in vars(value).items()}
            if isinstance(value, list):
                return [dump(item) for item in value]
            if isinstance(value, dict):
                return {key: dump(item) for key, item in value.items()}
            return value

        return {key: dump(value) for key, value in vars(self).items()}

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


def _invalid_request(message: str) -> AdapterError:
    return AdapterError(
        NormalizedError(
            category=ErrorCategory.INVALID_REQUEST,
            safe_message=message,
            retryable=False,
        )
    )


def _role(value: Any) -> MessageRole:
    try:
        return MessageRole(value)
    except (TypeError, ValueError):
        raise _invalid_request(
            "Legacy message contained an unsupported role."
        ) from None


def _content_parts(value: Any) -> tuple[ContentPart, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (ContentPart.from_text(value),)
    if not isinstance(value, list):
        raise _invalid_request("Legacy message content must be text or multipart.")
    result: list[ContentPart] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise _invalid_request("Legacy multipart content item was invalid.")
        kind = item.get("type")
        if kind in {"text", "input_text"}:
            text = item.get("text")
            if not isinstance(text, str):
                raise _invalid_request("Legacy text content item was invalid.")
            result.append(ContentPart.from_text(text))
        elif kind == "image_url":
            image = item.get("image_url")
            url = image.get("url") if isinstance(image, Mapping) else image
            if not isinstance(url, str):
                raise _invalid_request("Legacy image content item was invalid.")
            result.append(ContentPart(kind=ContentKind.IMAGE_URL, url=url))
        elif kind == "audio_url":
            audio = item.get("audio_url")
            url = audio.get("url") if isinstance(audio, Mapping) else audio
            media_type = audio.get("media_type") if isinstance(audio, Mapping) else None
            if not isinstance(url, str):
                raise _invalid_request("Legacy audio content item was invalid.")
            result.append(
                ContentPart(
                    kind=ContentKind.AUDIO_URL,
                    url=url,
                    media_type=media_type,
                )
            )
        else:
            raise _invalid_request("Legacy multipart content type was unsupported.")
    return tuple(result)


def _legacy_tool_calls(value: Any) -> tuple[ToolCall, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise _invalid_request("Legacy assistant tool calls were invalid.")
    result: list[ToolCall] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise _invalid_request("Legacy assistant tool call was invalid.")
        function = item.get("function")
        if not isinstance(function, Mapping):
            raise _invalid_request("Legacy assistant tool function was invalid.")
        call_id = item.get("id")
        name = function.get("name")
        arguments = function.get("arguments", "")
        if (
            not isinstance(call_id, str)
            or not isinstance(name, str)
            or not isinstance(arguments, str)
        ):
            raise _invalid_request("Legacy assistant tool call was invalid.")
        result.append(ToolCall(call_id=call_id, name=name, arguments_json=arguments))
    return tuple(result)


def normalized_messages(
    messages: Any, *, provider_namespace: str = "openai_compatible"
) -> tuple[NormalizedMessage, ...]:
    """Convert the accepted OpenAI message mapping shape without mutation."""

    if not isinstance(messages, list) or not messages:
        raise _invalid_request("Legacy chat messages must be a non-empty list.")
    result: list[NormalizedMessage] = []
    for item in messages:
        if not isinstance(item, Mapping):
            raise _invalid_request("Legacy chat message was invalid.")
        role = _role(item.get("role"))
        calls = _legacy_tool_calls(item.get("tool_calls"))
        parts = _content_parts(item.get("content"))
        if not parts and not calls:
            # Preserve an explicit empty/null content message as an empty text
            # part so it remains representable in the normalized contract.
            parts = (ContentPart.from_text(""),)
        name = item.get("name")
        tool_call_id = item.get("tool_call_id")
        extra_fields = {
            key: item[key]
            for key in ("function_call", "refusal", "audio")
            if key in item
        }
        legacy_fields = {
            "wire_content": item.get("content"),
            "extra_fields": extra_fields,
        }
        result.append(
            NormalizedMessage(
                role=role,
                content=parts,
                name=name,
                tool_call_id=tool_call_id,
                tool_calls=calls,
                provider_fields={provider_namespace: legacy_fields},
            )
        )
    return tuple(result)


def _tool_definitions(value: Any) -> tuple[ToolDefinition, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise _invalid_request("Legacy tools must be a list.")
    result: list[ToolDefinition] = []
    for item in value:
        if not isinstance(item, Mapping) or item.get("type") != "function":
            raise _invalid_request("Legacy tool definition was invalid.")
        function = item.get("function")
        if not isinstance(function, Mapping):
            raise _invalid_request("Legacy tool function was invalid.")
        name = function.get("name")
        description = function.get("description")
        parameters = function.get("parameters", {})
        if not isinstance(name, str) or not isinstance(parameters, Mapping):
            raise _invalid_request("Legacy tool function was invalid.")
        result.append(
            ToolDefinition(
                name=name,
                description=description,
                input_schema=parameters,
            )
        )
    return tuple(result)


def _response_format(value: Any) -> ResponseFormat | None:
    if value is None:
        return None
    if not isinstance(value, Mapping) or value.get("type") != "json_schema":
        raise _invalid_request("Legacy response format was unsupported.")
    definition = value.get("json_schema")
    if not isinstance(definition, Mapping):
        raise _invalid_request("Legacy JSON Schema response format was invalid.")
    name = definition.get("name")
    schema = definition.get("schema")
    strict = definition.get("strict", True)
    if (
        not isinstance(name, str)
        or not isinstance(schema, Mapping)
        or not isinstance(strict, bool)
    ):
        raise _invalid_request("Legacy JSON Schema response format was invalid.")
    return ResponseFormat(
        name=name,
        schema=schema,
        strict=strict,
    )


def normalized_request(
    kwargs: Mapping[str, Any], *, provider_namespace: str
) -> NormalizedRequest:
    """Translate the legacy create kwargs to the accepted normalized request."""

    values = dict(kwargs)
    model = values.pop("model", None)
    messages = values.pop("messages", None)
    stream = values.pop("stream", False)
    max_tokens = values.pop("max_tokens", None)
    max_completion_tokens = values.pop("max_completion_tokens", None)
    if max_tokens is not None and max_completion_tokens is not None:
        raise _invalid_request("Only one legacy output-token limit may be supplied.")
    temperature = values.pop("temperature", None)
    top_p = values.pop("top_p", None)
    raw_stop = values.pop("stop", ())
    stop: tuple[str, ...]
    if isinstance(raw_stop, str):
        stop = (raw_stop,)
    elif raw_stop is None:
        stop = ()
    elif isinstance(raw_stop, (list, tuple)):
        stop = tuple(raw_stop)
    else:
        raise _invalid_request("Legacy stop sequences were invalid.")
    tools = _tool_definitions(values.pop("tools", None))
    response_format = _response_format(values.pop("response_format", None))
    # Existing stream methods did not request usage trailers. The preset owns
    # that behavior, so a compatible stream_options value is consumed here.
    values.pop("stream_options", None)
    if not isinstance(model, str) or not model:
        raise _invalid_request("Legacy request requires a model.")
    if not isinstance(stream, bool):
        raise _invalid_request("Legacy stream flag must be a bool.")
    provider_options = {provider_namespace: values} if values else {}
    return NormalizedRequest(
        model_id=model,
        messages=normalized_messages(messages, provider_namespace=provider_namespace),
        stream=stream,
        max_output_tokens=(
            max_tokens if max_tokens is not None else max_completion_tokens
        ),
        temperature=temperature,
        top_p=top_p,
        stop=stop,
        tools=tools,
        response_format=response_format,
        provider_options=provider_options,
    )


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def legacy_completion(response: NormalizedResponse, namespace: str) -> Any:
    """Return the narrow SDK-shaped value consumed by legacy providers."""

    fields = response.provider_fields.get(namespace, {})
    text = "".join(
        part.text or ""
        for part in response.message.content
        if part.kind is ContentKind.TEXT
    )
    content: str | None = None if fields.get("content_was_null") else text
    tool_calls = [
        LegacySDKObject(
            id=call.call_id,
            type="function",
            function=LegacySDKObject(
                name=call.name,
                arguments=call.arguments_json,
            ),
        )
        for call in response.message.tool_calls
    ]
    usage = None
    if response.usage is not None:
        usage = LegacySDKObject(
            prompt_tokens=response.usage.input_tokens,
            completion_tokens=response.usage.output_tokens,
            total_tokens=response.usage.total_tokens,
        )
    finish_reason = fields.get("wire_finish_reason", response.finish_reason.value)
    completion = LegacySDKObject(
        id=response.response_id,
        model=response.model_id,
        choices=[
            LegacySDKObject(
                index=0,
                message=LegacySDKObject(
                    role="assistant", content=content, tool_calls=tool_calls
                ),
                finish_reason=finish_reason,
            )
        ],
        usage=usage,
    )
    for name, value in fields.items():
        if name not in {"content_was_null", "wire_finish_reason"}:
            setattr(completion, name, _thaw(value))
    return completion


class _SyncCompletions:
    def __init__(self, owner: SyncOpenAICompatibleClientFacade) -> None:
        self._owner = owner

    def create(self, **kwargs: Any) -> Any:
        self._owner._ensure_open()
        request = normalized_request(
            kwargs, provider_namespace=self._owner.preset.preset_id
        )
        if request.stream:
            raise _invalid_request(
                "Synchronous legacy streaming is not enabled for this provider."
            )
        response = self._owner._get_adapter().generate(request)
        return legacy_completion(response, self._owner.preset.preset_id)


class SyncOpenAICompatibleClientFacade:
    """Minimal synchronous ``client.chat.completions`` compatibility tree."""

    def __init__(
        self,
        preset: OpenAICompatiblePreset,
        api_key: str,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        self.preset = preset
        self._api_key = api_key
        self.timeout_seconds = timeout_seconds
        self._closed = False
        self._adapter_lock = threading.Lock()
        self._transport: SyncHTTPTransport | None = None
        self._adapter: SyncOpenAICompatibleAdapter | None = None
        self.chat = SimpleNamespace(completions=_SyncCompletions(self))

    def _ensure_open(self) -> None:
        if self._closed:
            raise _invalid_request("Legacy provider client is closed.")

    def _get_adapter(self) -> SyncOpenAICompatibleAdapter:
        with self._adapter_lock:
            self._ensure_open()
            if self._adapter is None:
                self._transport = SyncHTTPTransport(
                    self.preset.transport_config(timeout_seconds=self.timeout_seconds),
                    sensitive_values=(self._api_key,),
                )
                self._adapter = SyncOpenAICompatibleAdapter(
                    self._transport, self.preset.adapter_config(self._api_key)
                )
            return self._adapter

    def close(self) -> None:
        with self._adapter_lock:
            if not self._closed:
                self._closed = True
                if self._transport is not None:
                    self._transport.close()

    def __enter__(self) -> Self:
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


class _AsyncCompletions:
    def __init__(self, owner: AsyncOpenAICompatibleClientFacade) -> None:
        self._owner = owner

    async def create(self, **kwargs: Any) -> Any:
        self._owner._ensure_open()
        request = normalized_request(
            kwargs, provider_namespace=self._owner.preset.preset_id
        )
        if request.stream:
            return self._stream(request)
        response = await self._owner._get_adapter().generate(request)
        return legacy_completion(response, self._owner.preset.preset_id)

    async def _stream(self, request: NormalizedRequest) -> AsyncIterator[Any]:
        self._owner._ensure_open()
        async for event in self._owner._get_adapter().stream(request):
            if event.event_type is StreamEventType.ERROR:
                if event.error is None:
                    raise AdapterError(
                        NormalizedError(
                            category=ErrorCategory.INVALID_RESPONSE,
                            safe_message=(
                                "Provider stream returned an invalid error event."
                            ),
                            retryable=False,
                        )
                    )
                raise AdapterError(event.error)
            if event.event_type is not StreamEventType.CONTENT_DELTA:
                continue
            yield LegacySDKObject(
                id=event.response_id,
                model=event.model_id,
                choices=[
                    LegacySDKObject(
                        index=0,
                        delta=LegacySDKObject(content=event.content_delta),
                        finish_reason=None,
                    )
                ],
            )


class AsyncOpenAICompatibleClientFacade:
    """Minimal asynchronous ``client.chat.completions`` compatibility tree."""

    def __init__(
        self,
        preset: OpenAICompatiblePreset,
        api_key: str,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        self.preset = preset
        self._api_key = api_key
        self.timeout_seconds = timeout_seconds
        self._closed = False
        self._transport: AsyncHTTPTransport | None = None
        self._adapter: AsyncOpenAICompatibleAdapter | None = None
        self.chat = SimpleNamespace(completions=_AsyncCompletions(self))

    def _ensure_open(self) -> None:
        if self._closed:
            raise _invalid_request("Legacy provider client is closed.")

    def _get_adapter(self) -> AsyncOpenAICompatibleAdapter:
        self._ensure_open()
        if self._adapter is None:
            self._transport = AsyncHTTPTransport(
                self.preset.transport_config(timeout_seconds=self.timeout_seconds),
                sensitive_values=(self._api_key,),
            )
            self._adapter = AsyncOpenAICompatibleAdapter(
                self._transport, self.preset.adapter_config(self._api_key)
            )
        return self._adapter

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._transport is not None:
                await self._transport.close()

    async def aclose(self) -> None:
        await self.close()

    async def __aenter__(self) -> Self:
        self._ensure_open()
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        await self.close()


__all__ = [
    "AsyncOpenAICompatibleClientFacade",
    "LegacySDKObject",
    "SyncOpenAICompatibleClientFacade",
    "legacy_completion",
    "normalized_messages",
    "normalized_request",
]
