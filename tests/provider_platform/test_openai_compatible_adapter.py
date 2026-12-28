from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from llmswap.provider_platform.adapters import (
    AdapterError,
    AsyncOpenAICompatibleAdapter,
    OpenAICompatibleConfig,
    SyncOpenAICompatibleAdapter,
)
from llmswap.provider_platform.contracts import (
    ContentKind,
    ContentPart,
    ErrorCategory,
    FinishReason,
    MessageRole,
    NormalizedMessage,
    NormalizedRequest,
    ResponseFormat,
    StreamEventType,
    ToolCall,
    ToolDefinition,
)
from llmswap.provider_platform.transport import (
    AsyncHTTPTransport,
    HTTPTransportConfig,
    SyncHTTPTransport,
)
from tests.provider_platform.conformance import OpenAIConformanceServer


def _request(*, stream: bool = False) -> NormalizedRequest:
    return NormalizedRequest(
        model_id="opaque:model/id",
        messages=(NormalizedMessage.text(MessageRole.USER, "héllo 世界"),),
        stream=stream,
    )


def _config(**kwargs) -> OpenAICompatibleConfig:
    return OpenAICompatibleConfig(deployment_alias="conformance", **kwargs)


def _sync(server: OpenAIConformanceServer, **config_kwargs):
    transport = SyncHTTPTransport(
        HTTPTransportConfig(server.base_url, max_response_bytes=1024 * 1024)
    )
    return transport, SyncOpenAICompatibleAdapter(transport, _config(**config_kwargs))


def _run_async(value):
    return asyncio.run(value)


def test_config_is_declarative_validated_and_secret_safe() -> None:
    secret = "sk-test-secret-canary-value"
    config = _config(
        api_key=secret,
        auth_header="x-api-key",
        auth_scheme="",
        extra_headers={"x-client": "llmswap"},
        parameter_aliases={"max_output_tokens": "max_completion_tokens"},
        unsupported_fields=frozenset({"top_p"}),
        extra_request_fields={"safe_prompt": True},
    )

    assert config.headers()["x-api-key"] == secret
    assert secret not in repr(config)
    assert config.parameter_aliases["max_output_tokens"] == "max_completion_tokens"
    with pytest.raises(ValueError, match="credentials"):
        _config(extra_request_fields={"api_key": secret})
    with pytest.raises(ValueError, match="not allowed"):
        _config(extra_headers={"Host": "attacker.example"})
    with pytest.raises(ValueError, match="authentication"):
        _config(extra_headers={"x-api-key": secret})
    for credential_header in (
        "api-subscription-key",
        "Ocp-Apim-Subscription-Key",
    ):
        with pytest.raises(ValueError, match="authentication"):
            _config(extra_headers={credential_header: secret})
    with pytest.raises(ValueError, match="credentials"):
        _config(extra_headers={"x-client": secret})
    with pytest.raises(ValueError, match="credentials"):
        _config(response_extra_fields=("access-token",))
    with pytest.raises(ValueError, match="traversal"):
        _config(chat_path="/v1/../private")
    for forbidden_auth_header in (
        "Host",
        "Content-Length",
        "Proxy-Authorization",
        "Accept",
    ):
        with pytest.raises(ValueError, match="not allowed"):
            _config(auth_header=forbidden_auth_header, api_key=secret)
    with pytest.raises(ValueError, match="unique"):
        _config(parameter_aliases={"temperature": "top_p"})
    with pytest.raises(ValueError, match="aliased"):
        _config(
            parameter_aliases={"max_output_tokens": "wire_limit"},
            extra_request_fields={"wire_limit": 10},
        )


def test_exact_multiturn_multipart_tools_schema_and_provider_options_request() -> None:
    tool_call = ToolCall("call_weather", "get_weather", '{"city":"Zürich"}')
    request = NormalizedRequest(
        model_id="opaque:model/id",
        messages=(
            NormalizedMessage.text(MessageRole.SYSTEM, "Be precise."),
            NormalizedMessage(
                role=MessageRole.USER,
                content=(
                    ContentPart.from_text("What is shown?"),
                    ContentPart(
                        kind=ContentKind.IMAGE_URL,
                        url="https://images.example/test.png",
                    ),
                ),
            ),
            NormalizedMessage(role=MessageRole.ASSISTANT, tool_calls=(tool_call,)),
            NormalizedMessage.text(
                MessageRole.TOOL,
                '{"temperature":12}',
                tool_call_id="call_weather",
            ),
        ),
        max_output_tokens=321,
        temperature=0.2,
        top_p=0.9,
        stop=("END",),
        tools=(
            ToolDefinition(
                name="get_weather",
                description="Get weather",
                input_schema={
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            ),
        ),
        response_format=ResponseFormat(
            name="answer",
            schema={"type": "object", "properties": {"answer": {"type": "string"}}},
        ),
        provider_options={"openai_compatible": {"reasoning_effort": "low"}},
    )
    secret = "conformance-api-key"
    with OpenAIConformanceServer(default_scenario="usage_present") as server:
        transport, adapter = _sync(
            server,
            api_key=secret,
            extra_headers={"x-client": "llmswap"},
            parameter_aliases={"max_output_tokens": "max_completion_tokens"},
            extra_request_fields={"safe_prompt": True},
        )
        try:
            response = adapter.generate(request)
        finally:
            transport.close()

    recorded = server.last_request
    assert recorded is not None
    assert recorded.method == "POST"
    assert recorded.path == "/v1/chat/completions"
    assert recorded.header("authorization") == f"Bearer {secret}"
    assert recorded.header("x-client") == "llmswap"
    assert recorded.header("accept-encoding") == "identity"
    assert recorded.header("content-type") == "application/json"
    body = recorded.json()
    assert body["model"] == "opaque:model/id"
    assert body["max_completion_tokens"] == 321
    assert "max_tokens" not in body
    assert body["safe_prompt"] is True
    assert body["reasoning_effort"] == "low"
    assert body["messages"][1]["content"][1] == {
        "type": "image_url",
        "image_url": {"url": "https://images.example/test.png"},
    }
    assert body["messages"][2]["tool_calls"][0]["function"] == {
        "name": "get_weather",
        "arguments": '{"city":"Zürich"}',
    }
    assert body["messages"][3]["tool_call_id"] == "call_weather"
    assert body["tools"][0]["function"]["parameters"]["required"] == ["city"]
    assert body["response_format"]["json_schema"]["strict"] is True
    assert (
        recorded.body
        == json.dumps(
            body, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    )
    assert response.finish_reason is FinishReason.STOP
    assert response.usage is not None and response.usage.cached_input_tokens == 3


def test_adapter_construction_never_triggers_model_discovery() -> None:
    with OpenAIConformanceServer() as server:
        transport, adapter = _sync(server)
        try:
            assert server.requests == ()
            assert adapter.list_models() == (
                "conformance/chat-model",
                "opaque:model/id",
            )
        finally:
            transport.close()
    assert [request.path for request in server.requests] == ["/v1/models"]

    config = _config(models_path=None)
    transport = SyncHTTPTransport(
        HTTPTransportConfig("http://127.0.0.1:9", resolve_host=False),
        transport=httpx.MockTransport(lambda request: httpx.Response(500)),
    )
    with pytest.raises(AdapterError) as caught:
        SyncOpenAICompatibleAdapter(transport, config).list_models()
    transport.close()
    assert caught.value.error.category is ErrorCategory.INVALID_REQUEST


def test_model_discovery_http_status_is_normalized_before_body_parsing() -> None:
    transport = SyncHTTPTransport(
        HTTPTransportConfig("https://api.example", resolve_host=False),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                401, content=b"<html>not authenticated</html>"
            )
        ),
    )
    try:
        with pytest.raises(AdapterError) as caught:
            SyncOpenAICompatibleAdapter(transport, _config()).list_models()
    finally:
        transport.close()
    assert caught.value.error.category is ErrorCategory.AUTHENTICATION
    assert "<html>" not in str(caught.value)


@pytest.mark.parametrize(
    ("scenario", "count"),
    [("tools_one", 1), ("tools_multiple", 2), ("tools_parallel", 2)],
)
def test_complete_tool_calls_and_opaque_arguments(scenario: str, count: int) -> None:
    with OpenAIConformanceServer(default_scenario=scenario) as server:
        transport, adapter = _sync(server)
        try:
            response = adapter.generate(_request())
        finally:
            transport.close()
    assert response.finish_reason is FinishReason.TOOL_CALLS
    assert len(response.message.tool_calls) == count
    assert response.message.tool_calls[0].arguments_json == '{"city":"Zürich"}'

    wire = {
        "id": "chatcmpl-invalid-args",
        "model": "opaque:model/id",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "tool", "arguments": "{invalid"},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }
    mock = httpx.MockTransport(lambda request: httpx.Response(200, json=wire))
    transport = SyncHTTPTransport(
        HTTPTransportConfig("https://api.example", resolve_host=False),
        transport=mock,
    )
    result = SyncOpenAICompatibleAdapter(transport, _config()).generate(_request())
    transport.close()
    assert result.message.tool_calls[0].arguments_json == "{invalid"


def test_declarative_response_extra_fields_are_safely_namespaced() -> None:
    wire = {
        "id": "chatcmpl-extra",
        "model": "model",
        "choices": [
            {
                "message": {"role": "assistant", "content": "answer"},
                "finish_reason": "stop",
            }
        ],
        "citations": ["https://example.test/source"],
        "search_results": [{"title": "Source", "url": "https://example.test"}],
        "ignored": "not retained",
    }
    transport = SyncHTTPTransport(
        HTTPTransportConfig("https://api.example", resolve_host=False),
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=wire)),
    )
    try:
        result = SyncOpenAICompatibleAdapter(
            transport,
            _config(response_extra_fields=("citations", "search_results")),
        ).generate(_request())
    finally:
        transport.close()
    fields = result.provider_fields["openai_compatible"]
    assert fields["citations"] == ("https://example.test/source",)
    assert fields["search_results"][0]["title"] == "Source"
    assert "ignored" not in fields


def test_structured_output_refusal_partial_usage_and_schema_error() -> None:
    with OpenAIConformanceServer(default_scenario="structured_response") as server:
        transport, adapter = _sync(server)
        try:
            assert json.loads(adapter.generate(_request()).message.content[0].text) == {
                "answer": "yes",
                "score": 1,
            }
            server.set_scenario("structured_refusal")
            refusal = adapter.generate(_request())
            assert refusal.message.content[0].text == ""
            assert refusal.provider_fields["openai_compatible"]["refusal"].startswith(
                "I cannot"
            )
            server.set_scenario("usage_partial")
            usage = adapter.generate(_request()).usage
            assert usage is not None
            assert usage.input_tokens is None
            assert usage.output_tokens is None
            assert usage.total_tokens == 18
            server.set_scenario("schema_rejection")
            with pytest.raises(AdapterError) as caught:
                adapter.generate(_request())
        finally:
            transport.close()
    assert caught.value.error.category is ErrorCategory.INVALID_REQUEST
    assert caught.value.error.provider_code == "invalid_json_schema"
    assert caught.value.error.request_id == "req-conformance-schema"


@pytest.mark.parametrize(
    ("scenario", "category", "retryable"),
    [
        ("status_400", ErrorCategory.INVALID_REQUEST, False),
        ("status_401", ErrorCategory.AUTHENTICATION, False),
        ("status_403", ErrorCategory.PERMISSION, False),
        ("status_404", ErrorCategory.MODEL_NOT_FOUND, False),
        ("status_408", ErrorCategory.TIMEOUT, True),
        ("status_409", ErrorCategory.CONFLICT, True),
        ("status_422", ErrorCategory.INVALID_REQUEST, False),
        ("status_429", ErrorCategory.RATE_LIMIT, True),
        ("status_500", ErrorCategory.UNAVAILABLE, True),
        ("status_503", ErrorCategory.UNAVAILABLE, True),
    ],
)
def test_safe_status_error_matrix(
    scenario: str, category: ErrorCategory, retryable: bool
) -> None:
    with OpenAIConformanceServer(default_scenario=scenario) as server:
        transport, adapter = _sync(server)
        try:
            with pytest.raises(AdapterError) as caught:
                adapter.generate(_request())
        finally:
            transport.close()
    error = caught.value.error
    assert error.category is category
    assert error.retryable is retryable
    assert error.request_id is not None
    if scenario == "status_429":
        assert error.retry_after_seconds == 2


@pytest.mark.parametrize("scenario", ["invalid_json", "empty", "oversized"])
def test_malformed_error_bodies_are_normalized_without_raw_content(
    scenario: str,
) -> None:
    with OpenAIConformanceServer(default_scenario=scenario) as server:
        transport, adapter = _sync(server)
        try:
            with pytest.raises(AdapterError) as caught:
                adapter.generate(_request())
        finally:
            transport.close()
    assert caught.value.error.category is ErrorCategory.INVALID_RESPONSE
    assert "<!doctype" not in str(caught.value)


def test_html_gateway_error_preserves_status_category_without_body_leak() -> None:
    with OpenAIConformanceServer(default_scenario="html_error") as server:
        transport, adapter = _sync(server)
        try:
            with pytest.raises(AdapterError) as caught:
                adapter.generate(_request())
        finally:
            transport.close()
    assert caught.value.error.category is ErrorCategory.UNAVAILABLE
    assert caught.value.error.status_code == 502
    assert "<!doctype" not in str(caught.value)


@pytest.mark.parametrize(
    "mutation",
    [
        {"id": "x" * 513},
        {
            "choices": [
                {"message": {"role": "assistant", "content": "ok"}, "finish_reason": []}
            ]
        },
        {
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 10,
                "total_tokens": 1,
            }
        },
    ],
)
def test_out_of_contract_success_values_are_always_normalized(mutation) -> None:
    wire = {
        "id": "chatcmpl-valid",
        "model": "model",
        "choices": [
            {
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
    }
    wire.update(mutation)
    transport = SyncHTTPTransport(
        HTTPTransportConfig("https://api.example", resolve_host=False),
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=wire)),
    )
    try:
        with pytest.raises(AdapterError) as caught:
            SyncOpenAICompatibleAdapter(transport, _config()).generate(_request())
    finally:
        transport.close()
    assert caught.value.error.category is ErrorCategory.INVALID_RESPONSE


def test_secret_canary_never_appears_in_error_or_serialized_details() -> None:
    canary = "sk-conformance-secret-canary-value"
    with OpenAIConformanceServer(default_scenario="secret_canary_error") as server:
        transport, adapter = _sync(server, api_key=canary)
        try:
            with pytest.raises(AdapterError) as caught:
                adapter.generate(_request())
        finally:
            transport.close()
    serialized = json.dumps(caught.value.error.to_dict())
    assert canary not in serialized
    assert "server-only-secret-canary" not in serialized
    assert caught.value.__cause__ is None

    mock = httpx.MockTransport(
        lambda request: httpx.Response(
            429,
            headers={"x-request-id": canary},
            json={"error": {"code": canary, "message": canary}},
        )
    )
    transport = SyncHTTPTransport(
        HTTPTransportConfig("https://api.example", resolve_host=False),
        transport=mock,
    )
    with pytest.raises(AdapterError) as header_error:
        SyncOpenAICompatibleAdapter(transport, _config(api_key=canary)).generate(
            _request()
        )
    transport.close()
    assert canary not in json.dumps(header_error.value.error.to_dict())


def test_sync_and_async_generate_and_model_discovery_have_exact_parity() -> None:
    async def async_side(server: OpenAIConformanceServer):
        async with AsyncHTTPTransport(
            HTTPTransportConfig(server.base_url)
        ) as transport:
            adapter = AsyncOpenAICompatibleAdapter(transport, _config())
            return await adapter.generate(_request()), await adapter.list_models()

    with OpenAIConformanceServer(default_scenario="usage_present") as server:
        sync_transport, sync_adapter = _sync(server)
        try:
            sync_result = sync_adapter.generate(_request())
            sync_models = sync_adapter.list_models()
        finally:
            sync_transport.close()
        async_result, async_models = _run_async(async_side(server))

    assert sync_result.to_dict() == async_result.to_dict()
    assert sync_models == async_models


def test_stream_text_usage_tools_malformed_and_early_close() -> None:
    with OpenAIConformanceServer(default_scenario="stream_usage_trailer") as server:
        transport, adapter = _sync(server)
        try:
            events = list(adapter.stream(_request(stream=True)))
            assert [event.event_type for event in events] == [
                StreamEventType.START,
                StreamEventType.CONTENT_DELTA,
                StreamEventType.CONTENT_DELTA,
                StreamEventType.USAGE,
                StreamEventType.COMPLETE,
            ]
            assert "".join(event.content_delta for event in events) == "hello world"
            assert events[-1].finish_reason is FinishReason.STOP
            server.set_scenario("stream_tools_parallel")
            tool_events = list(adapter.stream(_request(stream=True)))
            assert [
                event.tool_call_delta.index
                for event in tool_events
                if event.tool_call_delta is not None
            ] == [0, 1, 0, 1]
            server.set_scenario("stream_malformed")
            malformed = list(adapter.stream(_request(stream=True)))
            assert any(event.event_type is StreamEventType.ERROR for event in malformed)
            server.set_scenario("stream_early_close")
            early = list(adapter.stream(_request(stream=True)))
            assert early[-1].event_type is StreamEventType.ERROR
            server.set_scenario("stream_oversized_line")
            limited_transport = SyncHTTPTransport(
                HTTPTransportConfig(
                    server.base_url,
                    max_response_bytes=1024 * 1024,
                    max_sse_line_bytes=64 * 1024,
                )
            )
            limited_adapter = SyncOpenAICompatibleAdapter(limited_transport, _config())
            try:
                with pytest.raises(AdapterError) as oversized:
                    list(limited_adapter.stream(_request(stream=True)))
            finally:
                limited_transport.close()
            assert oversized.value.error.category is ErrorCategory.INVALID_RESPONSE
            server.set_scenario("status_429")
            with pytest.raises(AdapterError) as rate_limit:
                list(adapter.stream(_request(stream=True)))
            assert rate_limit.value.error.category is ErrorCategory.RATE_LIMIT
            assert rate_limit.value.error.retry_after_seconds == 2
        finally:
            transport.close()


def test_sync_async_stream_event_parity() -> None:
    async def async_events(server: OpenAIConformanceServer) -> list[dict[str, object]]:
        async with AsyncHTTPTransport(
            HTTPTransportConfig(server.base_url)
        ) as transport:
            adapter = AsyncOpenAICompatibleAdapter(transport, _config())
            return [
                event.to_dict() async for event in adapter.stream(_request(stream=True))
            ]

    with OpenAIConformanceServer(default_scenario="stream_tools_parallel") as server:
        transport, adapter = _sync(server)
        try:
            sync_events = [
                event.to_dict() for event in adapter.stream(_request(stream=True))
            ]
        finally:
            transport.close()
        async_result = _run_async(async_events(server))
    assert sync_events == async_result


def test_stream_error_is_terminal_and_never_followed_by_success_payload() -> None:
    payload = json.dumps(
        {
            "id": "stream-id",
            "model": "model",
            "choices": [
                "invalid-choice",
                {"delta": {"content": "must-not-appear"}, "finish_reason": "stop"},
            ],
        },
        separators=(",", ":"),
    )
    wire = f"data: {payload}\n\ndata: [DONE]\n\n".encode()
    transport = SyncHTTPTransport(
        HTTPTransportConfig("https://api.example", resolve_host=False),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=wire,
            )
        ),
    )
    try:
        events = list(
            SyncOpenAICompatibleAdapter(transport, _config()).stream(
                _request(stream=True)
            )
        )
    finally:
        transport.close()
    assert [event.event_type for event in events] == [
        StreamEventType.START,
        StreamEventType.ERROR,
    ]


@pytest.mark.parametrize(
    "failure",
    [
        {"error": {"message": "private detail"}},
        {"error": {"code": 500, "message": "private detail"}, "choices": None},
        {"choices": [{"delta": {}, "finish_reason": "error"}]},
        {
            "error": {"code": 429, "message": "private detail"},
            "choices": [{"delta": {"content": ""}, "finish_reason": "error"}],
        },
    ],
)
def test_provider_error_terminates_both_streams_after_partial_output(failure) -> None:
    frames = [
        {"choices": [{"delta": {"content": "partial"}}]},
        failure,
        {"choices": [{"delta": {"content": "unexpected"}, "finish_reason": "stop"}]},
    ]
    body = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(body + "data: [DONE]\n\n").encode(),
        )

    config = HTTPTransportConfig("https://api.example", resolve_host=False)
    with SyncHTTPTransport(config, transport=httpx.MockTransport(respond)) as transport:
        adapter = SyncOpenAICompatibleAdapter(transport, _config())
        events = list(adapter.stream(_request(stream=True)))

    async def collect():
        async with AsyncHTTPTransport(
            config, transport=httpx.MockTransport(respond)
        ) as transport:
            adapter = AsyncOpenAICompatibleAdapter(transport, _config())
            return [event async for event in adapter.stream(_request(stream=True))]

    assert events == _run_async(collect())
    assert [event.event_type for event in events] == [
        StreamEventType.START,
        StreamEventType.CONTENT_DELTA,
        StreamEventType.ERROR,
    ]
    assert events[1].content_delta == "partial"
    assert events[-1].error.category is ErrorCategory.PROVIDER
    assert "private detail" not in str(events[-1].to_dict())


def test_unsupported_and_core_provider_overrides_fail_before_network() -> None:
    request = NormalizedRequest(
        model_id="model",
        messages=(NormalizedMessage.text(MessageRole.USER, "hi"),),
        top_p=0.5,
    )
    transport = SyncHTTPTransport(
        HTTPTransportConfig("https://api.example", resolve_host=False),
        transport=httpx.MockTransport(
            lambda wire_request: pytest.fail("network must not be called")
        ),
    )
    adapter = SyncOpenAICompatibleAdapter(
        transport, _config(unsupported_fields=frozenset({"top_p"}))
    )
    with pytest.raises(AdapterError) as caught:
        adapter.generate(request)
    assert caught.value.error.category is ErrorCategory.INVALID_REQUEST
    transport.close()

    aliased_request = NormalizedRequest(
        model_id="model",
        messages=(NormalizedMessage.text(MessageRole.USER, "hi"),),
        max_output_tokens=10,
        provider_options={"openai_compatible": {"wire_limit": 20}},
    )
    transport = SyncHTTPTransport(
        HTTPTransportConfig("https://api.example", resolve_host=False),
        transport=httpx.MockTransport(
            lambda wire_request: pytest.fail("network must not be called")
        ),
    )
    adapter = SyncOpenAICompatibleAdapter(
        transport,
        _config(parameter_aliases={"max_output_tokens": "wire_limit"}),
    )
    with pytest.raises(AdapterError) as alias_override:
        adapter.generate(aliased_request)
    transport.close()
    assert alias_override.value.error.category is ErrorCategory.INVALID_REQUEST


def test_redirect_security_failure_keeps_network_policy_category() -> None:
    transport = SyncHTTPTransport(
        HTTPTransportConfig("https://api.example", resolve_host=False),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                307, headers={"location": "https://attacker.example/private"}
            )
        ),
    )
    try:
        with pytest.raises(AdapterError) as caught:
            SyncOpenAICompatibleAdapter(transport, _config()).generate(_request())
    finally:
        transport.close()
    assert caught.value.error.category is ErrorCategory.INVALID_REQUEST


def test_async_cancellation_propagates_instead_of_becoming_provider_error() -> None:
    class CancelledTransport:
        async def request(self, method, path, *, headers=None, json=None):
            raise asyncio.CancelledError()

    async def scenario() -> None:
        adapter = AsyncOpenAICompatibleAdapter(CancelledTransport(), _config())
        with pytest.raises(asyncio.CancelledError):
            await adapter.generate(_request())

    _run_async(scenario())


def test_real_delayed_sse_read_can_be_cancelled_and_closes_quickly() -> None:
    async def scenario(server: OpenAIConformanceServer) -> None:
        transport = AsyncHTTPTransport(
            HTTPTransportConfig(
                server.base_url,
                timeout_seconds=2,
                connect_timeout_seconds=1,
            )
        )
        adapter = AsyncOpenAICompatibleAdapter(transport, _config())
        received_first_delta = asyncio.Event()

        async def consume() -> None:
            async for event in adapter.stream(_request(stream=True)):
                if event.event_type is StreamEventType.CONTENT_DELTA:
                    received_first_delta.set()

        task = asyncio.create_task(consume())
        await asyncio.wait_for(received_first_delta.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=0.2)
        await transport.close()

    with OpenAIConformanceServer(
        default_scenario="stream_delay", delay_seconds=0.5
    ) as server:
        _run_async(scenario(server))


def test_delayed_sse_read_timeout_is_normalized_and_closes() -> None:
    with OpenAIConformanceServer(
        default_scenario="stream_delay", delay_seconds=0.2
    ) as server:
        transport = SyncHTTPTransport(
            HTTPTransportConfig(
                server.base_url,
                timeout_seconds=0.03,
                connect_timeout_seconds=0.02,
            )
        )
        adapter = SyncOpenAICompatibleAdapter(transport, _config())
        try:
            with pytest.raises(AdapterError) as caught:
                list(adapter.stream(_request(stream=True)))
        finally:
            transport.close()
    assert caught.value.error.category is ErrorCategory.TIMEOUT
    assert caught.value.error.retryable is True
