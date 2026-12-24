from dataclasses import MISSING, FrozenInstanceError, fields

import pytest

from llmswap.provider_platform.contracts import (
    MAX_CONTENT_PART_CHARACTERS,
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
    ResponseFormat,
    StreamEventType,
    TokenUsage,
    ToolCall,
    ToolCallDelta,
    ToolDefinition,
)


def test_mapping_defaults_use_factories_and_construct_as_immutable_values():
    expected_factory_fields = {
        NormalizedMessage: {"provider_fields"},
        NormalizedRequest: {"provider_options", "metadata"},
        NormalizedError: {"details"},
        NormalizedResponse: {"metadata", "provider_fields"},
    }
    for contract, expected_names in expected_factory_fields.items():
        contract_fields = {item.name: item for item in fields(contract)}
        for name in expected_names:
            assert contract_fields[name].default is MISSING
            assert contract_fields[name].default_factory is not MISSING

    user = NormalizedMessage.text(MessageRole.USER, "hello")
    assistant = NormalizedMessage.text(MessageRole.ASSISTANT, "hello")
    request = NormalizedRequest(model_id="model", messages=(user,))
    error = NormalizedError(category=ErrorCategory.UNKNOWN, safe_message="unknown")
    response = NormalizedResponse(
        response_id="response",
        deployment_alias="deployment",
        model_id="model",
        message=assistant,
    )
    default_mappings = (
        user.provider_fields,
        request.provider_options,
        request.metadata,
        error.details,
        response.metadata,
        response.provider_fields,
    )
    assert all(value == {} for value in default_mappings)
    for value in default_mappings:
        with pytest.raises(TypeError):
            value["mutation"] = True


def test_normalized_request_is_typed_deeply_immutable_and_serializable():
    schema = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }
    tool = ToolDefinition(
        name="weather", description="Get weather", input_schema=schema
    )
    request = NormalizedRequest(
        model_id="org/model:version",
        messages=(NormalizedMessage.text(MessageRole.USER, "Weather in Kochi?"),),
        max_output_tokens=200,
        temperature=0.2,
        stop=("DONE",),
        tools=(tool,),
        response_format=ResponseFormat(name="weather_result", schema=schema),
        provider_options={"openai-compatible": {"seed": 7}},
        metadata={"trace": {"labels": ["demo"]}},
    )

    data = request.to_dict()
    assert data["model_id"] == "org/model:version"
    assert data["messages"][0]["content"][0]["text"] == "Weather in Kochi?"
    assert data["provider_options"] == {"openai-compatible": {"seed": 7}}
    assert data["tools"][0]["input_schema"] == schema
    with pytest.raises(TypeError):
        request.provider_options["other"] = {}
    with pytest.raises(TypeError):
        tool.input_schema["type"] = "array"
    with pytest.raises(FrozenInstanceError):
        request.stream = True


def test_request_rejects_untyped_collections_and_credentials_in_escape_hatch():
    message = NormalizedMessage.text(MessageRole.USER, "hello")
    with pytest.raises(TypeError, match="non-empty tuple"):
        NormalizedRequest(model_id="model", messages=[message])
    with pytest.raises(ValueError, match="must not contain credentials"):
        NormalizedRequest(
            model_id="model",
            messages=(message,),
            provider_options={"openai": {"api_key": "sk-secret-value"}},
        )
    with pytest.raises(ValueError, match="must not contain credentials"):
        NormalizedRequest(
            model_id="model",
            messages=(message,),
            provider_options={"openai": {"headers": {"X-ApiKey": "secret-value"}}},
        )
    with pytest.raises(ValueError, match="namespaces"):
        NormalizedRequest(
            model_id="model",
            messages=(message,),
            provider_options={"Not A Namespace": {}},
        )


def test_content_and_message_roles_are_strict():
    with pytest.raises(ValueError, match="requires text"):
        ContentPart(kind=ContentKind.TEXT, url="https://example.com/image.png")
    with pytest.raises(ValueError, match="require tool_call_id"):
        NormalizedMessage.text(MessageRole.TOOL, "result")
    with pytest.raises(ValueError, match="assistant messages"):
        NormalizedMessage(
            role=MessageRole.USER,
            content=(ContentPart.from_text("call it"),),
            tool_calls=(ToolCall("call-1", "weather", "{}"),),
        )


def test_long_model_content_is_supported_but_request_aggregate_is_bounded():
    long_text = "x" * 5000
    message = NormalizedMessage.text(MessageRole.USER, long_text)
    request = NormalizedRequest(model_id="model", messages=(message,))
    response = NormalizedResponse(
        response_id="response",
        deployment_alias="deployment",
        model_id="model",
        message=NormalizedMessage.text(MessageRole.ASSISTANT, long_text),
    )

    assert request.messages[0].content[0].text == long_text
    assert response.message.content[0].text == long_text

    maximum_part = "x" * MAX_CONTENT_PART_CHARACTERS
    oversized_messages = tuple(
        NormalizedMessage.text(MessageRole.USER, maximum_part) for _ in range(9)
    )
    with pytest.raises(ValueError, match="request content"):
        NormalizedRequest(model_id="model", messages=oversized_messages)


def test_assistant_tool_call_round_trip_preserves_raw_arguments():
    message = NormalizedMessage(
        role=MessageRole.ASSISTANT,
        tool_calls=(ToolCall("call-1", "weather", '{"city":"Kochi"}'),),
    )
    assert message.to_dict()["tool_calls"] == [
        {
            "id": "call-1",
            "name": "weather",
            "arguments_json": '{"city":"Kochi"}',
        }
    ]


def test_usage_retains_unknown_values_and_rejects_inconsistent_totals():
    assert TokenUsage(input_tokens=5).to_dict()["output_tokens"] is None
    with pytest.raises(ValueError, match="less than"):
        TokenUsage(input_tokens=5, output_tokens=4, total_tokens=8)


def test_normalized_error_redacts_secrets_before_storage_repr_and_serialization():
    error = NormalizedError(
        category=ErrorCategory.AUTHENTICATION,
        safe_message="Provider rejected Bearer abcdefghijklmnopqrstuvwxyz",
        status_code=401,
        details={
            "authorization": "Bearer abcdefghijklmnopqrstuvwxyz",
            "body": "api_key=abcdefghijklmnopqrstuvwxyz",
        },
    )

    assert "abcdefghijklmnopqrstuvwxyz" not in repr(error)
    assert error.to_dict()["message"] == "Provider rejected [REDACTED]"
    assert error.to_dict()["details"] == {
        "authorization": "[REDACTED]",
        "body": "[REDACTED]",
    }


def test_normalized_response_requires_an_assistant_message_and_sanitizes_diagnostics():
    assistant = NormalizedMessage.text(MessageRole.ASSISTANT, "Hello")
    response = NormalizedResponse(
        response_id="response-1",
        deployment_alias="openai-prod",
        model_id="gpt-x",
        message=assistant,
        finish_reason=FinishReason.STOP,
        usage=TokenUsage(input_tokens=2, output_tokens=1, total_tokens=3),
        provider_fields={"authorization": "Bearer abcdefghijklmnopqrstuvwxyz"},
    )
    assert response.to_dict()["provider_fields"]["authorization"] == "[REDACTED]"

    variant = NormalizedResponse(
        response_id="response-variant",
        deployment_alias="openai-prod",
        model_id="gpt-x",
        message=assistant,
        provider_fields={"headers": {"X-ApiKey": "secret-value"}},
    )
    assert variant.to_dict()["provider_fields"]["headers"]["X-ApiKey"] == ("[REDACTED]")

    with pytest.raises(ValueError, match="assistant role"):
        NormalizedResponse(
            response_id="response-2",
            deployment_alias="openai-prod",
            model_id="gpt-x",
            message=NormalizedMessage.text(MessageRole.USER, "Hello"),
        )


def test_stream_contract_supports_content_tools_usage_completion_and_errors():
    events = (
        NormalizedStreamEvent(event_type=StreamEventType.START, sequence=0),
        NormalizedStreamEvent(
            event_type=StreamEventType.CONTENT_DELTA,
            sequence=1,
            content_delta="Hi",
        ),
        NormalizedStreamEvent(
            event_type=StreamEventType.TOOL_CALL_DELTA,
            sequence=2,
            tool_call_delta=ToolCallDelta(
                index=0, call_id="call-1", name_delta="weather"
            ),
        ),
        NormalizedStreamEvent(
            event_type=StreamEventType.USAGE,
            sequence=3,
            usage=TokenUsage(total_tokens=4),
        ),
        NormalizedStreamEvent(
            event_type=StreamEventType.COMPLETE,
            sequence=4,
            finish_reason=FinishReason.STOP,
        ),
        NormalizedStreamEvent(
            event_type=StreamEventType.ERROR,
            sequence=5,
            error=NormalizedError(
                category=ErrorCategory.TIMEOUT,
                safe_message="Timed out",
                retryable=True,
            ),
        ),
    )

    assert [event.to_dict()["type"] for event in events] == [
        "start",
        "content_delta",
        "tool_call_delta",
        "usage",
        "complete",
        "error",
    ]


@pytest.mark.parametrize(
    "event",
    [
        NormalizedStreamEvent,
    ],
)
def test_stream_contract_requires_event_specific_payload(event):
    with pytest.raises(ValueError, match="requires its payload"):
        event(event_type=StreamEventType.CONTENT_DELTA, sequence=0)
    with pytest.raises(ValueError, match="requires finish_reason"):
        event(event_type=StreamEventType.COMPLETE, sequence=0)
