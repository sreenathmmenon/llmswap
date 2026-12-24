"""Portable structured output contract tests."""

import math
from unittest.mock import Mock

import pytest

from llmswap.exceptions import StructuredOutputError
from llmswap.response import LLMResponse
from llmswap.structured import extract_json, query_structured, validate_json

SCHEMA = {
    "type": "object",
    "required": ["priority", "actions"],
    "additionalProperties": False,
    "properties": {
        "priority": {"type": "string", "enum": ["low", "high"]},
        "actions": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "string"},
        },
    },
}


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def query(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return LLMResponse(content=self.responses.pop(0), provider="fake", model="fake")


def test_extract_json_accepts_one_fenced_document():
    assert extract_json('```json\n{"ok": true}\n```') == {"ok": True}


def test_extract_json_rejects_trailing_commentary():
    with pytest.raises(StructuredOutputError, match="extra text"):
        extract_json('{"ok": true}\nThis is why.')


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_extract_json_rejects_non_standard_nonfinite_numbers(constant):
    with pytest.raises(StructuredOutputError, match="finite JSON|not valid JSON"):
        extract_json(f'{{"score": {constant}}}')


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_validator_rejects_nonfinite_numbers(value):
    assert validate_json(value, {"type": "number"}) == ["$: expected a finite number"]


def test_validator_reports_paths_and_additional_properties():
    errors = validate_json(
        {"priority": "urgent", "actions": [], "secret": True}, SCHEMA
    )

    assert any(err.startswith("$.priority:") for err in errors)
    assert any(err.startswith("$.actions:") for err in errors)
    assert any("secret" in err for err in errors)


def test_validator_uses_json_number_and_boolean_semantics():
    assert validate_json(True, {"enum": [1]}) != []
    assert validate_json(1, {"enum": [True]}) != []
    assert validate_json(1.0, {"type": "integer"}) == []
    assert validate_json(1.5, {"type": "integer"}) != []
    assert validate_json(True, {"type": "integer"}) != []


def test_query_structured_repairs_once_and_returns_validated_data():
    client = FakeClient(
        ['{"priority":"urgent","actions":[]}', '{"priority":"high","actions":["call"]}']
    )

    result = query_structured(client, "Triage this ticket", SCHEMA, max_retries=1)

    assert result.data["priority"] == "high"
    assert result.attempts == 2
    assert "previous response failed validation" in client.prompts[1]


def test_query_structured_has_a_hard_retry_bound():
    client = FakeClient(["not json", "still not json"])

    with pytest.raises(StructuredOutputError, match="after 2 attempt"):
        query_structured(client, "Task", SCHEMA, max_retries=1)
    assert len(client.prompts) == 2


@pytest.mark.parametrize(
    "schema",
    [
        {"$ref": "https://evil.example/schema.json"},
        {"type": "string", "x-unknown-keyword": True},
    ],
)
def test_structured_output_rejects_unimplemented_schema_contracts(schema):
    client = FakeClient(['"unused"'])

    with pytest.raises(ValueError):
        query_structured(client, "Task", schema)

    assert client.prompts == []


def test_structured_output_supports_draft_2020_12_and_pydantic_models():
    from pydantic import BaseModel, Field

    class Ticket(BaseModel):
        priority: str = Field(pattern="^(low|high)$")
        score: int = Field(ge=1, le=10)
        note: str | None = None

    client = FakeClient(['{"priority":"high","score":8,"note":null}'])
    result = query_structured(client, "Triage", output_type=Ticket)
    assert isinstance(result.data, Ticket)
    assert result.data.priority == "high"
    assert result.data.score == 8
    assert result.data.note is None


def test_structured_output_rejects_cyclic_and_oversized_schemas_before_query():
    client = FakeClient(['"unused"'])
    cyclic = {"type": "object", "properties": {}}
    cyclic["properties"]["self"] = cyclic

    with pytest.raises(ValueError, match="acyclic"):
        query_structured(client, "Task", cyclic)
    with pytest.raises(ValueError, match="1 MiB"):
        query_structured(
            client,
            "Task",
            {"type": "string", "description": "x" * (1024 * 1024)},
        )

    assert client.prompts == []


def test_runtime_rejects_invalid_retry_count_before_creating_provider():
    from llmswap.runtime import LLMSwap

    factory = Mock()
    runtime = LLMSwap(available_providers=["openai"], client_factory=factory)

    with pytest.raises(ValueError, match="between 0 and 3"):
        runtime.run("Return JSON", schema={"type": "object"}, max_schema_retries=4)

    factory.assert_not_called()
