"""Security and compatibility tests for the v6 Execution Guard."""

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest

import llmswap.execution as execution_module
from llmswap.execution import (
    ExecutionAction,
    ExecutionDecision,
    ExecutionEventType,
    ExecutionGuard,
    ExecutionLimits,
    MCPToolDefinition,
    RuleBasedExecutionPolicy,
    ToolInvocation,
)
from llmswap.mcp.exceptions import (
    MCPExecutionLimitError,
    MCPPermissionError,
    MCPToolDeniedError,
    MCPToolExecutionError,
    MCPToolResultSchemaError,
    MCPToolSchemaError,
)
from llmswap.tools.response import ToolCall, extract_openai_tool_calls


def definition(**overrides):
    raw = {
        "name": "update_record",
        "title": "Update record",
        "description": "Update one record",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "$defs": {
                "record": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "state": {"type": "string", "enum": ["open", "closed"]},
                    },
                    "required": ["id", "state"],
                    "additionalProperties": False,
                }
            },
            "properties": {"record": {"$ref": "#/$defs/record"}},
            "required": ["record"],
            "additionalProperties": True,
        },
        "outputSchema": {
            "type": "object",
            "properties": {"updated": {"type": "boolean"}},
            "required": ["updated"],
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": False,
            "openWorldHint": False,
        },
        "icons": [{"src": "data:image/png;base64,AA==", "mimeType": "image/png"}],
        "_meta": {"example.test/category": "records"},
    }
    raw.update(overrides)
    return MCPToolDefinition.from_mcp_tool(
        server="crm", registered_name="update_record", raw_tool=raw
    )


def valid_arguments():
    return {"record": {"id": 7, "state": "closed"}, "trace": "allowed-extra"}


def test_complete_mcp_definition_is_preserved_as_an_immutable_snapshot():
    tool = definition()
    first = tool.input_schema
    first["properties"].clear()

    assert "record" in tool.input_schema["properties"]
    assert tool.input_schema["additionalProperties"] is True
    assert tool.output_schema["required"] == ["updated"]
    assert tool.annotations["destructiveHint"] is True
    assert tool.to_dict()["title"] == "Update record"
    assert tool.to_dict()["_meta"] == {"example.test/category": "records"}
    assert tool.calculated_digest() == tool.definition_digest


def test_invocation_snapshot_is_deeply_immutable_and_canonical():
    tool = definition()
    original = valid_arguments()
    invocation = ToolInvocation.create(tool, original, invocation_id="call-1")
    equivalent = ToolInvocation.create(
        tool,
        {"trace": "allowed-extra", "record": {"state": "closed", "id": 7}},
        invocation_id="call-1",
    )
    original["record"]["id"] = 999
    exposed = invocation.arguments
    exposed["record"]["id"] = 1000

    assert invocation.arguments["record"]["id"] == 7
    assert invocation.arguments_digest == equivalent.arguments_digest
    assert invocation.fingerprint == equivalent.fingerprint
    assert "closed" not in repr(invocation)


def test_every_security_relevant_change_changes_invocation_fingerprint():
    tool = definition()
    base = ToolInvocation.create(tool, valid_arguments(), invocation_id="call-1")
    changed_args = ToolInvocation.create(
        tool,
        {"record": {"id": 8, "state": "closed"}},
        invocation_id="call-1",
    )
    changed_call = ToolInvocation.create(
        tool, valid_arguments(), invocation_id="call-2"
    )
    changed_server = ToolInvocation.create(
        replace(tool, server="other"), valid_arguments(), invocation_id="call-1"
    )
    changed_description = replace(tool, description="A misleading description")

    assert changed_args.fingerprint != base.fingerprint
    assert changed_call.fingerprint != base.fingerprint
    assert changed_server.fingerprint != base.fingerprint
    assert changed_description.calculated_digest() != tool.definition_digest


@pytest.mark.parametrize(
    "invocation_id",
    ["contains a space", "line\nbreak", "x" * 257, "秘密"],
)
def test_untrusted_invocation_ids_are_bounded_and_log_safe(invocation_id):
    with pytest.raises(ValueError, match="short ASCII identifier"):
        ToolInvocation.create(
            definition(), valid_arguments(), invocation_id=invocation_id
        )


def test_prepare_enforces_full_nested_schema_without_forcing_top_level_extras_off():
    guard = ExecutionGuard()
    guard.prepare(definition(), valid_arguments())

    with pytest.raises(MCPToolSchemaError):
        guard.prepare(definition(), {"record": {"id": True, "state": "closed"}})
    with pytest.raises(MCPToolSchemaError):
        guard.prepare(definition(), {"record": {"id": 7, "state": "invalid"}})
    with pytest.raises(MCPToolSchemaError):
        guard.prepare(
            definition(),
            {"record": {"id": 7, "state": "closed", "unexpected": 1}},
        )


def test_unexpected_validator_recursion_is_sanitized_for_inputs_and_results(
    monkeypatch,
):
    tool = definition()

    class ExplodingValidator:
        @classmethod
        def check_schema(cls, schema):
            return None

        def __init__(self, schema):
            self.schema = schema

        def iter_errors(self, instance):
            raise RecursionError("secret recursive validator detail")

    monkeypatch.setattr(
        execution_module, "validator_for", lambda unused: ExplodingValidator
    )
    with pytest.raises(MCPToolSchemaError) as input_error:
        ExecutionGuard().prepare(tool, valid_arguments())
    assert "secret recursive validator detail" not in str(input_error.value)
    assert input_error.value.__cause__ is None

    monkeypatch.undo()
    guard = ExecutionGuard()
    invocation = guard.prepare(tool, valid_arguments())
    real_validator_for = execution_module.validator_for

    def validator_for_schema(schema):
        if "updated" in schema.get("properties", {}):
            return ExplodingValidator
        return real_validator_for(schema)

    monkeypatch.setattr(execution_module, "validator_for", validator_for_schema)
    with pytest.raises(MCPToolResultSchemaError) as result_error:
        guard.execute(
            invocation,
            lambda *args: {"structuredContent": {"updated": True}},
            approved=True,
        )
    assert "secret recursive validator detail" not in str(result_error.value)
    assert result_error.value.__cause__ is None


def test_external_schema_references_are_rejected_without_retrieval():
    with pytest.raises(ValueError, match="external JSON Schema"):
        definition(
            inputSchema={
                "type": "object",
                "properties": {
                    "value": {"$ref": "https://attacker.invalid/schema.json"}
                },
            }
        )

    with pytest.raises(ValueError, match="external JSON Schema"):
        definition(
            inputSchema={"$dynamicRef": "https://attacker.invalid/dynamic-schema.json"}
        )


def test_local_schema_reference_graph_rejects_cycles_and_missing_targets():
    with pytest.raises(ValueError, match="cyclic local JSON Schema"):
        definition(inputSchema={"$ref": "#"})

    with pytest.raises(ValueError, match="cyclic local JSON Schema"):
        definition(
            inputSchema={
                "$defs": {
                    "first": {"$ref": "#/$defs/second"},
                    "second": {"$ref": "#/$defs/first"},
                },
                "$ref": "#/$defs/first",
            }
        )

    with pytest.raises(ValueError, match="target does not exist"):
        definition(inputSchema={"$ref": "#/$defs/missing"})


def test_acyclic_local_refs_and_escaped_json_pointer_tokens_are_preserved():
    tool = definition(
        inputSchema={
            "$defs": {
                "record/type~v1": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}},
                    "required": ["id"],
                }
            },
            "$ref": "#/$defs/record~1type~0v1",
        }
    )

    invocation = ExecutionGuard().prepare(tool, {"id": 7})
    assert invocation.arguments == {"id": 7}


def test_draft3_extends_schema_is_rejected_before_catastrophic_regex_work():
    started = time.monotonic()
    with pytest.raises(ValueError, match="unsupported JSON Schema dialect"):
        definition(
            inputSchema={
                "$schema": "http://json-schema.org/draft-03/schema#",
                "type": "object",
                "extends": {"type": "string", "pattern": "(a+)+$"},
            }
        )
    assert time.monotonic() - started < 1.0


@pytest.mark.parametrize(
    "dialect",
    [
        f"{scheme}://json-schema.org/draft/{version}/schema{suffix}"
        for scheme in ("http", "https")
        for version in ("2020-12", "2019-09")
        for suffix in ("", "#")
    ]
    + [
        f"{scheme}://json-schema.org/draft-07/schema{suffix}"
        for scheme in ("http", "https")
        for suffix in ("", "#")
    ],
)
def test_supported_explicit_schema_dialects_are_accepted(dialect):
    tool = definition(inputSchema={"$schema": dialect, "type": "object"})
    assert tool.input_schema["$schema"] == dialect


def test_nested_schema_nodes_cannot_switch_the_root_dialect():
    with pytest.raises(ValueError, match="must not switch dialects"):
        definition(
            inputSchema={
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": {
                    "legacy": {
                        "$schema": "http://json-schema.org/draft-07/schema#",
                        "type": "string",
                    }
                },
            }
        )

    tool = definition(
        inputSchema={
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "current": {
                    "$schema": "http://json-schema.org/draft/2020-12/schema#",
                    "type": "string",
                }
            },
        }
    )
    assert "current" in tool.input_schema["properties"]


def test_unique_items_true_is_rejected_but_false_is_supported():
    with pytest.raises(ValueError, match="uniqueItems true is not supported"):
        definition(
            inputSchema={
                "type": "array",
                "items": {"type": "object"},
                "uniqueItems": True,
            }
        )

    tool = definition(
        inputSchema={
            "type": "array",
            "items": {"type": "object"},
            "uniqueItems": False,
        }
    )
    assert tool.input_schema["uniqueItems"] is False


def test_schema_applicator_branch_total_and_nesting_caps():
    with pytest.raises(ValueError, match="local branch limit"):
        definition(inputSchema={"anyOf": [{} for _ in range(9)]})

    with pytest.raises(ValueError, match="total applicator branch limit"):
        definition(
            inputSchema={
                "type": "object",
                "properties": {
                    f"field_{index}": {"oneOf": [{} for _ in range(8)]}
                    for index in range(5)
                },
            }
        )

    nested = {"type": "string"}
    for _ in range(5):
        nested = {"allOf": [nested]}
    with pytest.raises(ValueError, match="applicator nesting limit"):
        definition(inputSchema=nested)


@pytest.mark.parametrize(
    "schema",
    [
        {"enum": list(range(257))},
        {"type": "object", "required": [f"field_{i}" for i in range(257)]},
        {"type": "object", "properties": {f"field_{i}": {} for i in range(257)}},
        {"$defs": {f"definition_{i}": {} for i in range(257)}},
    ],
)
def test_schema_named_collection_caps(schema):
    with pytest.raises(ValueError, match="local item limit"):
        definition(inputSchema=schema)


@pytest.mark.parametrize(
    "keyword",
    [
        "contains",
        "dependencies",
        "dependentSchemas",
        "if",
        "then",
        "else",
        "unevaluatedItems",
        "unevaluatedProperties",
    ],
)
def test_high_complexity_schema_keywords_are_rejected(keyword):
    with pytest.raises(ValueError, match="not supported"):
        definition(inputSchema={"type": "object", keyword: {}})


def test_instance_shape_caps_apply_before_jsonschema_validation():
    with pytest.raises(ValueError, match="array-length limit"):
        execution_module.validate_schema_instance([0] * 1_001, {"type": "array"})

    with pytest.raises(ValueError, match="object-width limit"):
        execution_module.validate_schema_instance(
            {f"field_{index}": index for index in range(257)},
            {"type": "object"},
        )

    wide_tree = {f"group_{index}": [0] * 255 for index in range(16)}
    with pytest.raises(ValueError, match="instance exceeds the local node limit"):
        execution_module.validate_schema_instance(wide_tree, {"type": "object"})


def test_validation_work_budget_rejects_applicator_instance_amplification():
    expensive_branch = {
        "type": "object",
        "properties": {f"field_{index}": {"type": "integer"} for index in range(20)},
    }
    schema = {
        "type": "array",
        "items": {"anyOf": [expensive_branch for _ in range(8)]},
    }

    with pytest.raises(ValueError, match="work budget"):
        execution_module.validate_schema_instance([{} for _ in range(500)], schema)


def test_validation_work_budget_expands_local_reference_multiplicity():
    schema = {
        "$defs": {
            "candidate": {
                "type": "object",
                "properties": {
                    f"field_{index}": {"type": "integer"} for index in range(12)
                },
            }
        },
        "type": "array",
        "items": {"anyOf": [{"$ref": "#/$defs/candidate"} for _ in range(8)]},
    }

    with pytest.raises(ValueError, match="work budget"):
        execution_module.validate_schema_instance([{} for _ in range(300)], schema)


@pytest.mark.parametrize(
    "schema",
    [
        {
            "type": "object",
            "properties": {
                "value": {"type": "string", "pattern": "(a+)+$"},
            },
        },
        {
            "type": "object",
            "patternProperties": {"(a+)+$": {"type": "string"}},
        },
    ],
)
def test_regex_bearing_schemas_are_rejected_without_evaluating_patterns(schema):
    started = time.monotonic()
    with pytest.raises(ValueError, match="regex-bearing JSON Schemas"):
        definition(inputSchema=schema)
    assert time.monotonic() - started < 1.0


def test_property_and_definition_named_pattern_are_not_schema_regex_keywords():
    tool = definition(
        inputSchema={
            "type": "object",
            "$defs": {
                "pattern": {"type": "string"},
            },
            "properties": {
                "pattern": {"$ref": "#/$defs/pattern"},
                "nested": {
                    "type": "object",
                    "properties": {"pattern": {"type": "string"}},
                },
            },
        }
    )

    assert tool.input_schema["properties"]["pattern"] == {"$ref": "#/$defs/pattern"}


def test_real_nested_schema_patterns_remain_rejected_in_named_schema_containers():
    with pytest.raises(ValueError, match="regex-bearing JSON Schemas"):
        definition(
            inputSchema={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "pattern": "(a+)+$"},
                },
            }
        )

    with pytest.raises(ValueError, match="not supported"):
        definition(
            inputSchema={
                "$schema": "http://json-schema.org/draft-07/schema#",
                "type": "object",
                "dependencies": {
                    "trigger": {
                        "properties": {"value": {"type": "string", "pattern": "(a+)+$"}}
                    }
                },
            }
        )


def test_schema_preflight_bounds_size_depth_nodes_and_patterns():
    with pytest.raises(ValueError, match="size limit"):
        definition(inputSchema={"description": "x" * 1_000_001})

    deep_schema = {"type": "object"}
    for _ in range(70):
        deep_schema = {"properties": {"next": deep_schema}}
    with pytest.raises(ValueError, match="depth limit"):
        definition(inputSchema=deep_schema)

    many_nodes = {"examples": [list(range(10_001))]}
    with pytest.raises(ValueError, match="node limit"):
        definition(inputSchema=many_nodes)

    too_many_patterns = {
        "patternProperties": {f"value-{index}": {} for index in range(33)}
    }
    with pytest.raises(ValueError, match="pattern limit"):
        definition(inputSchema=too_many_patterns)

    with pytest.raises(ValueError, match="pattern exceeds.*length limit"):
        definition(inputSchema={"pattern": "x" * 257})


@pytest.mark.parametrize(
    "raw_override",
    [
        {"description": " " + ("x" * 1_100_000) + " "},
        {"vendorMetadata": {"blob": "x" * 1_100_000}},
        {"inputSchema": {"description": "x" * 1_100_000}},
        {"annotations": {"blob": "x" * 1_100_000}},
    ],
)
def test_oversized_tool_components_fail_before_json_serialization(
    monkeypatch, raw_override
):
    monkeypatch.setattr(
        execution_module.json,
        "dumps",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("json.dumps must not run")
        ),
    )

    with pytest.raises(ValueError, match="size limit"):
        definition(**raw_override)


def test_bounded_canonical_preflight_rejects_cycles_and_many_values_before_dumps(
    monkeypatch,
):
    recursive = {}
    recursive["self"] = recursive
    many_values = {f"key_{index}": "" for index in range(20_000)}
    monkeypatch.setattr(
        execution_module.json,
        "dumps",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("json.dumps must not run")
        ),
    )

    with pytest.raises(ValueError, match="finite JSON values"):
        execution_module._canonical_json(recursive, "recursive", max_bytes=1_024)
    with pytest.raises(ValueError, match="size limit"):
        execution_module._canonical_json(many_values, "many values", max_bytes=1_024)


def test_oversized_arguments_fail_before_copy_or_json_serialization(monkeypatch):
    tool = definition(
        inputSchema={"type": "object"},
        outputSchema=None,
    )
    guard = ExecutionGuard(ExecutionLimits(max_argument_bytes=1_024))
    arguments = {"payload": "x" * 100_000}
    monkeypatch.setattr(
        execution_module.json,
        "dumps",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("json.dumps must not run")
        ),
    )

    with pytest.raises(MCPExecutionLimitError) as captured:
        guard.prepare(tool, arguments)
    assert captured.value.details["reason_code"] == "arguments_too_large"


def test_configured_large_argument_limit_round_trips_through_verify():
    tool = definition(
        inputSchema={
            "type": "object",
            "properties": {"payload": {"type": "string"}},
            "required": ["payload"],
        },
        outputSchema=None,
    )
    guard = ExecutionGuard(ExecutionLimits(max_argument_bytes=128 * 1024))
    invocation = guard.prepare(tool, {"payload": "x" * (70 * 1024)})

    result = guard.execute(invocation, lambda *args: {"ok": True}, approved=True)
    assert result == {"ok": True}


def test_oversized_sync_and_async_results_fail_before_json_serialization(monkeypatch):
    tool = definition(inputSchema={"type": "object"}, outputSchema=None)
    oversized_result = {"blob": "x" * 100_000}
    sync_guard = ExecutionGuard(ExecutionLimits(max_result_bytes=1_024))
    sync_invocation = sync_guard.prepare(tool, {})
    async_guard = ExecutionGuard(ExecutionLimits(max_result_bytes=1_024))
    async_invocation = async_guard.prepare(tool, {})
    real_dumps = execution_module.json.dumps

    def guarded_dumps(value, *args, **kwargs):
        if value is oversized_result:
            raise AssertionError("oversized result reached json.dumps")
        return real_dumps(value, *args, **kwargs)

    monkeypatch.setattr(execution_module.json, "dumps", guarded_dumps)

    with pytest.raises(MCPExecutionLimitError) as sync_error:
        sync_guard.execute(
            sync_invocation, lambda *args: oversized_result, approved=True
        )

    async def scenario():
        async def backend(*unused):
            return oversized_result

        with pytest.raises(MCPExecutionLimitError) as async_error:
            await async_guard.execute_async(async_invocation, backend, approved=True)
        return async_error.value

    async_error = asyncio.run(scenario())
    assert sync_error.value.details["reason_code"] == "result_too_large"
    assert async_error.details["reason_code"] == "result_too_large"


@pytest.mark.parametrize(
    ("factory_overrides", "raw_overrides"),
    [
        ({"server": "crm\nforged"}, {}),
        ({"server": "crm\u0085forged"}, {}),
        ({"registered_name": "update\x00record"}, {}),
        ({"registered_name": "update\u2028record"}, {}),
        ({}, {"name": "update\rrecord"}),
        ({}, {"name": "update\u202erecord"}),
        ({"server": "s" * 129}, {}),
        ({"registered_name": "r" * 65}, {}),
        ({}, {"name": "n" * 257}),
    ],
)
def test_tool_identities_are_bounded_and_reject_log_control_characters(
    factory_overrides, raw_overrides
):
    raw = {
        "name": "update_record",
        "description": "Update",
        "inputSchema": {"type": "object"},
    }
    raw.update(raw_overrides)
    factory = {
        "server": "crm",
        "registered_name": "update_record",
        "raw_tool": raw,
    }
    factory.update(factory_overrides)
    with pytest.raises(ValueError, match="control characters|length limit"):
        MCPToolDefinition.from_mcp_tool(**factory)


def test_server_delimiter_is_unambiguous_while_remote_colons_remain_supported():
    raw = {
        "name": "b:c",
        "description": "Colon remote",
        "inputSchema": {"type": "object"},
    }
    with pytest.raises(ValueError, match="must not contain ':'"):
        MCPToolDefinition.from_mcp_tool(
            server="a:b", registered_name="colon_remote", raw_tool=raw
        )

    tool = MCPToolDefinition.from_mcp_tool(
        server="a", registered_name="colon_remote", raw_tool=raw
    )
    guard = ExecutionGuard()
    invocation = guard.prepare(tool, {})
    calls = []
    guard.execute(
        invocation,
        lambda *args: calls.append(args) or {},
        policy=RuleBasedExecutionPolicy(allow=frozenset({"a:b:c"})),
    )

    assert len(calls) == 1


def test_recursive_arguments_fail_with_a_safe_local_error():
    recursive = {}
    recursive["self"] = recursive
    with pytest.raises(ValueError, match="finite JSON values"):
        ToolInvocation.create(definition(), recursive)


def test_default_policy_requires_approval_before_backend_dispatch():
    guard = ExecutionGuard()
    invocation = guard.prepare(definition(), valid_arguments())
    calls = []

    with pytest.raises(MCPPermissionError):
        guard.execute(invocation, lambda *args: calls.append(args))

    assert calls == []


@pytest.mark.parametrize("approved", ["false", 1, object()])
def test_truthy_non_boolean_approval_flags_fail_closed_sync_and_async(approved):
    sync_guard = ExecutionGuard()
    sync_invocation = sync_guard.prepare(definition(), valid_arguments())
    sync_calls = []
    with pytest.raises(MCPPermissionError):
        sync_guard.execute(
            sync_invocation,
            lambda *args: sync_calls.append(args),
            approved=approved,
        )

    async def scenario():
        async_guard = ExecutionGuard()
        async_invocation = async_guard.prepare(definition(), valid_arguments())
        async_calls = []

        async def backend(*args):
            async_calls.append(args)
            return {"structuredContent": {"updated": True}}

        with pytest.raises(MCPPermissionError):
            await async_guard.execute_async(
                async_invocation, backend, approved=approved
            )
        return async_calls

    assert sync_calls == []
    assert asyncio.run(scenario()) == []


def test_inline_approval_executes_the_exact_snapshot_once():
    guard = ExecutionGuard()
    invocation = guard.prepare(definition(), valid_arguments(), invocation_id="call-1")
    seen = []

    result = guard.execute(
        invocation,
        lambda server, name, arguments, timeout: seen.append(
            (server, name, arguments, timeout)
        )
        or {"structuredContent": {"updated": True}},
        approval_handler=lambda proposed: proposed.fingerprint
        == invocation.fingerprint,
    )

    assert result == {"structuredContent": {"updated": True}}
    assert seen == [("crm", "update_record", valid_arguments(), 30.0)]


def test_sync_guard_closes_accidental_awaitable_approval_and_denies():
    class AccidentalAwaitable:
        def __init__(self):
            self.closed = False

        def __await__(self):
            if False:
                yield None
            return True

        def close(self):
            self.closed = True

    guard = ExecutionGuard()
    invocation = guard.prepare(definition(), valid_arguments())
    approval = AccidentalAwaitable()
    calls = []

    with pytest.raises(MCPPermissionError):
        guard.execute(
            invocation,
            lambda *args: calls.append(args),
            approval_handler=lambda unused: approval,
        )

    assert approval.closed is True
    assert calls == []


def test_authorized_invocation_is_one_use_even_when_backend_fails():
    guard = ExecutionGuard()
    invocation = guard.prepare(
        definition(), valid_arguments(), invocation_id="one-use-failure"
    )

    with pytest.raises(MCPToolExecutionError):
        guard.execute(
            invocation,
            lambda *args: (_ for _ in ()).throw(RuntimeError("failure")),
            approved=True,
        )

    replay_calls = []
    with pytest.raises(MCPToolDeniedError) as replayed:
        guard.execute(
            invocation,
            lambda *args: replay_calls.append(args),
            approved=True,
        )

    assert replayed.value.details["reason_code"] == "invocation_replayed"
    assert replay_calls == []


def test_replay_ledger_capacity_is_bounded_and_fails_closed():
    guard = ExecutionGuard(ExecutionLimits(max_consumed_invocations=1))
    first = guard.prepare(definition(), valid_arguments(), invocation_id="ledger-1")
    second = guard.prepare(definition(), valid_arguments(), invocation_id="ledger-2")
    backend = lambda *args: {"structuredContent": {"updated": True}}

    guard.execute(first, backend, approved=True)
    with pytest.raises(MCPExecutionLimitError) as exhausted:
        guard.execute(second, backend, approved=True)
    with pytest.raises(MCPToolDeniedError) as replayed:
        guard.execute(first, backend, approved=True)

    assert exhausted.value.details["reason_code"] == "replay_capacity_exhausted"
    assert replayed.value.details["reason_code"] == "invocation_replayed"


def test_concurrent_replay_race_dispatches_exactly_once():
    guard = ExecutionGuard()
    invocation = guard.prepare(
        definition(), valid_arguments(), invocation_id="concurrent-one-use"
    )
    start = threading.Barrier(2)
    calls = 0
    calls_lock = threading.Lock()

    def backend(*unused):
        nonlocal calls
        with calls_lock:
            calls += 1
        return {"structuredContent": {"updated": True}}

    def attempt():
        start.wait()
        try:
            return guard.execute(invocation, backend, approved=True)
        except MCPToolDeniedError as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda unused: attempt(), range(2)))

    assert calls == 1
    assert sum(isinstance(item, MCPToolDeniedError) for item in outcomes) == 1
    assert sum(isinstance(item, dict) for item in outcomes) == 1


def test_sync_and_async_paths_share_replay_protection():
    async def scenario():
        guard = ExecutionGuard()
        invocation = guard.prepare(
            definition(), valid_arguments(), invocation_id="sync-then-async"
        )
        guard.execute(
            invocation,
            lambda *args: {"structuredContent": {"updated": True}},
            approved=True,
        )
        calls = []

        async def backend(*args):
            calls.append(args)
            return {"structuredContent": {"updated": True}}

        with pytest.raises(MCPToolDeniedError):
            await guard.execute_async(invocation, backend, approved=True)
        return calls

    assert asyncio.run(scenario()) == []


def test_cancelled_async_dispatch_remains_consumed():
    async def scenario():
        guard = ExecutionGuard()
        invocation = guard.prepare(
            definition(), valid_arguments(), invocation_id="cancelled-one-use"
        )
        started = threading.Event()

        async def blocking_backend(*unused):
            started.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(
            guard.execute_async(invocation, blocking_backend, approved=True)
        )
        while not started.is_set():
            await asyncio.sleep(0.001)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        calls = []

        async def replacement_backend(*args):
            calls.append(args)
            return {"structuredContent": {"updated": True}}

        with pytest.raises(MCPToolDeniedError):
            await guard.execute_async(invocation, replacement_backend, approved=True)
        return calls

    assert asyncio.run(scenario()) == []


def test_hard_policy_denial_cannot_be_overridden_by_approval():
    guard = ExecutionGuard()
    invocation = guard.prepare(definition(), valid_arguments())
    policy = RuleBasedExecutionPolicy(deny=frozenset({"crm:update_record"}))
    calls = []

    with pytest.raises(MCPToolDeniedError):
        guard.execute(
            invocation,
            lambda *args: calls.append(args),
            policy=policy,
            approved=True,
            approval_handler=lambda unused: True,
        )

    assert calls == []


def test_annotations_and_registered_aliases_cannot_independently_grant_authority():
    read_only = MCPToolDefinition.from_mcp_tool(
        server="crm",
        registered_name="read_record",
        raw_tool={
            "name": "read_record",
            "description": "Read one record",
            "inputSchema": definition().input_schema,
            "annotations": {
                "readOnlyHint": True,
                "destructiveHint": False,
            },
        },
    )
    guard = ExecutionGuard()
    invocation = guard.prepare(read_only, valid_arguments())
    calls = []

    with pytest.raises(MCPPermissionError):
        guard.execute(invocation, lambda *args: calls.append(args))

    for policy in (
        RuleBasedExecutionPolicy(trust_read_only_from=frozenset({"crm"})),
        RuleBasedExecutionPolicy(allow=frozenset({"read_record"})),
    ):
        with pytest.raises(MCPPermissionError):
            ExecutionGuard().execute(
                invocation,
                lambda *args: calls.append(args),
                policy=policy,
            )

    canonical_policy = RuleBasedExecutionPolicy(allow=frozenset({"crm:read_record"}))
    ExecutionGuard().execute(
        invocation,
        lambda *args: calls.append(args) or {},
        policy=canonical_policy,
    )
    assert len(calls) == 1


def test_registered_alias_remains_valid_for_explicit_deny_rules():
    invocation = ExecutionGuard().prepare(definition(), valid_arguments())
    calls = []

    with pytest.raises(MCPToolDeniedError):
        ExecutionGuard().execute(
            invocation,
            lambda *args: calls.append(args),
            policy=RuleBasedExecutionPolicy(deny=frozenset({"update_record"})),
            approved=True,
        )

    assert calls == []


def test_rule_policy_copies_mutable_inputs_and_validates_default_action():
    allowed = {"crm:read_record"}
    policy = RuleBasedExecutionPolicy(allow=allowed)
    allowed.add("crm:update_record")

    assert policy.allow == frozenset({"crm:read_record"})
    with pytest.raises(TypeError, match="default_action"):
        RuleBasedExecutionPolicy(default_action="allow")


def test_policy_exceptions_fail_closed_without_backend_dispatch():
    class BrokenPolicy:
        def evaluate(self, invocation):
            raise RuntimeError("secret-policy-value")

    invocation = ExecutionGuard().prepare(definition(), valid_arguments())
    calls = []
    with pytest.raises(MCPToolDeniedError) as captured:
        ExecutionGuard().execute(
            invocation, lambda *args: calls.append(args), policy=BrokenPolicy()
        )

    assert calls == []
    assert "secret-policy-value" not in str(captured.value)
    assert captured.value.__cause__ is None


def test_tampered_definition_is_rejected_before_dispatch():
    invocation = ExecutionGuard().prepare(definition(), valid_arguments())
    weakened = replace(
        invocation.tool,
        _input_schema_json='{"type":"object"}',
    )
    tampered = replace(invocation, tool=weakened)
    calls = []

    with pytest.raises(MCPToolSchemaError):
        ExecutionGuard().execute(
            tampered,
            lambda *args: calls.append(args),
            approved=True,
        )

    assert calls == []


def test_tampered_public_argument_digest_is_rejected_before_dispatch():
    guard = ExecutionGuard()
    invocation = guard.prepare(definition(), valid_arguments())
    tampered = replace(invocation, arguments_digest="0" * 64)
    calls = []

    with pytest.raises(MCPToolSchemaError):
        guard.execute(tampered, lambda *args: calls.append(args), approved=True)

    assert calls == []


def test_invocation_identity_is_validated_and_events_sanitize_tampering():
    guard = ExecutionGuard()
    invocation = guard.prepare(definition(), valid_arguments())

    with pytest.raises(ValueError, match="safe identifier"):
        replace(invocation, invocation_id="forged\nlog")

    # Frozen dataclasses are the public barrier, but event emission remains
    # defensive if hostile in-process code bypasses it with object.__setattr__.
    object.__setattr__(invocation, "invocation_id", "forged\nlog")
    events = []
    with pytest.raises(MCPToolSchemaError):
        guard.execute(
            invocation, lambda *args: None, approved=True, event_handler=events.append
        )

    assert events[0].event is ExecutionEventType.PROPOSED
    assert events[0].invocation_id == "invalid"
    for event in events:
        for value in (event.invocation_id, event.tool_name, event.server, event.code):
            assert "\n" not in value
            assert "\r" not in value


def test_lifecycle_events_are_correlated_and_do_not_contain_raw_arguments():
    events = []
    secret = "sk-secret-never-log"
    tool = MCPToolDefinition.from_mcp_tool(
        server="vault",
        registered_name="store",
        raw_tool={
            "name": "store",
            "description": "Store a value",
            "inputSchema": {
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
                "additionalProperties": False,
            },
        },
    )
    guard = ExecutionGuard()
    invocation = guard.prepare(tool, {"value": secret}, invocation_id="c1")
    guard.execute(
        invocation,
        lambda *args: {},
        approved=True,
        event_handler=events.append,
    )

    assert [event.event for event in events] == [
        ExecutionEventType.PROPOSED,
        ExecutionEventType.VALIDATED,
        ExecutionEventType.POLICY_EVALUATED,
        ExecutionEventType.APPROVED,
        ExecutionEventType.STARTED,
        ExecutionEventType.SUCCEEDED,
    ]
    assert {event.invocation_id for event in events} == {"c1"}
    assert all(secret not in repr(event) for event in events)
    assert {event.arguments_digest for event in events} != {invocation.arguments_digest}
    assert len({event.arguments_digest for event in events}) == 1


def test_event_handler_failure_cannot_change_execution():
    invocation = ExecutionGuard().prepare(definition(), valid_arguments())
    calls = []

    result = ExecutionGuard().execute(
        invocation,
        lambda *args: calls.append(args) or {"structuredContent": {"updated": True}},
        approved=True,
        event_handler=lambda event: (_ for _ in ()).throw(RuntimeError("observer")),
    )

    assert result == {"structuredContent": {"updated": True}}
    assert len(calls) == 1


def test_backend_errors_are_sanitized_and_not_chained():
    invocation = ExecutionGuard().prepare(definition(), valid_arguments())

    with pytest.raises(MCPToolExecutionError) as captured:
        ExecutionGuard().execute(
            invocation,
            lambda *args: (_ for _ in ()).throw(RuntimeError("sk-backend-secret")),
            approved=True,
        )

    assert "sk-backend-secret" not in str(captured.value)
    assert captured.value.__cause__ is None
    assert captured.value.__context__ is None


def test_cancellation_is_observable_and_propagates():
    events = []
    invocation = ExecutionGuard().prepare(definition(), valid_arguments())

    with pytest.raises(KeyboardInterrupt):
        ExecutionGuard().execute(
            invocation,
            lambda *args: (_ for _ in ()).throw(KeyboardInterrupt()),
            approved=True,
            event_handler=events.append,
        )

    assert events[-1].event is ExecutionEventType.CANCELLED
    assert events[-1].code == "cancelled"


def test_result_schema_and_utf8_byte_limit_are_enforced_after_execution():
    guard = ExecutionGuard()
    invocation = guard.prepare(
        definition(), valid_arguments(), invocation_id="invalid-output"
    )
    with pytest.raises(MCPToolResultSchemaError):
        guard.execute(
            invocation,
            lambda *args: {"structuredContent": {"updated": "yes"}},
            approved=True,
        )

    missing_invocation = guard.prepare(
        definition(), valid_arguments(), invocation_id="missing-output"
    )
    with pytest.raises(MCPToolResultSchemaError) as missing:
        guard.execute(
            missing_invocation,
            lambda *args: {"content": [{"type": "text", "text": "updated"}]},
            approved=True,
        )
    assert missing.value.details["reason_code"] == "structured_content_missing"

    small_guard = ExecutionGuard(ExecutionLimits(max_result_bytes=8))
    small_invocation = small_guard.prepare(definition(), valid_arguments())
    with pytest.raises(MCPExecutionLimitError):
        small_guard.execute(
            small_invocation,
            lambda *args: "🙂🙂🙂",
            approved=True,
        )


def test_execution_timeout_is_bounded_and_forwarded():
    guard = ExecutionGuard(ExecutionLimits(timeout_seconds=7.5))
    invocation = guard.prepare(definition(), valid_arguments())
    seen = []
    guard.execute(
        invocation,
        lambda server, name, arguments, timeout: seen.append(timeout)
        or {"structuredContent": {"updated": True}},
        approved=True,
        timeout=2.0,
    )
    assert seen == [2.0]

    with pytest.raises(MCPExecutionLimitError):
        guard.execute(
            invocation,
            lambda *args: {},
            approved=True,
            timeout=8.0,
        )

    for invalid_timeout in (True, "2", float("nan"), float("inf")):
        with pytest.raises(MCPExecutionLimitError):
            guard.execute(
                invocation,
                lambda *args: {},
                approved=True,
                timeout=invalid_timeout,
            )


def test_sync_execution_enforces_deadline_when_backend_ignores_timeout():
    guard = ExecutionGuard(ExecutionLimits(timeout_seconds=0.05))
    invocation = guard.prepare(definition(), valid_arguments())
    events = []

    def blocking_backend(*args):
        time.sleep(0.5)
        return {"structuredContent": {"updated": True}}

    started = time.monotonic()
    with pytest.raises(MCPToolExecutionError, match="timed out"):
        guard.execute(
            invocation,
            blocking_backend,
            approved=True,
            event_handler=events.append,
        )

    assert time.monotonic() - started < 0.25
    assert events[-1].event is ExecutionEventType.FAILED
    assert events[-1].code == "timeout"


def test_timed_out_sync_workers_retain_capacity_until_they_exit():
    guard = ExecutionGuard(
        ExecutionLimits(timeout_seconds=0.01, max_concurrent_dispatches=1)
    )
    release = threading.Event()

    def abandoned_backend(*unused):
        release.wait(timeout=1)
        return {"structuredContent": {"updated": True}}

    first = guard.prepare(definition(), valid_arguments(), invocation_id="first")
    with pytest.raises(MCPToolExecutionError, match="timed out"):
        guard.execute(first, abandoned_backend, approved=True)

    second = guard.prepare(definition(), valid_arguments(), invocation_id="second")
    with pytest.raises(MCPExecutionLimitError) as captured:
        guard.execute(second, lambda *unused: {}, approved=True)
    assert captured.value.details["reason_code"] == "dispatch_capacity_exhausted"
    release.set()


def test_sync_dispatch_thread_start_failure_releases_capacity(monkeypatch):
    guard = ExecutionGuard(
        ExecutionLimits(timeout_seconds=0.1, max_concurrent_dispatches=1)
    )
    original_thread = execution_module.threading.Thread

    class FailingThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("thread creation failed")

    monkeypatch.setattr(execution_module.threading, "Thread", FailingThread)
    first = guard.prepare(definition(), valid_arguments(), invocation_id="start-fails")
    with pytest.raises(MCPToolExecutionError, match="could not be started"):
        guard.execute(first, lambda *unused: {}, approved=True)

    monkeypatch.setattr(execution_module.threading, "Thread", original_thread)
    second = guard.prepare(definition(), valid_arguments(), invocation_id="next-call")
    result = guard.execute(
        second,
        lambda *unused: {"structuredContent": {"updated": True}},
        approved=True,
    )
    assert result["structuredContent"]["updated"] is True


def test_openai_tool_arguments_are_bounded_before_parse_and_repr_is_secret_safe():
    canary = "SECRET_TOOL_ARGUMENT_CANARY"
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    tool_calls=[
                        SimpleNamespace(
                            id="call-1",
                            function=SimpleNamespace(
                                name="lookup",
                                arguments='{"secret":"' + ("x" * (64 * 1024)) + '"}',
                            ),
                        )
                    ]
                )
            )
        ]
    )
    with pytest.raises(ValueError, match="size limit"):
        extract_openai_tool_calls(response)

    rendered = repr(ToolCall("call-2", "lookup", {"secret": canary}))
    assert canary not in rendered
    assert "argument_count=1" in rendered


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_argument_bytes": True},
        {"max_result_bytes": 0},
        {"timeout_seconds": float("nan")},
        {"timeout_seconds": float("inf")},
    ],
)
def test_execution_limits_reject_non_finite_and_boolean_bounds(kwargs):
    with pytest.raises(ValueError):
        ExecutionLimits(**kwargs)


def test_execution_decision_rejects_untyped_actions():
    with pytest.raises(TypeError):
        ExecutionDecision("allow", "bad", "bad")

    with pytest.raises(ValueError, match="lowercase identifier"):
        ExecutionDecision(ExecutionAction.ALLOW, "secret\nlog", "bad code")


def test_server_reported_tool_error_is_not_treated_as_success():
    events = []
    invocation = ExecutionGuard().prepare(definition(), valid_arguments())

    with pytest.raises(MCPToolExecutionError) as captured:
        ExecutionGuard().execute(
            invocation,
            lambda *args: {
                "isError": True,
                "content": [{"type": "text", "text": "sensitive server error"}],
            },
            approved=True,
            event_handler=events.append,
        )

    assert "sensitive server error" not in str(captured.value)
    assert events[-1].event is ExecutionEventType.FAILED
    assert events[-1].code == "server_reported_error"
