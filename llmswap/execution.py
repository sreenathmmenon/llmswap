"""Deterministic, provider-neutral governance for concrete tool invocations.

The model may propose a tool call, but only this local boundary may authorize
and dispatch it. Approval is requested inline against an immutable invocation
snapshot so there is no reusable approval token or plan state to replay.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import inspect
import json
import math
import re
import secrets
import threading
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    FrozenSet,
    Mapping,
    Optional,
    Protocol,
    Union,
)

from jsonschema import SchemaError  # type: ignore[import-untyped]
from jsonschema.validators import validator_for  # type: ignore[import-untyped]

from .mcp.exceptions import (
    MCPExecutionLimitError,
    MCPPermissionError,
    MCPToolDeniedError,
    MCPToolExecutionError,
    MCPToolResultSchemaError,
    MCPToolSchemaError,
)

MAX_TOOL_DEFINITION_BYTES = 1_000_000
DEFAULT_MAX_ARGUMENT_BYTES = 64 * 1024
MAX_SCHEMA_BYTES = 1_000_000
MAX_SCHEMA_DEPTH = 64
MAX_SCHEMA_NODES = 10_000
MAX_SCHEMA_PATTERN_COUNT = 32
MAX_SCHEMA_PATTERN_LENGTH = 256
MAX_SCHEMA_APPLICATOR_BRANCHES = 8
MAX_SCHEMA_TOTAL_APPLICATOR_BRANCHES = 32
MAX_SCHEMA_APPLICATOR_DEPTH = 4
MAX_SCHEMA_COLLECTION_ITEMS = 256
MAX_INSTANCE_NODES = 4_096
MAX_INSTANCE_ARRAY_ITEMS = 1_000
MAX_INSTANCE_OBJECT_PROPERTIES = 256
MAX_VALIDATION_WORK = 100_000
MAX_SERVER_NAME_LENGTH = 128
MAX_REGISTERED_TOOL_NAME_LENGTH = 64
MAX_REMOTE_TOOL_NAME_LENGTH = 256
MAX_INVOCATION_ID_LENGTH = 256
_SAFE_INVOCATION_ID = re.compile(r"^[A-Za-z0-9._:-]+$")
_SAFE_DECISION_CODE = re.compile(r"^[a-z0-9_.-]{1,64}$")
_SAFE_HEX_DIGEST = re.compile(r"^[a-f0-9]{64}$")
_SCHEMA_MAP_KEYWORDS = frozenset(
    {
        "$defs",
        "definitions",
        "dependencies",
        "dependentSchemas",
        "patternProperties",
        "properties",
    }
)
_SCHEMA_REGISTRY_KEYWORDS = frozenset({"$defs", "definitions"})
_SCHEMA_LIST_KEYWORDS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
_SCHEMA_VALUE_KEYWORDS = frozenset(
    {
        "additionalItems",
        "additionalProperties",
        "contains",
        "contentSchema",
        "else",
        "if",
        "items",
        "not",
        "propertyNames",
        "then",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)


def _consume_task_exception(task: "asyncio.Task[Any]") -> None:
    """Retrieve a detached task outcome so event loops do not log secrets."""

    try:
        task.exception()
    except (asyncio.CancelledError, Exception):
        pass


def _cancel_task_without_waiting(task: "asyncio.Task[Any]") -> None:
    """Cancel even a coroutine that catches ``CancelledError``.

    ``asyncio.wait_for`` waits for cancellation acknowledgement and therefore
    is not a hard deadline when third-party code suppresses cancellation. Give
    cooperative code one loop turn, then close the suspended coroutine. This is
    deliberately used only at LLMSwap's trust boundary after its deadline.
    """

    if task.done():
        _consume_task_exception(task)
        return
    task.add_done_callback(_consume_task_exception)
    task.cancel()
    loop = task.get_loop()

    def force_close() -> None:
        if task.done():
            return
        try:
            coroutine = task.get_coro()
            if coroutine is not None:
                coroutine.close()
        except (RuntimeError, Exception):
            pass

    loop.call_soon(force_close)


_ALLOWED_SCHEMA_DIALECTS = {
    f"{scheme}://json-schema.org/draft/2020-12/schema{suffix}": "2020-12"
    for scheme in ("http", "https")
    for suffix in ("", "#")
}
_ALLOWED_SCHEMA_DIALECTS.update(
    {
        f"{scheme}://json-schema.org/draft/2019-09/schema{suffix}": "2019-09"
        for scheme in ("http", "https")
        for suffix in ("", "#")
    }
)
_VALIDATOR_SELECTOR_URIS = {
    "2020-12": "https://json-schema.org/draft/2020-12/schema",
    "2019-09": "https://json-schema.org/draft/2019-09/schema",
    "draft-07": "http://json-schema.org/draft-07/schema#",
}
_UNSUPPORTED_COMPLEX_SCHEMA_KEYWORDS = frozenset(
    {
        "contains",
        "dependencies",
        "dependentSchemas",
        "else",
        "if",
        "then",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)
_ALLOWED_SCHEMA_DIALECTS.update(
    {
        f"{scheme}://json-schema.org/draft-07/schema{suffix}": "draft-07"
        for scheme in ("http", "https")
        for suffix in ("", "#")
    }
)


class _CanonicalJSONLimitError(ValueError):
    """The canonical JSON representation would exceed a local byte cap."""


def _bounded_json_size(value: Any, label: str, max_bytes: int) -> int:
    """Measure canonical JSON bytes incrementally without serializing first."""

    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise ValueError("max_bytes must be a positive integer")

    total = 0
    active_containers: set[int] = set()
    stack: list[tuple[Any, ...]] = [("value", value)]

    def add_size(amount: int) -> None:
        nonlocal total
        total += amount
        if total > max_bytes:
            raise _CanonicalJSONLimitError(f"{label} exceeds the local size limit")

    def add_string(text: str) -> None:
        add_size(2)  # surrounding quotes
        for character in text:
            codepoint = ord(character)
            if character in {'"', "\\", "\b", "\f", "\n", "\r", "\t"}:
                add_size(2)
            elif codepoint < 0x20:
                add_size(6)
            elif 0xD800 <= codepoint <= 0xDFFF:
                raise ValueError(f"{label} must contain only finite JSON values")
            elif codepoint <= 0x7F:
                add_size(1)
            elif codepoint <= 0x7FF:
                add_size(2)
            elif codepoint <= 0xFFFF:
                add_size(3)
            else:
                add_size(4)

    def add_number(number: Any) -> None:
        if isinstance(number, int):
            magnitude = abs(number)
            minimum_digits = max(
                1, int(max(0, magnitude.bit_length() - 1) * 0.30103) + 1
            )
            if number < 0:
                minimum_digits += 1
            if total + minimum_digits > max_bytes:
                raise _CanonicalJSONLimitError(f"{label} exceeds the local size limit")
            try:
                add_size(len(str(number)))
            except ValueError:
                raise ValueError(
                    f"{label} must contain only finite JSON values"
                ) from None
            return
        if not math.isfinite(number):
            raise ValueError(f"{label} must contain only finite JSON values")
        add_size(len(repr(number)))

    def add_key(key: Any) -> None:
        if isinstance(key, str):
            add_string(key)
        elif key is None:
            add_string("null")
        elif key is True:
            add_string("true")
        elif key is False:
            add_string("false")
        elif isinstance(key, int):
            add_size(2)
            add_number(key)
        elif isinstance(key, float):
            if not math.isfinite(key):
                raise ValueError(f"{label} must contain only finite JSON values")
            add_size(2)
            add_size(len(str(key)))
        else:
            raise ValueError(f"{label} must contain only finite JSON values")

    while stack:
        action, *payload = stack.pop()
        if action == "value":
            current = payload[0]
            if current is None:
                add_size(4)
            elif current is True:
                add_size(4)
            elif current is False:
                add_size(5)
            elif isinstance(current, str):
                add_string(current)
            elif isinstance(current, (int, float)):
                add_number(current)
            elif isinstance(current, Mapping):
                identity = id(current)
                if identity in active_containers:
                    raise ValueError(f"{label} must contain only finite JSON values")
                active_containers.add(identity)
                add_size(2)
                stack.append(("mapping", iter(current.items()), identity, True))
            elif isinstance(current, (list, tuple)):
                identity = id(current)
                if identity in active_containers:
                    raise ValueError(f"{label} must contain only finite JSON values")
                active_containers.add(identity)
                add_size(2)
                stack.append(("sequence", iter(current), identity, True))
            else:
                raise ValueError(f"{label} must contain only finite JSON values")
        elif action == "mapping":
            iterator, identity, first = payload
            try:
                key, nested = next(iterator)
            except StopIteration:
                active_containers.remove(identity)
                continue
            if not first:
                add_size(1)
            add_key(key)
            add_size(1)
            stack.append(("mapping", iterator, identity, False))
            stack.append(("value", nested))
        else:
            iterator, identity, first = payload
            try:
                nested = next(iterator)
            except StopIteration:
                active_containers.remove(identity)
                continue
            if not first:
                add_size(1)
            stack.append(("sequence", iterator, identity, False))
            stack.append(("value", nested))

    return total


def _bounded_utf8_size(text: Any, label: str, max_bytes: int) -> int:
    """Count UTF-8 bytes without allocating an encoded copy."""

    if not isinstance(text, str):
        raise ValueError(f"{label} must be a string")
    total = 0
    for character in text:
        codepoint = ord(character)
        if codepoint <= 0x7F:
            total += 1
        elif codepoint <= 0x7FF:
            total += 2
        elif 0xD800 <= codepoint <= 0xDFFF:
            raise ValueError(f"{label} must contain valid Unicode")
        elif codepoint <= 0xFFFF:
            total += 3
        else:
            total += 4
        if total > max_bytes:
            raise _CanonicalJSONLimitError(f"{label} exceeds the local size limit")
    return total


def _canonical_json(value: Any, label: str, *, max_bytes: Optional[int] = None) -> str:
    if max_bytes is not None:
        _bounded_json_size(value, label, max_bytes)
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (RecursionError, TypeError, ValueError) as error:
        raise ValueError(f"{label} must contain only finite JSON values") from error


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _validate_identity(value: Any, label: str, *, max_length: int) -> str:
    """Validate an identity before it can reach policy, errors, or events."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    if len(value) > max_length:
        raise ValueError(f"{label} exceeds the local length limit")
    if any(
        unicodedata.category(character) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
        for character in value
    ):
        raise ValueError(f"{label} must not contain unsafe control characters")
    return value


def _validate_server_name(value: Any) -> str:
    value = _validate_identity(
        value, "MCP server name", max_length=MAX_SERVER_NAME_LENGTH
    )
    if ":" in value:
        raise ValueError("MCP server name must not contain ':'")
    return value


def _resolve_local_json_pointer(
    root: Mapping[str, Any], reference: str
) -> tuple[tuple[Any, ...], Any]:
    """Resolve a conservative URI-fragment JSON Pointer without retrieval."""

    if reference == "#":
        return (), root
    if not reference.startswith("#/") or "%" in reference:
        raise ValueError("local JSON Schema reference has an unsupported fragment")

    current: Any = root
    path: tuple[Any, ...] = ()
    for encoded_token in reference[2:].split("/"):
        if re.search(r"~(?![01])", encoded_token):
            raise ValueError("local JSON Schema reference has an invalid JSON Pointer")
        token = encoded_token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, Mapping):
            if token not in current:
                raise ValueError("local JSON Schema reference target does not exist")
            current = current[token]
            path += (token,)
        elif isinstance(current, list):
            if not re.fullmatch(r"0|[1-9][0-9]*", token):
                raise ValueError(
                    "local JSON Schema reference has an invalid array index"
                )
            index = int(token)
            if index >= len(current):
                raise ValueError("local JSON Schema reference target does not exist")
            current = current[index]
            path += (index,)
        else:
            raise ValueError("local JSON Schema reference target does not exist")
    return path, current


def _preflight_schema(
    schema: Mapping[str, Any],
    *,
    label: str,
    reject_regex: bool = True,
) -> str:
    """Bound an untrusted schema before recursive work or validator creation.

    v6 deliberately rejects regex-bearing schemas. Python's regular-expression
    engine has no killable per-match deadline, so evaluating an MCP-provided
    ``pattern`` in the client process would make a remote schema a local ReDoS
    primitive.
    """

    if not isinstance(schema, Mapping):
        raise ValueError(f"{label} must be an object")

    # Measure first without materializing a serialization. This catches cycles,
    # invalid JSON values, and oversized content before json.dumps or validator
    # construction can amplify attacker-controlled memory.
    schema_json = _canonical_json(schema, label, max_bytes=MAX_SCHEMA_BYTES)

    root_dialect = "2020-12"
    if "$schema" in schema:
        declared_dialect = schema["$schema"]
        if not isinstance(declared_dialect, str):
            raise ValueError(f"{label} declares an unsupported JSON Schema dialect")
        root_dialect = _ALLOWED_SCHEMA_DIALECTS.get(declared_dialect, "")
        if not root_dialect:
            raise ValueError(f"{label} declares an unsupported JSON Schema dialect")

    node_count = 0
    pattern_count = 0
    total_applicator_branches = 0
    schema_paths: set[tuple[Any, ...]] = set()
    graph: Dict[tuple[Any, ...], set[tuple[Any, ...]]] = {}
    local_references: list[tuple[tuple[Any, ...], str]] = []
    # The context matters: ``properties`` and ``$defs`` are maps whose keys are
    # arbitrary user-defined names. A property literally named ``pattern`` is
    # not the JSON Schema ``pattern`` keyword; only each map value is a schema.
    stack: list[tuple[Any, int, str, tuple[Any, ...], int]] = [
        (schema, 0, "schema", (), 0)
    ]
    while stack:
        value, depth, context, path, applicator_depth = stack.pop()
        node_count += 1
        if node_count > MAX_SCHEMA_NODES:
            raise ValueError(f"{label} exceeds the local node limit")
        if depth > MAX_SCHEMA_DEPTH:
            raise ValueError(f"{label} exceeds the local depth limit")

        if isinstance(value, Mapping) and context == "schema":
            schema_paths.add(path)
            graph.setdefault(path, set())
            if "$schema" in value:
                declared_dialect = value["$schema"]
                dialect = (
                    _ALLOWED_SCHEMA_DIALECTS.get(declared_dialect)
                    if isinstance(declared_dialect, str)
                    else None
                )
                if dialect is None:
                    raise ValueError(
                        f"{label} declares an unsupported JSON Schema dialect"
                    )
                if dialect != root_dialect:
                    raise ValueError(
                        "nested JSON Schema nodes must not switch dialects"
                    )

            if value.get("uniqueItems") is True:
                raise ValueError(
                    "uniqueItems true is not supported for MCP tool schemas"
                )

            unsupported = _UNSUPPORTED_COMPLEX_SCHEMA_KEYWORDS.intersection(value)
            if unsupported:
                raise ValueError(
                    "conditional, dependent, contains, and unevaluated JSON Schema "
                    "keywords are not supported for MCP tools"
                )

            for key in ("enum", "required"):
                collection = value.get(key)
                if (
                    isinstance(collection, list)
                    and len(collection) > MAX_SCHEMA_COLLECTION_ITEMS
                ):
                    raise ValueError(f"{label} {key} exceeds the local item limit")

            for key in _SCHEMA_MAP_KEYWORDS:
                collection = value.get(key)
                if (
                    isinstance(collection, Mapping)
                    and len(collection) > MAX_SCHEMA_COLLECTION_ITEMS
                ):
                    raise ValueError(f"{label} {key} exceeds the local item limit")

            for key in ("$ref", "$dynamicRef", "$recursiveRef"):
                if key not in value:
                    continue
                reference = value[key]
                if not isinstance(reference, str):
                    raise ValueError("JSON Schema reference must be a string")
                if not reference.startswith("#"):
                    raise ValueError(
                        "external JSON Schema references are not supported"
                    )
                local_references.append((path, reference))

            if "pattern" in value:
                pattern = value["pattern"]
                pattern_count += 1
                if not isinstance(pattern, str):
                    raise ValueError(f"{label} pattern must be a string")
                if len(pattern) > MAX_SCHEMA_PATTERN_LENGTH:
                    raise ValueError(f"{label} pattern exceeds the local length limit")

            if "patternProperties" in value:
                patterns = value["patternProperties"]
                if not isinstance(patterns, Mapping):
                    raise ValueError(f"{label} patternProperties must be an object")
                pattern_count += len(patterns)
                if any(
                    not isinstance(pattern, str)
                    or len(pattern) > MAX_SCHEMA_PATTERN_LENGTH
                    for pattern in patterns
                ):
                    raise ValueError(
                        f"{label} patternProperties key exceeds the local length limit"
                    )

            if pattern_count > MAX_SCHEMA_PATTERN_COUNT:
                raise ValueError(f"{label} exceeds the local pattern limit")
            if reject_regex and ("pattern" in value or "patternProperties" in value):
                raise ValueError(
                    "regex-bearing JSON Schemas are not supported for MCP tools"
                )

            for key, child in value.items():
                child_path = path + (key,)
                child_applicator_depth = applicator_depth
                if key in _SCHEMA_MAP_KEYWORDS:
                    child_context = "schema_map"
                    if key not in _SCHEMA_REGISTRY_KEYWORDS and isinstance(
                        child, Mapping
                    ):
                        graph[path].update(
                            child_path + (name,)
                            for name, candidate in child.items()
                            if isinstance(candidate, Mapping)
                        )
                elif key in _SCHEMA_LIST_KEYWORDS:
                    child_context = "schema_list"
                    if isinstance(child, list):
                        branch_count = len(child)
                        if branch_count > MAX_SCHEMA_APPLICATOR_BRANCHES:
                            raise ValueError(
                                f"{label} {key} exceeds the local branch limit"
                            )
                        total_applicator_branches += branch_count
                        if (
                            total_applicator_branches
                            > MAX_SCHEMA_TOTAL_APPLICATOR_BRANCHES
                        ):
                            raise ValueError(
                                f"{label} exceeds the total applicator branch limit"
                            )
                        child_applicator_depth += 1
                        if child_applicator_depth > MAX_SCHEMA_APPLICATOR_DEPTH:
                            raise ValueError(
                                f"{label} exceeds the applicator nesting limit"
                            )
                        graph[path].update(
                            child_path + (index,)
                            for index, candidate in enumerate(child)
                            if isinstance(candidate, Mapping)
                        )
                elif key in _SCHEMA_VALUE_KEYWORDS:
                    child_context = (
                        "schema_list" if isinstance(child, list) else "schema"
                    )
                    if isinstance(child, Mapping):
                        graph[path].add(child_path)
                    elif isinstance(child, list):
                        graph[path].update(
                            child_path + (index,)
                            for index, candidate in enumerate(child)
                            if isinstance(candidate, Mapping)
                        )
                else:
                    child_context = "data"
                stack.append(
                    (
                        child,
                        depth + 1,
                        child_context,
                        child_path,
                        child_applicator_depth,
                    )
                )
        elif isinstance(value, Mapping) and context == "schema_map":
            stack.extend(
                (
                    child,
                    depth + 1,
                    "schema",
                    path + (key,),
                    applicator_depth,
                )
                for key, child in value.items()
            )
        elif isinstance(value, list) and context == "schema_list":
            stack.extend(
                (
                    child,
                    depth + 1,
                    "schema",
                    path + (index,),
                    applicator_depth,
                )
                for index, child in enumerate(value)
            )
        elif isinstance(value, Mapping):
            stack.extend(
                (
                    child,
                    depth + 1,
                    "data",
                    path + (key,),
                    applicator_depth,
                )
                for key, child in value.items()
            )
        elif isinstance(value, list):
            stack.extend(
                (
                    child,
                    depth + 1,
                    "data",
                    path + (index,),
                    applicator_depth,
                )
                for index, child in enumerate(value)
            )

    for source_path, reference in local_references:
        target_path, target = _resolve_local_json_pointer(schema, reference)
        if isinstance(target, bool):
            continue
        if not isinstance(target, Mapping) or target_path not in schema_paths:
            raise ValueError("local JSON Schema reference target is not a schema")
        graph[source_path].add(target_path)

    # Iterative tri-colour DFS keeps graph validation within the same bounded
    # node budget and detects both direct recursion and mutual-reference loops.
    state: Dict[tuple[Any, ...], int] = {}
    for start in graph:
        if state.get(start, 0) != 0:
            continue
        state[start] = 1
        pending = [(start, iter(graph.get(start, ())))]
        while pending:
            node, targets = pending[-1]
            try:
                target = next(targets)
            except StopIteration:
                state[node] = 2
                pending.pop()
                continue
            if state.get(target, 0) == 1:
                raise ValueError(
                    "cyclic local JSON Schema references are not supported"
                )
            if state.get(target, 0) == 0:
                state[target] = 1
                pending.append((target, iter(graph.get(target, ()))))

    return schema_json


def _preflight_instance(instance: Any) -> int:
    """Bound instance shape before jsonschema performs recursive evaluation."""

    node_count = 0
    stack = [instance]
    while stack:
        value = stack.pop()
        node_count += 1
        if node_count > MAX_INSTANCE_NODES:
            raise ValueError("tool instance exceeds the local node limit")
        if isinstance(value, Mapping):
            if len(value) > MAX_INSTANCE_OBJECT_PROPERTIES:
                raise ValueError("tool instance exceeds the local object-width limit")
            stack.extend(value.values())
        elif isinstance(value, list):
            if len(value) > MAX_INSTANCE_ARRAY_ITEMS:
                raise ValueError("tool instance exceeds the local array-length limit")
            stack.extend(value)
    return node_count


def _estimate_schema_work(schema: Mapping[str, Any]) -> int:
    """Conservatively expand schema, applicator, and local-ref multiplicity."""

    node_count = 0
    applicator_branches = 0
    local_references = 0
    stack = [schema]
    while stack:
        value = stack.pop()
        node_count += 1
        if isinstance(value, Mapping):
            local_references += sum(
                1 for key in ("$ref", "$dynamicRef", "$recursiveRef") if key in value
            )
            applicator_branches += sum(
                len(value[key])
                for key in _SCHEMA_LIST_KEYWORDS
                if isinstance(value.get(key), list)
            )
            stack.extend(value.values())
        elif isinstance(value, list):
            stack.extend(value)
    return (node_count + applicator_branches) * (local_references + 1)


def validate_schema_instance(instance: Any, schema: Mapping[str, Any]) -> None:
    """Validate one value without network retrieval or value-bearing errors."""
    _preflight_schema(schema, label="tool schema")
    instance_nodes = _preflight_instance(instance)
    if _estimate_schema_work(schema) * instance_nodes > MAX_VALIDATION_WORK:
        raise ValueError("tool schema validation exceeds the local work budget")
    try:
        validator_type = _validator_type_for_schema(schema)
        validator_type.check_schema(schema)
    except SchemaError as error:
        raise ValueError("tool schema is invalid") from error
    except Exception:
        raise ValueError("tool schema validation could not be initialized") from None

    try:
        validator = validator_type(schema)
        errors = sorted(
            validator.iter_errors(instance), key=lambda item: list(item.path)
        )
    except Exception:
        raise ValueError("tool schema validation failed") from None
    if errors:
        first = errors[0]
        location = "$"
        if first.path:
            location += "".join(
                f"[{part}]" if isinstance(part, int) else f".{part}"
                for part in first.path
            )
        raise ValueError(
            f"{location} failed the {first.validator or 'schema'} constraint"
        )


def _validator_type_for_schema(schema: Mapping[str, Any]):
    """Select the pinned validator even when an allowed URI alias is used."""

    declared = schema.get("$schema")
    dialect = (
        _ALLOWED_SCHEMA_DIALECTS.get(declared, "2020-12")
        if declared is not None
        else "2020-12"
    )
    selector_schema = dict(schema)
    selector_schema["$schema"] = _VALIDATOR_SELECTOR_URIS[dialect]
    return validator_for(selector_schema)


class ExecutionAction(str, Enum):
    """The only outcomes a deterministic execution policy may return."""

    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"


class ExecutionEventType(str, Enum):
    """Secret-safe lifecycle events emitted around a concrete invocation."""

    PROPOSED = "proposed"
    VALIDATED = "validated"
    VALIDATION_FAILED = "validation_failed"
    POLICY_EVALUATED = "policy_evaluated"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVED = "approved"
    DENIED = "denied"
    STARTED = "started"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    RESULT_REJECTED = "result_rejected"


@dataclass(frozen=True)
class MCPToolDefinition:
    """Immutable snapshot of a complete MCP tool definition."""

    server: str
    registered_name: str
    remote_name: str
    description: str
    definition_digest: str
    _input_schema_json: str = field(repr=False)
    _output_schema_json: Optional[str] = field(default=None, repr=False)
    _annotations_json: str = field(default="{}", repr=False)
    _metadata_json: str = field(default="{}", repr=False)

    def __post_init__(self) -> None:
        # The factory is the normal construction path, but validating here too
        # keeps direct construction and dataclasses.replace() from creating an
        # identity that can forge policy/error/event log lines.
        _validate_server_name(self.server)
        _validate_identity(
            self.registered_name,
            "registered tool name",
            max_length=MAX_REGISTERED_TOOL_NAME_LENGTH,
        )
        _validate_identity(
            self.remote_name, "MCP tool name", max_length=MAX_REMOTE_TOOL_NAME_LENGTH
        )

    @classmethod
    def from_mcp_tool(
        cls,
        *,
        server: str,
        registered_name: str,
        raw_tool: Mapping[str, Any],
    ) -> MCPToolDefinition:
        if not isinstance(raw_tool, Mapping):
            raise ValueError("MCP tool definition must be an object")
        _bounded_json_size(raw_tool, "MCP tool definition", MAX_TOOL_DEFINITION_BYTES)
        server = _validate_server_name(server)
        registered_name = _validate_identity(
            registered_name,
            "registered tool name",
            max_length=MAX_REGISTERED_TOOL_NAME_LENGTH,
        )
        remote_name = raw_tool.get("name")
        remote_name = _validate_identity(
            remote_name, "MCP tool name", max_length=MAX_REMOTE_TOOL_NAME_LENGTH
        )

        description = raw_tool.get("description")
        if isinstance(description, str):
            _bounded_utf8_size(
                description, "MCP tool description", MAX_TOOL_DEFINITION_BYTES
            )
        if not isinstance(description, str) or not description.strip():
            description = f"MCP tool {remote_name}"

        input_schema = raw_tool.get("inputSchema", {"type": "object"})
        if not isinstance(input_schema, Mapping):
            raise ValueError("MCP inputSchema must be an object")
        input_json = _preflight_schema(input_schema, label="MCP inputSchema")
        _validator_type_for_schema(input_schema).check_schema(input_schema)

        output_schema = raw_tool.get("outputSchema")
        if output_schema is not None:
            if not isinstance(output_schema, Mapping):
                raise ValueError("MCP outputSchema must be an object")
            output_json = _preflight_schema(output_schema, label="MCP outputSchema")
            _validator_type_for_schema(output_schema).check_schema(output_schema)
        else:
            output_json = None

        annotations = raw_tool.get("annotations", {})
        if annotations is None:
            annotations = {}
        if not isinstance(annotations, Mapping):
            raise ValueError("MCP annotations must be an object")

        metadata = {
            key: value
            for key, value in raw_tool.items()
            if key
            not in {"name", "description", "inputSchema", "outputSchema", "annotations"}
        }
        annotations_json = _canonical_json(
            annotations, "annotations", max_bytes=MAX_TOOL_DEFINITION_BYTES
        )
        metadata_json = _canonical_json(
            metadata, "tool metadata", max_bytes=MAX_TOOL_DEFINITION_BYTES
        )
        identity = _canonical_json(
            {
                "server": server,
                "registered_name": registered_name,
                "remote_name": remote_name,
                "description": description.strip(),
                "input_schema": json.loads(input_json),
                "output_schema": json.loads(output_json) if output_json else None,
                "annotations": json.loads(annotations_json),
                "metadata": json.loads(metadata_json),
            },
            "tool definition",
            max_bytes=MAX_TOOL_DEFINITION_BYTES,
        )

        return cls(
            server=server,
            registered_name=registered_name,
            remote_name=remote_name,
            description=description.strip(),
            definition_digest=_digest(identity),
            _input_schema_json=input_json,
            _output_schema_json=output_json,
            _annotations_json=annotations_json,
            _metadata_json=metadata_json,
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return json.loads(self._input_schema_json)

    @property
    def output_schema(self) -> Optional[Dict[str, Any]]:
        return (
            json.loads(self._output_schema_json) if self._output_schema_json else None
        )

    @property
    def annotations(self) -> Dict[str, Any]:
        return json.loads(self._annotations_json)

    @property
    def metadata(self) -> Dict[str, Any]:
        return json.loads(self._metadata_json)

    def calculated_digest(self) -> str:
        """Recalculate the security-relevant definition digest."""
        for label, value in (
            ("MCP inputSchema", self._input_schema_json),
            ("MCP outputSchema", self._output_schema_json),
            ("annotations", self._annotations_json),
            ("tool metadata", self._metadata_json),
        ):
            if value is not None:
                _bounded_utf8_size(value, label, MAX_TOOL_DEFINITION_BYTES)
        return _digest(
            _canonical_json(
                {
                    "server": self.server,
                    "registered_name": self.registered_name,
                    "remote_name": self.remote_name,
                    "description": self.description,
                    "input_schema": self.input_schema,
                    "output_schema": self.output_schema,
                    "annotations": self.annotations,
                    "metadata": self.metadata,
                },
                "tool definition",
                max_bytes=MAX_TOOL_DEFINITION_BYTES,
            )
        )

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "name": self.registered_name,
            "remoteName": self.remote_name,
            "server": self.server,
            "description": self.description,
            "inputSchema": self.input_schema,
            "annotations": self.annotations,
            "definitionDigest": self.definition_digest,
        }
        if self.output_schema is not None:
            result["outputSchema"] = self.output_schema
        for key, value in self.metadata.items():
            if key not in result:
                result[key] = value
        return result


@dataclass(frozen=True)
class ToolInvocation:
    """One concrete, immutable model-proposed tool invocation."""

    invocation_id: str
    tool: MCPToolDefinition
    arguments_digest: str
    fingerprint: str
    _arguments_json: str = field(repr=False)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.invocation_id, str)
            or not self.invocation_id
            or len(self.invocation_id) > MAX_INVOCATION_ID_LENGTH
            or _SAFE_INVOCATION_ID.fullmatch(self.invocation_id) is None
        ):
            raise ValueError("invocation_id is not a safe identifier")
        if not isinstance(self.tool, MCPToolDefinition):
            raise TypeError("tool must be an MCPToolDefinition")
        for label, digest in (
            ("arguments_digest", self.arguments_digest),
            ("fingerprint", self.fingerprint),
        ):
            if (
                not isinstance(digest, str)
                or _SAFE_HEX_DIGEST.fullmatch(digest) is None
            ):
                raise ValueError(f"{label} must be a SHA-256 digest")
        if not isinstance(self._arguments_json, str):
            raise TypeError("arguments snapshot must be JSON text")

    @classmethod
    def create(
        cls,
        tool: MCPToolDefinition,
        arguments: Mapping[str, Any],
        *,
        invocation_id: Optional[str] = None,
        max_argument_bytes: int = DEFAULT_MAX_ARGUMENT_BYTES,
    ) -> ToolInvocation:
        if not isinstance(arguments, Mapping):
            raise ValueError("tool arguments must be an object")
        _bounded_json_size(arguments, "tool arguments", max_argument_bytes)
        arguments_json = _canonical_json(
            dict(arguments), "tool arguments", max_bytes=max_argument_bytes
        )
        argument_digest = _digest(arguments_json)
        resolved_id = invocation_id or str(uuid.uuid4())
        if (
            not isinstance(resolved_id, str)
            or not resolved_id
            or len(resolved_id) > MAX_INVOCATION_ID_LENGTH
            or _SAFE_INVOCATION_ID.fullmatch(resolved_id) is None
        ):
            raise ValueError(
                "invocation_id must be a short ASCII identifier containing only "
                "letters, numbers, dots, underscores, colons, or hyphens"
            )
        fingerprint = _digest(
            _canonical_json(
                {
                    "version": 1,
                    "invocation_id": resolved_id,
                    "server": tool.server,
                    "registered_name": tool.registered_name,
                    "remote_name": tool.remote_name,
                    "definition_digest": tool.definition_digest,
                    "arguments_digest": argument_digest,
                },
                "tool invocation",
                max_bytes=MAX_TOOL_DEFINITION_BYTES,
            )
        )
        return cls(
            invocation_id=resolved_id,
            tool=tool,
            arguments_digest=argument_digest,
            fingerprint=fingerprint,
            _arguments_json=arguments_json,
        )

    @property
    def arguments(self) -> Dict[str, Any]:
        return json.loads(self._arguments_json)


@dataclass(frozen=True)
class ExecutionDecision:
    """A deterministic policy decision with a stable reason code."""

    action: ExecutionAction
    code: str
    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.action, ExecutionAction):
            raise TypeError("action must be an ExecutionAction")
        if (
            not isinstance(self.code, str)
            or _SAFE_DECISION_CODE.fullmatch(self.code) is None
        ):
            raise ValueError("decision code must be a short lowercase identifier")
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("decision reason must be non-empty")


@dataclass(frozen=True)
class ExecutionEvent:
    """A lifecycle event that intentionally excludes arguments and results."""

    event: ExecutionEventType
    invocation_id: str
    tool_name: str
    server: str
    definition_digest: str
    arguments_digest: str
    code: str
    timestamp: float
    action: Optional[ExecutionAction] = None


@dataclass(frozen=True)
class ExecutionLimits:
    """Hard local bounds applied to every high-level tool dispatch."""

    max_argument_bytes: int = DEFAULT_MAX_ARGUMENT_BYTES
    max_result_bytes: int = 1024 * 1024
    timeout_seconds: float = 30.0
    max_consumed_invocations: int = 10_000
    max_concurrent_dispatches: int = 64

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_argument_bytes, bool)
            or not isinstance(self.max_argument_bytes, int)
            or self.max_argument_bytes < 1
        ):
            raise ValueError("max_argument_bytes must be positive")
        if (
            isinstance(self.max_result_bytes, bool)
            or not isinstance(self.max_result_bytes, int)
            or self.max_result_bytes < 1
        ):
            raise ValueError("max_result_bytes must be positive")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be positive")
        if (
            isinstance(self.max_consumed_invocations, bool)
            or not isinstance(self.max_consumed_invocations, int)
            or self.max_consumed_invocations < 1
        ):
            raise ValueError("max_consumed_invocations must be positive")
        if (
            isinstance(self.max_concurrent_dispatches, bool)
            or not isinstance(self.max_concurrent_dispatches, int)
            or self.max_concurrent_dispatches < 1
        ):
            raise ValueError("max_concurrent_dispatches must be positive")


class ExecutionPolicy(Protocol):
    def evaluate(self, invocation: ToolInvocation) -> ExecutionDecision:
        """Return a deterministic decision without performing side effects."""


ApprovalHandler = Callable[[ToolInvocation], bool]
AsyncApprovalHandler = Callable[[ToolInvocation], Union[bool, Awaitable[bool]]]
ExecutionEventHandler = Callable[[ExecutionEvent], None]
ToolBackend = Callable[[str, str, Dict[str, Any], float], Any]
AsyncToolBackend = Callable[[str, str, Dict[str, Any], float], Awaitable[Any]]


class RequireApprovalPolicy:
    """Secure default: every valid call still needs explicit approval."""

    def evaluate(self, invocation: ToolInvocation) -> ExecutionDecision:
        return ExecutionDecision(
            ExecutionAction.REQUIRE_APPROVAL,
            "approval_required",
            "Every tool call requires explicit approval by default",
        )


@dataclass(frozen=True)
class RuleBasedExecutionPolicy:
    """Small exact-match policy with deny-first, canonical allow semantics.

    Registered aliases are display/provider compatibility names whose owner can
    depend on discovery order. They may therefore deny a call but can never
    authorize one. MCP annotations remain non-authoritative hints in v6.
    """

    allow: FrozenSet[str] = frozenset()
    deny: FrozenSet[str] = frozenset()
    trust_read_only_from: FrozenSet[str] = frozenset()
    default_action: ExecutionAction = ExecutionAction.REQUIRE_APPROVAL

    def __post_init__(self) -> None:
        for field_name in ("allow", "deny", "trust_read_only_from"):
            values = getattr(self, field_name)
            if not isinstance(values, (set, frozenset)) or not all(
                isinstance(value, str) and value for value in values
            ):
                raise TypeError(f"{field_name} must contain non-empty strings")
            object.__setattr__(self, field_name, frozenset(values))
        if not isinstance(self.default_action, ExecutionAction):
            raise TypeError("default_action must be an ExecutionAction")

    def evaluate(self, invocation: ToolInvocation) -> ExecutionDecision:
        tool = invocation.tool
        canonical_identity = f"{tool.server}:{tool.remote_name}"
        if canonical_identity in self.deny or tool.registered_name in self.deny:
            return ExecutionDecision(
                ExecutionAction.DENY,
                "tool_denied",
                "The tool is denied by an exact policy rule",
            )
        if canonical_identity in self.allow:
            return ExecutionDecision(
                ExecutionAction.ALLOW,
                "tool_allowed",
                "The tool is allowed by an exact policy rule",
            )

        return ExecutionDecision(
            self.default_action,
            "default_policy",
            "No exact execution-policy rule matched",
        )


class ExecutionGuard:
    """Validate, authorize, dispatch, and observe one immutable invocation."""

    def __init__(self, limits: Optional[ExecutionLimits] = None):
        self.limits = limits or ExecutionLimits()
        self._consumed_invocations: set[str] = set()
        self._consumed_lock = threading.Lock()
        self._event_digest_key = secrets.token_bytes(32)
        # A timed-out Python thread cannot be killed safely. Retain its slot
        # until it really exits so hostile or broken backends cannot create an
        # unbounded number of abandoned workers.
        self._dispatch_capacity = threading.BoundedSemaphore(
            self.limits.max_concurrent_dispatches
        )

    def prepare(
        self,
        tool: MCPToolDefinition,
        arguments: Mapping[str, Any],
        *,
        invocation_id: Optional[str] = None,
    ) -> ToolInvocation:
        try:
            invocation = ToolInvocation.create(
                tool,
                arguments,
                invocation_id=invocation_id,
                max_argument_bytes=self.limits.max_argument_bytes,
            )
        except _CanonicalJSONLimitError:
            raise MCPExecutionLimitError(tool.registered_name, "arguments_too_large")
        try:
            validate_schema_instance(invocation.arguments, tool.input_schema)
        except ValueError:
            raise MCPToolSchemaError(tool.registered_name) from None
        return invocation

    def execute(
        self,
        invocation: ToolInvocation,
        backend: ToolBackend,
        *,
        policy: Optional[ExecutionPolicy] = None,
        approval_handler: Optional[ApprovalHandler] = None,
        approved: bool = False,
        event_handler: Optional[ExecutionEventHandler] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        self._emit(event_handler, invocation, ExecutionEventType.PROPOSED, "proposed")
        try:
            self._verify(invocation)
        except (MCPToolSchemaError, MCPExecutionLimitError):
            self._emit(
                event_handler,
                invocation,
                ExecutionEventType.VALIDATION_FAILED,
                "validation_failed",
            )
            raise
        self._emit(event_handler, invocation, ExecutionEventType.VALIDATED, "validated")

        active_policy = policy or RequireApprovalPolicy()
        try:
            decision = active_policy.evaluate(invocation)
            if not isinstance(decision, ExecutionDecision):
                raise TypeError("policy returned an invalid decision")
        except Exception:
            decision = ExecutionDecision(
                ExecutionAction.DENY,
                "policy_error",
                "The execution policy could not make a valid decision",
            )

        self._emit(
            event_handler,
            invocation,
            ExecutionEventType.POLICY_EVALUATED,
            decision.code,
            decision.action,
        )
        if decision.action is ExecutionAction.DENY:
            self._emit(
                event_handler,
                invocation,
                ExecutionEventType.DENIED,
                decision.code,
                decision.action,
            )
            raise MCPToolDeniedError(invocation.tool.registered_name, decision.code)

        if decision.action is ExecutionAction.REQUIRE_APPROVAL:
            allowed = approved is True
            if not allowed and approval_handler is not None:
                self._emit(
                    event_handler,
                    invocation,
                    ExecutionEventType.APPROVAL_REQUESTED,
                    "approval_requested",
                    decision.action,
                )
                try:
                    approval = approval_handler(invocation)
                    if inspect.isawaitable(approval):
                        close = getattr(approval, "close", None)
                        if callable(close):
                            close()
                        allowed = False
                    else:
                        allowed = approval is True
                except Exception:
                    allowed = False
            if not allowed:
                self._emit(
                    event_handler,
                    invocation,
                    ExecutionEventType.DENIED,
                    "approval_missing_or_denied",
                    decision.action,
                )
                raise MCPPermissionError(invocation.tool.registered_name)
            self._emit(
                event_handler,
                invocation,
                ExecutionEventType.APPROVED,
                "approved",
                decision.action,
            )

        effective_timeout = (
            timeout if timeout is not None else self.limits.timeout_seconds
        )
        if (
            isinstance(effective_timeout, bool)
            or not isinstance(effective_timeout, (int, float))
            or not math.isfinite(effective_timeout)
            or effective_timeout <= 0
            or effective_timeout > self.limits.timeout_seconds
        ):
            raise MCPExecutionLimitError(
                invocation.tool.registered_name, "invalid_timeout"
            )

        if not self._dispatch_capacity.acquire(blocking=False):
            raise MCPExecutionLimitError(
                invocation.tool.registered_name, "dispatch_capacity_exhausted"
            )
        try:
            self._consume(invocation, event_handler)
        except BaseException:
            self._dispatch_capacity.release()
            raise
        self._emit(event_handler, invocation, ExecutionEventType.STARTED, "started")

        # Backends receive the timeout so cooperative transports can cancel the
        # underlying operation. Enforce the caller-visible deadline as well: a
        # custom backend must not be able to block this security boundary
        # indefinitely simply by ignoring that argument. Python cannot safely
        # terminate an arbitrary synchronous callable, so the worker is a daemon
        # and backends remain responsible for cancelling their own side effects.
        completed = threading.Event()
        outcome: list[tuple[bool, Any]] = []

        def dispatch() -> None:
            try:
                outcome.append(
                    (
                        True,
                        backend(
                            invocation.tool.server,
                            invocation.tool.remote_name,
                            invocation.arguments,
                            effective_timeout,
                        ),
                    )
                )
            except BaseException as error:
                outcome.append((False, error))
            finally:
                completed.set()
                self._dispatch_capacity.release()

        worker = threading.Thread(
            target=dispatch,
            daemon=True,
            name="llmswap-tool-dispatch",
        )
        try:
            worker.start()
        except Exception:
            self._dispatch_capacity.release()
            self._emit(
                event_handler,
                invocation,
                ExecutionEventType.FAILED,
                "dispatch_start_failed",
            )
            raise MCPToolExecutionError(
                invocation.tool.registered_name,
                "the backend could not be started",
            ) from None
        if not completed.wait(effective_timeout):
            self._emit(event_handler, invocation, ExecutionEventType.FAILED, "timeout")
            raise MCPToolExecutionError(
                invocation.tool.registered_name, "the backend timed out"
            ) from None

        succeeded, result_or_error = outcome[0]
        if not succeeded:
            error = result_or_error
            if isinstance(error, MCPToolDeniedError):
                self._emit(
                    event_handler,
                    invocation,
                    ExecutionEventType.DENIED,
                    "dispatch_denied",
                    ExecutionAction.DENY,
                )
                raise error
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                self._emit(
                    event_handler,
                    invocation,
                    ExecutionEventType.CANCELLED,
                    "cancelled",
                )
                raise error
            self._emit(
                event_handler, invocation, ExecutionEventType.FAILED, "backend_error"
            )
            raise MCPToolExecutionError(
                invocation.tool.registered_name, "the backend returned an error"
            ) from None

        result = result_or_error

        if isinstance(result, Mapping) and result.get("isError") is True:
            self._emit(
                event_handler,
                invocation,
                ExecutionEventType.FAILED,
                "server_reported_error",
            )
            raise MCPToolExecutionError(
                invocation.tool.registered_name, "the MCP server reported an error"
            ) from None

        try:
            _canonical_json(
                result,
                "tool result",
                max_bytes=self.limits.max_result_bytes,
            )
        except _CanonicalJSONLimitError:
            self._emit(
                event_handler,
                invocation,
                ExecutionEventType.RESULT_REJECTED,
                "result_too_large",
            )
            raise MCPExecutionLimitError(
                invocation.tool.registered_name, "result_too_large"
            ) from None
        except ValueError:
            self._emit(
                event_handler,
                invocation,
                ExecutionEventType.RESULT_REJECTED,
                "result_not_json",
            )
            raise MCPToolResultSchemaError(
                invocation.tool.registered_name, "result_not_json"
            ) from None
        output_schema = invocation.tool.output_schema
        if output_schema is not None:
            if not isinstance(result, Mapping) or "structuredContent" not in result:
                self._emit(
                    event_handler,
                    invocation,
                    ExecutionEventType.RESULT_REJECTED,
                    "structured_content_missing",
                )
                raise MCPToolResultSchemaError(
                    invocation.tool.registered_name, "structured_content_missing"
                ) from None
            try:
                validate_schema_instance(result["structuredContent"], output_schema)
            except ValueError:
                self._emit(
                    event_handler,
                    invocation,
                    ExecutionEventType.RESULT_REJECTED,
                    "output_schema_invalid",
                )
                raise MCPToolResultSchemaError(
                    invocation.tool.registered_name, "output_schema_invalid"
                ) from None

        self._emit(event_handler, invocation, ExecutionEventType.SUCCEEDED, "succeeded")
        return result

    async def execute_async(
        self,
        invocation: ToolInvocation,
        backend: AsyncToolBackend,
        *,
        policy: Optional[ExecutionPolicy] = None,
        approval_handler: Optional[AsyncApprovalHandler] = None,
        approved: bool = False,
        event_handler: Optional[ExecutionEventHandler] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        """Native async equivalent of :meth:`execute`.

        Policy evaluation remains synchronous and side-effect free. Approval may
        be synchronous or awaitable, while backend dispatch must be awaitable and
        is cancelled when the local timeout expires.
        """

        self._emit(event_handler, invocation, ExecutionEventType.PROPOSED, "proposed")
        try:
            self._verify(invocation)
        except (MCPToolSchemaError, MCPExecutionLimitError):
            self._emit(
                event_handler,
                invocation,
                ExecutionEventType.VALIDATION_FAILED,
                "validation_failed",
            )
            raise
        self._emit(event_handler, invocation, ExecutionEventType.VALIDATED, "validated")

        active_policy = policy or RequireApprovalPolicy()
        try:
            decision = active_policy.evaluate(invocation)
            if not isinstance(decision, ExecutionDecision):
                raise TypeError("policy returned an invalid decision")
        except Exception:
            decision = ExecutionDecision(
                ExecutionAction.DENY,
                "policy_error",
                "The execution policy could not make a valid decision",
            )

        self._emit(
            event_handler,
            invocation,
            ExecutionEventType.POLICY_EVALUATED,
            decision.code,
            decision.action,
        )
        if decision.action is ExecutionAction.DENY:
            self._emit(
                event_handler,
                invocation,
                ExecutionEventType.DENIED,
                decision.code,
                decision.action,
            )
            raise MCPToolDeniedError(invocation.tool.registered_name, decision.code)

        if decision.action is ExecutionAction.REQUIRE_APPROVAL:
            allowed = approved is True
            if not allowed and approval_handler is not None:
                self._emit(
                    event_handler,
                    invocation,
                    ExecutionEventType.APPROVAL_REQUESTED,
                    "approval_requested",
                    decision.action,
                )
                try:
                    approval = approval_handler(invocation)
                    if inspect.isawaitable(approval):
                        approval = await approval
                    allowed = approval is True
                except asyncio.CancelledError:
                    self._emit(
                        event_handler,
                        invocation,
                        ExecutionEventType.CANCELLED,
                        "cancelled",
                    )
                    raise
                except Exception:
                    allowed = False
            if not allowed:
                self._emit(
                    event_handler,
                    invocation,
                    ExecutionEventType.DENIED,
                    "approval_missing_or_denied",
                    decision.action,
                )
                raise MCPPermissionError(invocation.tool.registered_name)
            self._emit(
                event_handler,
                invocation,
                ExecutionEventType.APPROVED,
                "approved",
                decision.action,
            )

        effective_timeout = (
            timeout if timeout is not None else self.limits.timeout_seconds
        )
        if (
            isinstance(effective_timeout, bool)
            or not isinstance(effective_timeout, (int, float))
            or not math.isfinite(effective_timeout)
            or effective_timeout <= 0
            or effective_timeout > self.limits.timeout_seconds
        ):
            raise MCPExecutionLimitError(
                invocation.tool.registered_name, "invalid_timeout"
            )

        if not self._dispatch_capacity.acquire(blocking=False):
            raise MCPExecutionLimitError(
                invocation.tool.registered_name, "dispatch_capacity_exhausted"
            )
        try:
            self._consume(invocation, event_handler)
        except BaseException:
            self._dispatch_capacity.release()
            raise
        self._emit(event_handler, invocation, ExecutionEventType.STARTED, "started")

        # An async function can still monopolize an event loop before its first
        # suspension (for example, ``while True: pass``). Running untrusted
        # backend code on the caller's loop would therefore make an asyncio
        # timeout advisory rather than a security boundary. Give each dispatch
        # a daemon worker and a private event loop. As with synchronous
        # dispatch, a timed-out worker retains its bounded capacity slot until
        # it really exits.
        completed = threading.Event()
        cancellation_requested = threading.Event()
        outcome: list[tuple[bool, Any]] = []
        worker_state: list[tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]]] = []
        worker_state_lock = threading.Lock()

        def request_worker_cancellation() -> None:
            cancellation_requested.set()
            with worker_state_lock:
                state = worker_state[0] if worker_state else None
            if state is None:
                return
            worker_loop, worker_task = state
            try:
                worker_loop.call_soon_threadsafe(worker_task.cancel)
            except RuntimeError:
                # The worker completed between the snapshot and cancellation.
                pass

        def dispatch_async() -> None:
            worker_loop: Optional[asyncio.AbstractEventLoop] = None
            try:
                worker_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(worker_loop)

                async def invoke_backend() -> Any:
                    pending = backend(
                        invocation.tool.server,
                        invocation.tool.remote_name,
                        invocation.arguments,
                        effective_timeout,
                    )
                    if not inspect.isawaitable(pending):
                        raise TypeError("async tool backend must return an awaitable")
                    return await pending

                worker_task = worker_loop.create_task(invoke_backend())
                with worker_state_lock:
                    worker_state.append((worker_loop, worker_task))
                if cancellation_requested.is_set():
                    worker_task.cancel()
                result = worker_loop.run_until_complete(worker_task)
                outcome.append((True, result))
            except BaseException as error:
                outcome.append((False, error))
            finally:
                with worker_state_lock:
                    worker_state.clear()
                try:
                    asyncio.set_event_loop(None)
                    if worker_loop is not None:
                        worker_loop.close()
                finally:
                    completed.set()
                    self._dispatch_capacity.release()

        worker = threading.Thread(
            target=dispatch_async,
            daemon=True,
            name="llmswap-async-tool-dispatch",
        )
        try:
            worker.start()
        except Exception:
            self._dispatch_capacity.release()
            self._emit(
                event_handler,
                invocation,
                ExecutionEventType.FAILED,
                "dispatch_start_failed",
            )
            raise MCPToolExecutionError(
                invocation.tool.registered_name,
                "the backend could not be started",
            ) from None

        caller_loop = asyncio.get_running_loop()
        deadline = caller_loop.time() + effective_timeout
        try:
            while not completed.is_set():
                remaining = deadline - caller_loop.time()
                if remaining <= 0:
                    request_worker_cancellation()
                    # Give cooperative cancellation one short scheduling turn
                    # so backend finalizers normally finish before the caller
                    # observes the timeout. This grace is strictly bounded and
                    # cannot release capacity for a non-yielding worker.
                    grace_deadline = caller_loop.time() + min(0.01, effective_timeout)
                    while (
                        not completed.is_set() and caller_loop.time() < grace_deadline
                    ):
                        await asyncio.sleep(0.001)
                    raise asyncio.TimeoutError
                await asyncio.sleep(min(0.005, remaining))

            succeeded, result_or_error = outcome[0]
            if not succeeded:
                raise result_or_error
            result = result_or_error
        except MCPToolDeniedError:
            self._emit(
                event_handler,
                invocation,
                ExecutionEventType.DENIED,
                "dispatch_denied",
                ExecutionAction.DENY,
            )
            raise
        except asyncio.TimeoutError:
            self._emit(event_handler, invocation, ExecutionEventType.FAILED, "timeout")
            raise MCPToolExecutionError(
                invocation.tool.registered_name, "the backend timed out"
            ) from None
        except asyncio.CancelledError:
            request_worker_cancellation()
            self._emit(
                event_handler, invocation, ExecutionEventType.CANCELLED, "cancelled"
            )
            raise
        except Exception:
            self._emit(
                event_handler, invocation, ExecutionEventType.FAILED, "backend_error"
            )
            raise MCPToolExecutionError(
                invocation.tool.registered_name, "the backend returned an error"
            ) from None

        return self._validate_result(invocation, result, event_handler)

    def _validate_result(
        self,
        invocation: ToolInvocation,
        result: Any,
        event_handler: Optional[ExecutionEventHandler],
    ) -> Any:
        """Validate a completed async result using the synchronous contract."""

        if isinstance(result, Mapping) and result.get("isError") is True:
            self._emit(
                event_handler,
                invocation,
                ExecutionEventType.FAILED,
                "server_reported_error",
            )
            raise MCPToolExecutionError(
                invocation.tool.registered_name, "the MCP server reported an error"
            ) from None

        try:
            _canonical_json(
                result,
                "tool result",
                max_bytes=self.limits.max_result_bytes,
            )
        except _CanonicalJSONLimitError:
            self._emit(
                event_handler,
                invocation,
                ExecutionEventType.RESULT_REJECTED,
                "result_too_large",
            )
            raise MCPExecutionLimitError(
                invocation.tool.registered_name, "result_too_large"
            ) from None
        except ValueError:
            self._emit(
                event_handler,
                invocation,
                ExecutionEventType.RESULT_REJECTED,
                "result_not_json",
            )
            raise MCPToolResultSchemaError(
                invocation.tool.registered_name, "result_not_json"
            ) from None
        output_schema = invocation.tool.output_schema
        if output_schema is not None:
            if not isinstance(result, Mapping) or "structuredContent" not in result:
                self._emit(
                    event_handler,
                    invocation,
                    ExecutionEventType.RESULT_REJECTED,
                    "structured_content_missing",
                )
                raise MCPToolResultSchemaError(
                    invocation.tool.registered_name, "structured_content_missing"
                ) from None
            try:
                validate_schema_instance(result["structuredContent"], output_schema)
            except ValueError:
                self._emit(
                    event_handler,
                    invocation,
                    ExecutionEventType.RESULT_REJECTED,
                    "output_schema_invalid",
                )
                raise MCPToolResultSchemaError(
                    invocation.tool.registered_name, "output_schema_invalid"
                ) from None

        self._emit(event_handler, invocation, ExecutionEventType.SUCCEEDED, "succeeded")
        return result

    def _verify(self, invocation: ToolInvocation) -> None:
        try:
            _bounded_utf8_size(
                invocation._arguments_json,
                "tool arguments",
                self.limits.max_argument_bytes,
            )
        except _CanonicalJSONLimitError:
            raise MCPExecutionLimitError(
                invocation.tool.registered_name, "arguments_too_large"
            ) from None
        except ValueError:
            raise MCPToolSchemaError(
                invocation.tool.registered_name, "invocation_tampered"
            ) from None

        try:
            calculated_definition_digest = invocation.tool.calculated_digest()
        except (TypeError, ValueError, json.JSONDecodeError):
            raise MCPToolSchemaError(
                invocation.tool.registered_name, "definition_tampered"
            ) from None
        if calculated_definition_digest != invocation.tool.definition_digest:
            raise MCPToolSchemaError(
                invocation.tool.registered_name, "definition_tampered"
            )
        try:
            arguments = invocation.arguments
            recreated = ToolInvocation.create(
                invocation.tool,
                arguments,
                invocation_id=invocation.invocation_id,
                max_argument_bytes=self.limits.max_argument_bytes,
            )
        except _CanonicalJSONLimitError:
            raise MCPExecutionLimitError(
                invocation.tool.registered_name, "arguments_too_large"
            ) from None
        except (TypeError, ValueError, json.JSONDecodeError):
            raise MCPToolSchemaError(
                invocation.tool.registered_name, "invocation_tampered"
            ) from None
        if (
            recreated.arguments_digest != invocation.arguments_digest
            or recreated.fingerprint != invocation.fingerprint
        ):
            raise MCPToolSchemaError(
                invocation.tool.registered_name, "invocation_tampered"
            )
        try:
            validate_schema_instance(arguments, invocation.tool.input_schema)
        except ValueError:
            raise MCPToolSchemaError(invocation.tool.registered_name) from None

    def _consume(
        self,
        invocation: ToolInvocation,
        event_handler: Optional[ExecutionEventHandler],
    ) -> None:
        """Atomically make an authorized invocation one-use before dispatch."""

        failure_code = None
        with self._consumed_lock:
            if invocation.fingerprint in self._consumed_invocations:
                failure_code = "invocation_replayed"
            elif (
                len(self._consumed_invocations) >= self.limits.max_consumed_invocations
            ):
                failure_code = "replay_capacity_exhausted"
            else:
                self._consumed_invocations.add(invocation.fingerprint)

        # Never invoke untrusted observers while the replay mutex is held.
        if failure_code is not None:
            self._emit(
                event_handler,
                invocation,
                ExecutionEventType.DENIED,
                failure_code,
                ExecutionAction.DENY,
            )
            if failure_code == "invocation_replayed":
                raise MCPToolDeniedError(invocation.tool.registered_name, failure_code)
            raise MCPExecutionLimitError(
                invocation.tool.registered_name,
                failure_code,
            )

    def _emit(
        self,
        handler: Optional[ExecutionEventHandler],
        invocation: ToolInvocation,
        event: ExecutionEventType,
        code: str,
        action: Optional[ExecutionAction] = None,
    ) -> None:
        if handler is None:
            return
        invocation_id = (
            invocation.invocation_id
            if isinstance(invocation.invocation_id, str)
            and len(invocation.invocation_id) <= MAX_INVOCATION_ID_LENGTH
            and _SAFE_INVOCATION_ID.fullmatch(invocation.invocation_id)
            else "invalid"
        )
        tool_name = (
            invocation.tool.registered_name
            if isinstance(invocation.tool.registered_name, str)
            and len(invocation.tool.registered_name) <= MAX_REGISTERED_TOOL_NAME_LENGTH
            and not any(
                unicodedata.category(character) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
                for character in invocation.tool.registered_name
            )
            else "invalid"
        )
        server = (
            invocation.tool.server
            if isinstance(invocation.tool.server, str)
            and len(invocation.tool.server) <= MAX_SERVER_NAME_LENGTH
            and ":" not in invocation.tool.server
            and not any(
                unicodedata.category(character) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
                for character in invocation.tool.server
            )
            else "invalid"
        )
        public_argument_digest = (
            invocation.arguments_digest
            if isinstance(invocation.arguments_digest, str)
            and len(invocation.arguments_digest) == 64
            and _SAFE_HEX_DIGEST.fullmatch(invocation.arguments_digest)
            else "invalid"
        )
        public_definition_digest = (
            invocation.tool.definition_digest
            if isinstance(invocation.tool.definition_digest, str)
            and len(invocation.tool.definition_digest) == 64
            and _SAFE_HEX_DIGEST.fullmatch(invocation.tool.definition_digest)
            else "invalid"
        )
        record = ExecutionEvent(
            event=event,
            invocation_id=invocation_id,
            tool_name=tool_name,
            server=server,
            definition_digest=public_definition_digest,
            arguments_digest=hmac.new(
                self._event_digest_key,
                public_argument_digest.encode("ascii"),
                hashlib.sha256,
            ).hexdigest(),
            code=code,
            action=action,
            timestamp=time.time(),
        )
        try:
            handler(record)
        except Exception:
            # Observability is non-authoritative and cannot change execution.
            return


__all__ = [
    "ApprovalHandler",
    "AsyncApprovalHandler",
    "AsyncToolBackend",
    "ExecutionAction",
    "ExecutionDecision",
    "ExecutionEvent",
    "ExecutionEventHandler",
    "ExecutionEventType",
    "ExecutionGuard",
    "ExecutionLimits",
    "ExecutionPolicy",
    "MCPToolDefinition",
    "RequireApprovalPolicy",
    "RuleBasedExecutionPolicy",
    "ToolInvocation",
    "validate_schema_instance",
]
