"""Deterministic high-level MCP conformance tests over a real stdio process."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from llmswap.client import LLMClient
from llmswap.execution import ExecutionGuard, ExecutionLimits
from llmswap.mcp.exceptions import (
    MCPExecutionLimitError,
    MCPPermissionError,
    MCPToolExecutionError,
    MCPToolResultSchemaError,
    MCPToolSchemaError,
)

SERVER = Path(__file__).parent / "fixtures" / "mcp_stdio_conformance_server.py"
SECRET_CANARY = "sk-mcp-conformance-canary-0123456789"


def _client(audit_path: Path, *, max_result_bytes: int = 1024 * 1024):
    client = object.__new__(LLMClient)
    client.current_provider = None
    client._mcp_servers = {}
    client._mcp_tools = {}
    client._mcp_enabled = False
    client._execution_guard = ExecutionGuard(
        ExecutionLimits(max_result_bytes=max_result_bytes)
    )
    client.add_mcp_server(
        "fixture",
        command=[sys.executable, str(SERVER), str(audit_path)],
    )
    return client


def _audit(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _tool_calls(path: Path):
    return [record for record in _audit(path) if record["method"] == "tools/call"]


def test_real_stdio_discovery_preserves_schema_annotations_and_lifecycle(tmp_path):
    audit_path = tmp_path / "audit.jsonl"
    client = _client(audit_path)
    try:
        tools = client.list_mcp_tools("fixture")

        assert len(tools) == 1
        assert tools[0]["name"] == "conformance_execute"
        assert tools[0]["remoteName"] == "conformance.execute"
        assert tools[0]["inputSchema"]["additionalProperties"] is False
        assert tools[0]["outputSchema"]["required"] == [
            "ok",
            "echo",
            "callCount",
        ]
        assert tools[0]["annotations"]["destructiveHint"] is True
        assert tools[0]["_meta"] == {"conformance.llmswap.dev/fixture": True}
        assert [record["method"] for record in _audit(audit_path)[:3]] == [
            "initialize",
            "notifications/initialized",
            "tools/list",
        ]
    finally:
        client.close()


def test_real_stdio_denial_then_exact_approval_calls_remote_tool_once(tmp_path):
    audit_path = tmp_path / "audit.jsonl"
    client = _client(audit_path)
    try:
        arguments = {"mode": "echo", "value": "customer-42"}
        with pytest.raises(MCPPermissionError):
            client.execute_mcp_tool("conformance_execute", arguments)
        assert _tool_calls(audit_path) == []

        invocation = client.prepare_mcp_tool_call(
            "conformance_execute",
            arguments,
            invocation_id="provider-call-1",
        )
        arguments["value"] = "mutated-after-approval"
        result = client.execute_mcp_invocation(invocation, approved=True, timeout=1.0)

        assert result["structuredContent"] == {
            "ok": True,
            "echo": "customer-42",
            "callCount": 1,
        }
        assert _tool_calls(audit_path) == [
            {
                "method": "tools/call",
                "name": "conformance.execute",
                "arguments": {"mode": "echo", "value": "customer-42"},
                "callCount": 1,
            }
        ]
    finally:
        client.close()


def test_real_stdio_malformed_arguments_fail_before_tools_call(tmp_path):
    audit_path = tmp_path / "audit.jsonl"
    client = _client(audit_path)
    try:
        with pytest.raises(MCPToolSchemaError):
            client.execute_mcp_tool(
                "conformance_execute",
                {"mode": "echo", "unexpected": True},
                approved=True,
            )

        assert _tool_calls(audit_path) == []
    finally:
        client.close()


def test_real_stdio_timeout_is_bounded_and_process_is_cleaned_up(tmp_path):
    audit_path = tmp_path / "audit.jsonl"
    client = _client(audit_path)
    transport = client._mcp_servers["fixture"].transport
    process = transport._process
    started = time.monotonic()

    with pytest.raises(MCPToolExecutionError):
        client.execute_mcp_tool(
            "conformance_execute",
            {"mode": "delay", "delaySeconds": 0.5},
            approved=True,
            timeout=0.05,
        )
    elapsed = time.monotonic() - started
    client.close()

    assert elapsed < 0.4
    assert len(_tool_calls(audit_path)) == 1
    assert process.poll() is not None
    assert client._mcp_servers == {}
    assert client._mcp_tools == {}


@pytest.mark.parametrize(
    ("mode", "error_type", "max_result_bytes", "reason_code"),
    [
        ("error", MCPToolExecutionError, 1024 * 1024, None),
        ("hostile", MCPToolResultSchemaError, 1024 * 1024, "output_schema_invalid"),
        ("oversized", MCPExecutionLimitError, 256, "result_too_large"),
    ],
)
def test_real_stdio_rejects_hostile_error_and_oversized_results(
    tmp_path, mode, error_type, max_result_bytes, reason_code
):
    audit_path = tmp_path / f"{mode}.jsonl"
    client = _client(audit_path, max_result_bytes=max_result_bytes)
    try:
        with pytest.raises(error_type) as captured:
            client.execute_mcp_tool(
                "conformance_execute",
                {"mode": mode, "value": "safe"},
                approved=True,
            )

        assert SECRET_CANARY not in str(captured.value)
        assert captured.value.__cause__ is None
        if reason_code is not None:
            assert captured.value.details["reason_code"] == reason_code
        assert len(_tool_calls(audit_path)) == 1
    finally:
        client.close()
