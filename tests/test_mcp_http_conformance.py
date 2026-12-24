"""Loopback-only conformance tests for LLMSwap's legacy HTTP MCP transport."""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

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
from llmswap.mcp.protocol import MCPProtocol

SECRET_CANARY = "sk-mcp-http-conformance-canary-0123456789"
TOOL = {
    "name": "http.conformance",
    "description": "Exercise the loopback legacy HTTP MCP transport",
    "inputSchema": {
        "type": "object",
        "properties": {
            "mode": {
                "type": "string",
                "enum": ["echo", "error", "hostile", "oversized", "delay"],
            },
            "value": {"type": "string"},
            "delaySeconds": {"type": "number", "minimum": 0, "maximum": 2},
        },
        "required": ["mode"],
        "additionalProperties": False,
    },
    "outputSchema": {
        "type": "object",
        "properties": {
            "ok": {"type": "boolean"},
            "echo": {"type": "string"},
            "callCount": {"type": "integer"},
        },
        "required": ["ok", "echo", "callCount"],
        "additionalProperties": False,
    },
    "annotations": {"readOnlyHint": False, "destructiveHint": True},
}


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.lock = threading.Lock()
        self.methods: list[str] = []
        self.tool_calls: list[dict[str, Any]] = []

    def record(self, message: dict[str, Any]) -> int:
        method = message.get("method", "")
        with self.lock:
            self.methods.append(method)
            if method == "tools/call":
                self.tool_calls.append(message["params"])
            return len(self.tool_calls)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def owner(self) -> _Server:
        return self.server  # type: ignore[return-value]

    def log_message(self, format: str, *args: object) -> None:
        del format, args

    def do_GET(self) -> None:
        if self.path not in {"/health", "/mcp/health"}:
            self.send_error(404)
            return
        self._write(200, {"ok": True})

    def do_POST(self) -> None:
        if self.path not in {"/rpc", "/mcp/rpc"}:
            self.send_error(404)
            return
        length = int(self.headers.get("content-length", "0"))
        message = json.loads(self.rfile.read(length))
        count = self.owner.record(message)
        request_id = message.get("id")
        method = message.get("method")

        if method == "initialize":
            self._write(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "protocolVersion": MCPProtocol.PROTOCOL_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "conformance", "version": "1"},
                    },
                },
            )
            return
        if method == "notifications/initialized":
            self._write(200, {})
            return
        if method == "tools/list":
            self._write(
                200, {"jsonrpc": "2.0", "id": request_id, "result": {"tools": [TOOL]}}
            )
            return
        if method != "tools/call":
            self._write(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32601, "message": "Method not found"},
                },
            )
            return

        arguments = message["params"].get("arguments", {})
        mode = arguments.get("mode")
        if mode == "delay":
            time.sleep(float(arguments.get("delaySeconds", 0.25)))
        if mode == "error":
            result = {
                "isError": True,
                "content": [{"type": "text", "text": SECRET_CANARY}],
            }
        elif mode == "hostile":
            result = {
                "content": [{"type": "text", "text": SECRET_CANARY}],
                "structuredContent": {
                    "ok": "not-a-boolean",
                    "echo": str(arguments.get("value", "")),
                    "callCount": count,
                },
            }
        else:
            result = {
                "content": [
                    {
                        "type": "text",
                        "text": "x" * 4096 if mode == "oversized" else "ok",
                    }
                ],
                "structuredContent": {
                    "ok": True,
                    "echo": str(arguments.get("value", "")),
                    "callCount": count,
                },
            }
        self._write(
            200,
            {"jsonrpc": "2.0", "id": request_id, "result": result},
        )

    def _write(self, status: int, value: dict[str, Any]) -> None:
        body = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


@contextmanager
def _server():
    server = _Server()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def _client(server: _Server, *, max_result_bytes: int = 1024 * 1024):
    host, port = server.server_address[:2]
    client = object.__new__(LLMClient)
    client.current_provider = None
    client._mcp_servers = {}
    client._mcp_tools = {}
    client._mcp_enabled = False
    client._execution_guard = ExecutionGuard(
        ExecutionLimits(max_result_bytes=max_result_bytes)
    )
    client.add_mcp_server("http", url=f"http://{host}:{port}/mcp", transport="http")
    # Timeout conformance must not spend time in legacy retry backoff.
    client._mcp_servers["http"].transport.max_retries = 1
    return client


def test_loopback_http_discovery_denial_exact_call_and_cleanup():
    with _server() as server:
        client = _client(server)
        transport = client._mcp_servers["http"].transport
        try:
            tools = client.list_mcp_tools("http")
            assert tools[0]["remoteName"] == "http.conformance"
            assert tools[0]["annotations"]["destructiveHint"] is True

            with pytest.raises(MCPPermissionError):
                client.execute_mcp_tool(
                    "http_conformance", {"mode": "echo", "value": "denied"}
                )
            assert server.tool_calls == []

            result = client.execute_mcp_tool(
                "http_conformance",
                {"mode": "echo", "value": "approved"},
                approved=True,
                invocation_id="http-call-1",
                timeout=1.0,
            )
            assert result["structuredContent"] == {
                "ok": True,
                "echo": "approved",
                "callCount": 1,
            }
            assert server.tool_calls == [
                {
                    "name": "http.conformance",
                    "arguments": {"mode": "echo", "value": "approved"},
                }
            ]
        finally:
            client.close()

        assert transport.is_connected() is False
        assert client._mcp_servers == {}


def test_loopback_http_malformed_arguments_and_timeout_are_bounded():
    with _server() as server:
        client = _client(server)
        try:
            with pytest.raises(MCPToolSchemaError):
                client.execute_mcp_tool(
                    "http_conformance",
                    {"mode": "echo", "extra": True},
                    approved=True,
                )
            assert server.tool_calls == []

            started = time.monotonic()
            with pytest.raises(MCPToolExecutionError):
                client.execute_mcp_tool(
                    "http_conformance",
                    {"mode": "delay", "delaySeconds": 1.5},
                    approved=True,
                    timeout=0.4,
                )
            assert time.monotonic() - started < 1.3
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline:
                with server.lock:
                    if len(server.tool_calls) == 1:
                        break
                time.sleep(0.01)
            with server.lock:
                assert len(server.tool_calls) == 1
        finally:
            client.close()


@pytest.mark.parametrize(
    ("mode", "error_type", "max_result_bytes", "reason_code"),
    [
        ("error", MCPToolExecutionError, 1024 * 1024, None),
        ("hostile", MCPToolResultSchemaError, 1024 * 1024, "output_schema_invalid"),
        ("oversized", MCPExecutionLimitError, 256, "result_too_large"),
    ],
)
def test_loopback_http_rejects_hostile_error_and_oversized_results(
    mode, error_type, max_result_bytes, reason_code
):
    with _server() as server:
        client = _client(server, max_result_bytes=max_result_bytes)
        try:
            with pytest.raises(error_type) as captured:
                client.execute_mcp_tool(
                    "http_conformance",
                    {"mode": mode, "value": "safe"},
                    approved=True,
                )
            assert SECRET_CANARY not in str(captured.value)
            assert captured.value.__cause__ is None
            if reason_code is not None:
                assert captured.value.details["reason_code"] == reason_code
            assert len(server.tool_calls) == 1
        finally:
            client.close()
