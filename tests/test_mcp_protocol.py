"""MCP protocol lifecycle regressions."""

import pytest

from llmswap.mcp.client import MCPClient
from llmswap.mcp.exceptions import MCPError, MCPProtocolError
from llmswap.mcp.protocol import MCPProtocol


class FakeTransport:
    def __init__(self):
        self.messages = []

    def send_message(self, message, timeout=None):
        self.messages.append(message)

    def receive_message(self, timeout=None):
        return {
            "jsonrpc": "2.0",
            "id": self.messages[0]["id"],
            "result": {
                "protocolVersion": MCPProtocol.PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "test-server", "version": "1.0"},
            },
        }


class InterleavedTransport:
    def __init__(self, response_id):
        self.messages = []
        self.incoming = [
            {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"},
            {
                "jsonrpc": "2.0",
                "id": response_id,
                "result": {"tools": []},
            },
        ]

    def send_message(self, message, timeout=None):
        self.messages.append(message)

    def receive_message(self, timeout=None):
        return self.incoming.pop(0)

    def close(self):
        pass


class MismatchedResponseTransport:
    def __init__(self):
        self.closed = False

    def receive_message(self, timeout=None):
        return {"jsonrpc": "2.0", "id": "another-request", "result": {}}

    def close(self):
        self.closed = True


class RemoteErrorTransport:
    timeout = 1

    def __init__(self):
        self.closed = False

    def send_and_receive(self, message, timeout=None):
        return {
            "jsonrpc": "2.0",
            "id": message["id"],
            "error": {
                "code": -32001,
                "message": "SECRET_CANARY_REMOTE_MESSAGE",
                "data": {"token": "SECRET_CANARY_REMOTE_DATA"},
            },
        }

    def close(self):
        self.closed = True


class EnvelopeStreamTransport:
    timeout = 1

    def __init__(self, envelope):
        self.envelope = envelope
        self.closed = False

    def receive_message(self, timeout=None):
        return self.envelope

    def close(self):
        self.closed = True


class EnvelopeHTTPTransport:
    timeout = 1

    def __init__(self, envelope):
        self.envelope = envelope
        self.closed = False

    def send_and_receive(self, message, timeout=None):
        return self.envelope

    def close(self):
        self.closed = True


class PaginatedHTTPTransport:
    timeout = 1

    def __init__(self, pages):
        self.pages = list(pages)
        self.calls = []
        self.closed = False

    def send_and_receive(self, message, timeout=None):
        self.calls.append(message)
        return {
            "jsonrpc": "2.0",
            "id": message["id"],
            "result": self.pages.pop(0),
        }

    def close(self):
        self.closed = True


def _assert_remote_error_is_sanitized(error):
    rendered = f"{error!r} {error} {error.details!r}"
    assert "SECRET_CANARY" not in rendered
    assert error.details == {"remote_code": -32001}


def test_initialize_uses_current_protocol_and_sends_initialized_notification():
    client = MCPClient()
    client.transport = FakeTransport()

    client._initialize()

    initialize, initialized = client.transport.messages
    assert initialize["method"] == "initialize"
    assert initialize["params"]["protocolVersion"] == "2025-11-25"
    assert initialized == {
        "jsonrpc": "2.0",
        "method": "notifications/initialized",
    }
    assert client._initialized is True


def test_connect_stdio_rejects_reconnect_without_displacing_live_transport():
    client = MCPClient()
    existing = FakeTransport()
    client.transport = existing
    client._initialized = True

    from llmswap.mcp.exceptions import MCPConnectionError

    with pytest.raises(MCPConnectionError, match="already connected"):
        client.connect_stdio(["unused"])

    assert client.transport is existing
    assert client._initialized is True


def test_close_clears_connection_state_even_when_transport_close_raises():
    class FailingCloseTransport(FakeTransport):
        def close(self):
            raise RuntimeError("close failed")

    client = MCPClient()
    client.transport = FailingCloseTransport()
    client._initialized = True
    client._server_info = {"name": "server"}

    with pytest.raises(RuntimeError, match="close failed"):
        client.close()

    assert client.transport is None
    assert client._initialized is False
    assert client._server_info is None


def test_response_matching_skips_interleaved_notifications():
    client = MCPClient()
    client._initialized = True
    request_id = "tools-request"
    client.transport = InterleavedTransport(request_id)

    response = client._receive_response(request_id)

    assert response.result == {"tools": []}


def test_response_matching_rejects_mismatched_response_and_closes():
    client = MCPClient()
    client._initialized = True
    transport = MismatchedResponseTransport()
    client.transport = transport

    with pytest.raises(MCPProtocolError, match="mismatched response id"):
        client._receive_response("expected-request")

    assert transport.closed is True
    assert client.transport is None


@pytest.mark.parametrize("operation", ["list_tools", "list_resources"])
def test_discovery_remote_error_does_not_retain_server_secret(operation):
    client = MCPClient()
    client._initialized = True
    client.transport = RemoteErrorTransport()

    with pytest.raises(MCPError) as exc_info:
        getattr(client, operation)()

    _assert_remote_error_is_sanitized(exc_info.value)


def test_tool_remote_error_does_not_retain_server_secret():
    client = MCPClient()
    client._initialized = True
    client.transport = RemoteErrorTransport()

    with pytest.raises(MCPError) as exc_info:
        client.call_tool("test", {})

    _assert_remote_error_is_sanitized(exc_info.value)


@pytest.mark.parametrize("path", ["stdio", "http"])
@pytest.mark.parametrize(
    "envelope",
    [
        None,
        {"jsonrpc": "1.0", "id": "request-1", "result": {}},
        {
            "jsonrpc": "2.0",
            "id": "request-1",
            "method": "server/request",
            "result": {},
        },
        {"jsonrpc": "2.0", "id": "request-1"},
        {
            "jsonrpc": "2.0",
            "id": "request-1",
            "result": {},
            "error": {"code": -1, "message": "bad"},
        },
        {"jsonrpc": "2.0", "id": "request-1", "error": "bad"},
        {
            "jsonrpc": "2.0",
            "id": "request-1",
            "error": {"code": True, "message": "bad"},
        },
        {
            "jsonrpc": "2.0",
            "id": "request-1",
            "error": {"code": -1, "message": 42},
        },
    ],
    ids=[
        "non-object",
        "wrong-version",
        "method-and-id",
        "missing-result-error",
        "both-result-error",
        "non-mapping-error",
        "boolean-error-code",
        "non-string-error-message",
    ],
)
def test_strict_response_envelope_rejects_stdio_and_http(path, envelope):
    client = MCPClient()
    client._initialized = True
    transport = (
        EnvelopeStreamTransport(envelope)
        if path == "stdio"
        else EnvelopeHTTPTransport(envelope)
    )
    client.transport = transport

    with pytest.raises(MCPProtocolError):
        if path == "stdio":
            client._receive_response("request-1")
        else:
            client._send_request(
                {"jsonrpc": "2.0", "id": "request-1", "method": "tools/list"},
                "request-1",
            )

    assert transport.closed is True
    assert client.transport is None


@pytest.mark.parametrize("path", ["stdio", "http"])
def test_strict_response_envelope_accepts_explicit_null_result(path):
    envelope = {"jsonrpc": "2.0", "id": "request-1", "result": None}
    client = MCPClient()
    client._initialized = True
    client.transport = (
        EnvelopeStreamTransport(envelope)
        if path == "stdio"
        else EnvelopeHTTPTransport(envelope)
    )

    if path == "stdio":
        response = client._receive_response("request-1")
    else:
        response = client._send_request(
            {"jsonrpc": "2.0", "id": "request-1", "method": "tools/list"},
            "request-1",
        )

    assert response.result is None
    assert response.is_error() is False


def test_paginated_discovery_enforces_cumulative_serialized_byte_budget():
    pages = [
        {
            "tools": [{"name": "first", "description": "x" * 300}],
            "nextCursor": "page-2",
        },
        {"tools": [{"name": "second", "description": "x" * 300}]},
    ]
    client = MCPClient()
    client._initialized = True
    client.MAX_DISCOVERY_BYTES = 600
    transport = PaginatedHTTPTransport(pages)
    client.transport = transport

    with pytest.raises(MCPProtocolError, match="discovery byte limit"):
        client.list_tools()

    assert len(transport.calls) == 2
    assert transport.closed is True
    assert client.transport is None


def test_paginated_discovery_rejects_oversized_cursor_before_retaining_it():
    client = MCPClient()
    client._initialized = True
    transport = PaginatedHTTPTransport(
        [{"tools": [], "nextCursor": "x" * (MCPClient.MAX_CURSOR_BYTES + 1)}]
    )
    client.transport = transport

    with pytest.raises(MCPProtocolError, match="oversized pagination cursor"):
        client.list_tools()

    assert transport.closed is True
