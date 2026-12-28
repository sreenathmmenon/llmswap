"""Adversarial bounds and deadline tests for synchronous MCP transports."""

from __future__ import annotations

import io
import json
import logging
import os
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

import llmswap.mcp.transports._remote_deadline as deadline_module
import llmswap.mcp.transports.http as http_module
import llmswap.mcp.transports.sse as sse_module
import llmswap.security as security_module
from llmswap.mcp.client import MCPClient
from llmswap.mcp.exceptions import (
    MCPAuthenticationError,
    MCPConnectionError,
    MCPProtocolError,
    MCPTimeoutError,
    MCPTransportError,
)
from llmswap.mcp.protocol import MCPProtocol
from llmswap.mcp.transports.http import HTTPTransport
from llmswap.mcp.transports.sse import SSETransport
from llmswap.mcp.transports.stdio import StdioTransport

ADVERSARIAL_STDIO = (
    Path(__file__).parent / "fixtures" / "mcp_stdio_adversarial_server.py"
)
SECRET_CANARY = "SECRET_CANARY_REMOTE_REASON_AND_BODY"


def _assert_opaque_error(error: BaseException) -> None:
    assert SECRET_CANARY not in f"{error!r} {error}"
    assert error.__cause__ is None
    assert error.__context__ is None


class _AdversarialHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, mode: str):
        super().__init__(("127.0.0.1", 0), _AdversarialHandler)
        self.mode = mode
        self.event_attempts = 0


class _AdversarialHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def owner(self) -> _AdversarialHTTPServer:
        return self.server  # type: ignore[return-value]

    def log_message(self, format: str, *args: object) -> None:
        del format, args

    def do_GET(self) -> None:
        if self.path in {"/health", "/mcp/health"}:
            self._write_json({"ok": True})
            return
        if self.path in {"/events", "/mcp/events"}:
            self.owner.event_attempts += 1
            if self.owner.mode == "slow_sse_headers":
                time.sleep(0.2)
            if self.owner.mode == "auth_rejected":
                self.send_response(401)
                self.send_header("content-length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("connection", "close")
            self.end_headers()
            if self.owner.mode == "oversized_sse":
                payload = b'data: {"value":"' + (b"x" * 4096) + b'"}\n\n'
            elif self.owner.mode == "malformed_sse":
                payload = b"data: {not-json}\n\n"
            elif self.owner.mode == "nested_sse":
                payload = b"data: " + (b"[" * 10000) + (b"]" * 10000) + b"\n\n"
            elif self.owner.mode == "large_sse_flood":
                event = (
                    b'data: {"jsonrpc":"2.0","method":"notice","params":{"payload":"'
                    + (b"x" * 70000)
                    + b'"}}\n\n'
                )
                payload = event * 3
            elif self.owner.mode == "crlf_sse":
                payload = b'data: {"jsonrpc":"2.0","method":"crlf-notice"}\r\n\r\n'
            else:
                payload = b'data: {"jsonrpc":"2.0","method":"notice"}\n\n'
            try:
                self.wfile.write(payload)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.close_connection = True
            return
        self.send_error(404)

    def do_POST(self) -> None:
        length = int(self.headers.get("content-length", "0"))
        request = json.loads(self.rfile.read(length))
        if self.path in {"/messages", "/mcp/messages"}:
            self._write_json({"accepted": True})
            return
        if self.path not in {"/rpc", "/mcp/rpc"}:
            self.send_error(404)
            return
        response = {
            "jsonrpc": "2.0",
            "id": request.get("id"),
            "result": {"padding": "x" * 4096},
        }
        if self.owner.mode == "slow_http_body":
            response["result"] = {"ok": True}
            body = json.dumps(response).encode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            try:
                for value in body:
                    self.wfile.write(bytes([value]))
                    self.wfile.flush()
                    time.sleep(0.01)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        self._write_json(response)

    def _write_json(self, value) -> None:
        body = json.dumps(value).encode("utf-8")
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


@contextmanager
def _http_server(mode: str):
    server = _AdversarialHTTPServer(mode)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def _url(server) -> str:
    host, port = server.server_address[:2]
    return f"http://{host}:{port}/mcp"


def test_stdio_rejects_unterminated_oversized_frame_and_terminates_process():
    transport = StdioTransport(
        [sys.executable, str(ADVERSARIAL_STDIO), "no_newline"],
        max_message_bytes=256,
    )
    transport.connect()
    process = transport._process
    request = MCPProtocol.initialize({"name": "test", "version": "1"})
    transport.send_message(request.to_dict())

    with pytest.raises(MCPTransportError, match="framing limit"):
        transport.receive_message(timeout=1)
    transport.close()

    assert process.poll() is not None
    assert transport.is_connected() is False


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group assertion")
def test_stdio_terminal_failure_terminates_server_descendants(tmp_path):
    pid_file = tmp_path / "descendant.pid"
    transport = StdioTransport(
        [
            sys.executable,
            str(ADVERSARIAL_STDIO),
            f"descendant_no_newline={pid_file}",
        ],
        max_message_bytes=256,
    )
    descendant_pid = None
    try:
        transport.connect()
        request = MCPProtocol.initialize({"name": "test", "version": "1"})
        transport.send_message(request.to_dict())

        with pytest.raises(MCPTransportError, match="framing limit"):
            transport.receive_message(timeout=1)

        deadline = time.monotonic() + 1
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.005)
        descendant_pid = int(pid_file.read_text(encoding="utf-8"))

        while time.monotonic() < deadline:
            try:
                os.kill(descendant_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.01)
        else:
            pytest.fail("terminal MCP failure left a descendant process alive")
    finally:
        transport.close()
        if descendant_pid is not None:
            try:
                os.kill(descendant_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_stdio_notification_queue_is_bounded_and_fails_closed():
    client = MCPClient()
    client.connect_stdio(
        [sys.executable, str(ADVERSARIAL_STDIO), "queue_flood"],
        max_queue_messages=4,
    )
    transport = client.transport
    process = transport._process
    request = MCPProtocol.list_tools()
    transport.send_message(request.to_dict())

    deadline = time.monotonic() + 1
    while transport._failure is None and time.monotonic() < deadline:
        time.sleep(0.005)

    with pytest.raises(MCPTransportError, match="queue exceeded"):
        transport.receive_message(timeout=0.1)
    client.close()

    assert process.poll() is not None
    assert transport._message_queue.maxsize == 4


def test_stdio_notification_queue_has_cumulative_byte_budget():
    client = MCPClient()
    client.connect_stdio(
        [sys.executable, str(ADVERSARIAL_STDIO), "large_queue_flood"],
        max_message_bytes=100000,
        max_queue_messages=10,
        max_queue_bytes=100000,
    )
    transport = client.transport
    process = transport._process
    transport.send_message(MCPProtocol.list_tools().to_dict())

    deadline = time.monotonic() + 1
    while transport._failure is None and time.monotonic() < deadline:
        time.sleep(0.005)

    with pytest.raises(MCPTransportError, match="queue exceeded"):
        transport.receive_message(timeout=0.1)
    client.close()

    assert transport._queued_bytes == 0
    assert process.poll() is not None


def test_stdio_stderr_is_drained_without_retaining_untrusted_text(caplog):
    secret = "sk-stderr-secret-never-log"
    transport = StdioTransport(["unused"])
    transport._process = SimpleNamespace(
        stderr=io.BytesIO(f"server failed with {secret}\n".encode())
    )
    transport._running = True

    with caplog.at_level(logging.DEBUG):
        transport._read_stderr()

    assert secret not in caplog.text
    assert "content suppressed" in caplog.text


def test_stdio_start_failure_is_opaque_and_cleanup_does_not_deadlock(
    monkeypatch, caplog
):
    def fail_start(*args, **kwargs):
        del args, kwargs
        raise RuntimeError(SECRET_CANARY)

    monkeypatch.setattr("llmswap.mcp.transports.stdio.subprocess.Popen", fail_start)
    transport = StdioTransport(["untrusted-command"])
    started = time.monotonic()
    with pytest.raises(MCPConnectionError) as captured:
        transport.connect()

    assert time.monotonic() - started < 0.1
    _assert_opaque_error(captured.value)
    assert SECRET_CANARY not in caplog.text
    assert transport.is_connected() is False


def test_stdio_send_failure_does_not_retain_raw_stream_error():
    class FailingInput:
        def write(self, data):
            del data
            raise OSError(SECRET_CANARY)

        def flush(self):
            pass

    transport = StdioTransport(["unused"])
    transport._process = SimpleNamespace(
        stdin=FailingInput(),
        poll=lambda: None,
        terminate=lambda: None,
    )
    transport._running = True
    transport._connected = True

    with pytest.raises(MCPTransportError) as captured:
        transport.send_message({"jsonrpc": "2.0", "method": "test"}, timeout=0.1)

    _assert_opaque_error(captured.value)


def test_stdio_oversized_no_newline_stderr_is_chunked_and_cleaned(caplog):
    client = MCPClient()

    with caplog.at_level(logging.DEBUG):
        client.connect_stdio(
            [sys.executable, str(ADVERSARIAL_STDIO), "oversized_stderr"],
            timeout=5.0,
        )
    transport = client.transport
    process = transport._process
    client.close()

    assert transport._stderr_observed is True
    assert "SECRET_STDERR_CANARY" not in caplog.text
    assert "content suppressed" in caplog.text
    assert process.poll() is not None


@pytest.mark.parametrize(
    "transport",
    [
        StdioTransport(["unused"]),
        SSETransport("http://localhost:8000/mcp"),
    ],
)
def test_transport_receive_debug_logs_never_retain_untrusted_response_id(
    transport, caplog
):
    canary = "SECRET_RESPONSE_ID\nforged-log"
    message = {"jsonrpc": "2.0", "id": canary, "result": None}
    transport._message_queue.put_nowait((message, 1))
    transport._queued_bytes = 1

    with caplog.at_level(logging.DEBUG):
        assert transport.receive_message(timeout=0.1) is message

    assert canary not in caplog.text
    assert "forged-log" not in caplog.text
    assert "response" in caplog.text


def test_stdio_malformed_json_fails_closed_and_terminates_process():
    transport = StdioTransport(
        [sys.executable, str(ADVERSARIAL_STDIO), "malformed_json"]
    )
    transport.connect()
    process = transport._process
    request = MCPProtocol.initialize({"name": "test", "version": "1"})
    transport.send_message(request.to_dict())

    with pytest.raises(MCPTransportError, match="JSONDecodeError"):
        transport.receive_message(timeout=1)
    transport.close()

    assert process.poll() is not None
    assert transport.is_connected() is False


def test_connect_remote_error_does_not_retain_server_secret():
    client = MCPClient()

    with pytest.raises(MCPConnectionError) as exc_info:
        client.connect_stdio(
            [sys.executable, str(ADVERSARIAL_STDIO), "initialize_error"]
        )

    error = exc_info.value
    rendered = f"{error!r} {error} {error.details!r}"
    assert "SECRET_CANARY" not in rendered
    assert error.details == {"remote_code": -32001}
    assert client.transport is None


def test_mcp_receive_deadline_is_not_reset_by_notification_flood():
    client = MCPClient()
    client.connect_stdio(
        [sys.executable, str(ADVERSARIAL_STDIO), "notification_deadline"]
    )
    transport = client.transport
    process = transport._process
    request = MCPProtocol.list_tools()
    transport.send_message(request.to_dict())
    started = time.monotonic()

    with pytest.raises(MCPTimeoutError):
        client._receive_response(request.id, timeout=0.06)

    assert time.monotonic() - started < 0.3
    assert client.transport is None
    assert process.poll() is not None


def test_server_initiated_request_fails_immediately_without_blocking_reply():
    client = MCPClient()
    client.connect_stdio(
        [sys.executable, str(ADVERSARIAL_STDIO), "server_request_no_read"]
    )
    transport = client.transport
    process = transport._process
    started = time.monotonic()

    with pytest.raises(MCPProtocolError) as exc_info:
        client.list_tools(timeout=0.05)

    elapsed = time.monotonic() - started
    rendered = f"{exc_info.value!r} {exc_info.value}"
    assert "SECRET_CANARY" not in rendered
    assert elapsed < 0.3
    assert client.transport is None
    assert process.poll() is not None


def test_stdio_blocked_outbound_write_obeys_single_request_deadline():
    client = MCPClient()
    client.connect_stdio(
        [sys.executable, str(ADVERSARIAL_STDIO), "outbound_no_read"],
        max_message_bytes=256 * 1024,
    )
    transport = client.transport
    process = transport._process
    started = time.monotonic()

    with pytest.raises(MCPTimeoutError, match="send deadline"):
        client.call_tool("large", {"value": "x" * (240 * 1024)}, timeout=0.05)

    assert time.monotonic() - started < 0.4
    assert client.transport is None
    assert process.poll() is not None


def test_stdio_outbound_unicode_size_uses_compact_utf8_bytes():
    message = {
        "jsonrpc": "2.0",
        "method": "unicode/notification",
        "params": {"value": "😀"},
    }
    compact = json.dumps(
        message,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    assert len(json.dumps(message).encode("utf-8")) > len(compact)

    transport = StdioTransport(
        [sys.executable, str(ADVERSARIAL_STDIO), "normal"],
        max_message_bytes=len(compact),
    )
    transport.connect()
    transport.send_message(message, timeout=0.5)
    assert transport.is_connected() is True
    transport.close()


def test_sse_send_propagates_remaining_per_call_timeout(monkeypatch):
    observed = []

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    def open_url(request, *, timeout, allow_private_network):
        observed.append(timeout)
        return Response()

    with _http_server("normal") as server:
        transport = SSETransport(_url(server))
        transport._connected = True
        transport._running = True
        monkeypatch.setattr(sse_module, "open_validated_url", open_url)

        transport.send_message(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            timeout=0.2,
        )

        assert len(observed) == 1
        assert 0 < observed[0] <= 0.2 + 1e-6
        transport.close()


@pytest.mark.parametrize(
    ("transport_kind", "operation", "status", "error_type"),
    [
        ("http", "connect", 401, MCPAuthenticationError),
        ("http", "send", 500, MCPTransportError),
        ("http", "send", 429, MCPTransportError),
        ("sse", "connect", 403, MCPAuthenticationError),
        ("sse", "send", 500, MCPConnectionError),
        ("sse", "send", 429, MCPTransportError),
    ],
)
def test_remote_http_error_reason_body_and_chain_are_opaque(
    monkeypatch, transport_kind, operation, status, error_type
):
    module = http_module if transport_kind == "http" else sse_module

    def reject(*args, **kwargs):
        del args, kwargs
        raise urllib.error.HTTPError(
            "https://example.com/mcp",
            status,
            SECRET_CANARY,
            {"Retry-After": SECRET_CANARY},
            io.BytesIO(SECRET_CANARY.encode("utf-8")),
        )

    monkeypatch.setattr(module, "open_validated_url", reject)
    if transport_kind == "http":
        transport = HTTPTransport("https://example.com/mcp", timeout=0.2)
    else:
        transport = SSETransport(
            "https://example.com/mcp", timeout=0.2, reconnect_interval=1
        )
    if operation == "send":
        transport._connected = True
        if transport_kind == "sse":
            transport._running = True
        invoke = lambda: transport.send_message(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            timeout=0.1,
        )
    else:
        invoke = transport.connect

    with pytest.raises(error_type) as captured:
        invoke()
    _assert_opaque_error(captured.value)
    transport.close()


@pytest.mark.parametrize("transport_kind", ["http", "sse"])
def test_remote_url_error_reason_and_chain_are_opaque(monkeypatch, transport_kind):
    module = http_module if transport_kind == "http" else sse_module

    def reject(*args, **kwargs):
        del args, kwargs
        raise urllib.error.URLError(SECRET_CANARY)

    monkeypatch.setattr(module, "open_validated_url", reject)
    if transport_kind == "http":
        transport = HTTPTransport("https://example.com/mcp", timeout=0.1)
    else:
        transport = SSETransport(
            "https://example.com/mcp", timeout=0.1, reconnect_interval=1
        )

    with pytest.raises(MCPConnectionError) as captured:
        transport.connect()
    _assert_opaque_error(captured.value)
    transport.close()


@pytest.mark.parametrize("transport_kind", ["http", "sse"])
def test_nonstandard_response_reason_is_never_exposed(monkeypatch, transport_kind):
    class Response:
        status = 502
        reason = SECRET_CANARY
        headers = None

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def close(self):
            pass

    module = http_module if transport_kind == "http" else sse_module
    monkeypatch.setattr(
        module, "open_validated_url", lambda *args, **kwargs: Response()
    )
    if transport_kind == "http":
        transport = HTTPTransport("https://example.com/mcp", timeout=0.1)
    else:
        transport = SSETransport(
            "https://example.com/mcp", timeout=0.1, reconnect_interval=1
        )

    with pytest.raises(MCPConnectionError) as captured:
        transport.connect()
    _assert_opaque_error(captured.value)
    transport.close()


def test_http_discovery_retries_keep_remote_failure_and_chain_opaque(monkeypatch):
    attempts = 0

    def reject(*args, **kwargs):
        nonlocal attempts
        del args, kwargs
        attempts += 1
        raise urllib.error.HTTPError(
            "https://example.com/mcp",
            503,
            SECRET_CANARY,
            {},
            io.BytesIO(SECRET_CANARY.encode("utf-8")),
        )

    monkeypatch.setattr(http_module, "open_validated_url", reject)
    transport = HTTPTransport(
        "https://example.com/mcp", timeout=0.2, max_retries=2, retry_backoff=0
    )
    transport._connected = True

    with pytest.raises(MCPTransportError, match="after 2 attempts") as captured:
        transport.send_and_receive(MCPProtocol.list_tools().to_dict(), timeout=0.1)

    assert attempts == 2
    _assert_opaque_error(captured.value)


def test_remote_malformed_protocol_payload_has_clean_exception_chain(monkeypatch):
    transport = HTTPTransport("https://example.com/mcp", timeout=0.1)
    transport._connected = True
    monkeypatch.setattr(
        transport,
        "_send_http_request",
        lambda *args, **kwargs: SECRET_CANARY + "{not-json",
    )

    with pytest.raises(MCPTransportError) as captured:
        transport.send_and_receive(MCPProtocol.list_tools().to_dict())

    _assert_opaque_error(captured.value)


def test_sse_malformed_protocol_payload_has_clean_exception_chain():
    transport = SSETransport("https://example.com/mcp", timeout=0.1)
    transport._connected = True
    transport._running = True
    payload = "data: " + SECRET_CANARY + "{not-json"
    transport._process_sse_event(payload, len(payload.encode("utf-8")))

    with pytest.raises(MCPTransportError) as captured:
        transport.receive_message(timeout=0.01)

    _assert_opaque_error(captured.value)
    transport.close()


def test_http_slow_trickle_body_obeys_one_hard_monotonic_deadline():
    with _http_server("slow_http_body") as server:
        transport = HTTPTransport(_url(server), timeout=0.2, max_retries=1)
        transport.connect()
        started = time.monotonic()
        with pytest.raises(MCPTimeoutError) as captured:
            transport.send_and_receive(MCPProtocol.list_tools().to_dict(), timeout=0.05)
        elapsed = time.monotonic() - started
        _assert_opaque_error(captured.value)
        assert elapsed < 0.15
        transport.close()


@pytest.mark.parametrize("transport_kind", ["http", "sse"])
def test_remote_dns_resolution_is_inside_transport_deadline(
    monkeypatch, transport_kind
):
    original = security_module.socket.getaddrinfo

    def slow_resolution(*args, **kwargs):
        time.sleep(0.35)
        return original(*args, **kwargs)

    monkeypatch.setattr(security_module.socket, "getaddrinfo", slow_resolution)
    with _http_server("normal") as server:
        if transport_kind == "http":
            transport = HTTPTransport(_url(server), timeout=0.02)
        else:
            transport = SSETransport(_url(server), timeout=0.02, reconnect_interval=1)
        started = time.monotonic()
        with pytest.raises(MCPTimeoutError) as captured:
            transport.connect()
        assert time.monotonic() - started < 0.25
        _assert_opaque_error(captured.value)
        transport.close()
        time.sleep(0.37)


def test_sse_response_headers_are_inside_connect_deadline():
    with _http_server("slow_sse_headers") as server:
        transport = SSETransport(_url(server), timeout=0.02, reconnect_interval=1)
        started = time.monotonic()
        with pytest.raises(MCPTimeoutError) as captured:
            transport.connect()
        assert time.monotonic() - started < 0.25
        _assert_opaque_error(captured.value)
        transport.close()


def test_remote_deadline_workers_have_global_capacity_bound(monkeypatch):
    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(deadline_module, "_REMOTE_OPERATION_SLOTS", slots)
    entered = threading.Event()
    release = threading.Event()

    def blocked_operation():
        entered.set()
        release.wait(1)
        return 200

    first = deadline_module.run_remote_operation(blocked_operation, 0.02)
    assert entered.is_set()
    assert first.failure is not None and first.failure.kind == "timeout"

    transport = HTTPTransport("https://example.com/mcp", timeout=0.05)
    with pytest.raises(MCPTransportError, match="capacity exhausted") as captured:
        transport.connect()
    _assert_opaque_error(captured.value)
    release.set()


def test_sse_listener_connect_and_idle_read_are_timeout_bounded(monkeypatch):
    observed = []

    class Response:
        status = 200

        def read(self, _size):
            return b""

        def close(self):
            pass

    def open_url(request, *, timeout, allow_private_network):
        observed.append(timeout)
        return Response()

    transport = SSETransport(
        "https://example.com/mcp", timeout=1.25, reconnect_interval=1
    )
    transport._running = True
    monkeypatch.setattr(sse_module, "open_validated_url", open_url)

    transport._connect_and_listen()

    assert observed == [1.25]


def test_http_rejects_declared_oversized_body_and_closes_transport():
    with _http_server("oversized_http") as server:
        transport = HTTPTransport(_url(server), max_response_bytes=128, max_retries=1)
        transport.connect()
        request = MCPProtocol.list_tools()

        with pytest.raises(MCPTransportError, match="body limit"):
            transport.send_and_receive(request.to_dict())

        assert transport.is_connected() is False


def test_sse_rejects_oversized_event_and_closes_listener():
    with _http_server("oversized_sse") as server:
        transport = SSETransport(
            _url(server),
            max_event_bytes=128,
            max_queue_messages=4,
            reconnect_interval=0.01,
        )
        transport.connect()

        with pytest.raises(MCPTransportError, match="framing limit"):
            transport.receive_message(timeout=1)
        transport.close()

        assert transport.is_connected() is False
        assert transport._sse_thread is not None
        assert transport._sse_thread.is_alive() is False


def test_sse_notification_queue_has_cumulative_byte_budget():
    with _http_server("large_sse_flood") as server:
        transport = SSETransport(
            _url(server),
            max_event_bytes=100000,
            max_queue_messages=10,
            max_queue_bytes=100000,
        )
        transport.connect()

        deadline = time.monotonic() + 1
        while transport._failure is None and time.monotonic() < deadline:
            time.sleep(0.005)
        with pytest.raises(MCPTransportError, match="queue exceeded"):
            transport.receive_message(timeout=1)
        transport.close()

        assert transport._queued_bytes == 0
        assert transport.is_connected() is False


def test_http_never_retries_state_changing_tool_call(monkeypatch):
    with _http_server("normal") as server:
        transport = HTTPTransport(_url(server), max_retries=3, retry_backoff=0)
        transport.connect()
        attempts = 0

        def fail_then_succeed(message, timeout=None):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise MCPTransportError("transient failure")
            return json.dumps(
                {"jsonrpc": "2.0", "id": message["id"], "result": {"ok": True}}
            )

        monkeypatch.setattr(transport, "_send_http_request", fail_then_succeed)

        request = MCPProtocol.call_tool("write", {"value": "once"})
        with pytest.raises(MCPTransportError, match="1 attempts"):
            transport.send_and_receive(request.to_dict())

        assert attempts == 1


def test_http_notification_send_is_never_retried(monkeypatch):
    with _http_server("normal") as server:
        transport = HTTPTransport(_url(server), max_retries=3, retry_backoff=0)
        transport.connect()
        attempts = 0

        def fail_then_succeed(message, timeout=None):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise MCPTransportError("transient failure")
            return "{}"

        monkeypatch.setattr(transport, "_send_http_request", fail_then_succeed)

        with pytest.raises(MCPTransportError, match="transient failure"):
            transport.send_message(
                {"jsonrpc": "2.0", "method": "notifications/initialized"}
            )

        assert attempts == 1


def test_sse_malformed_json_fails_closed_without_reconnect_loop():
    with _http_server("malformed_sse") as server:
        transport = SSETransport(_url(server), reconnect_interval=0.01)
        transport.connect()

        with pytest.raises(MCPTransportError, match="JSONDecodeError"):
            transport.receive_message(timeout=1)
        transport.close()

        assert transport.is_connected() is False
        assert transport._sse_thread is not None
        assert transport._sse_thread.is_alive() is False


def test_sse_pathologically_nested_json_fails_closed():
    with _http_server("nested_sse") as server:
        transport = SSETransport(_url(server), reconnect_interval=0.01)
        transport.connect()

        with pytest.raises(MCPTransportError, match="RecursionError"):
            transport.receive_message(timeout=1)
        transport.close()

        assert transport.is_connected() is False


def test_sse_normal_eof_uses_cancellable_reconnect_backoff():
    with _http_server("normal") as server:
        transport = SSETransport(_url(server), reconnect_interval=5)
        transport.connect()
        assert transport.receive_message(timeout=1)["method"] == "notice"

        deadline = time.monotonic() + 1
        while transport._active_response is not None and time.monotonic() < deadline:
            time.sleep(0.005)
        time.sleep(0.05)

        assert server.event_attempts == 1
        started = time.monotonic()
        transport.close()
        assert time.monotonic() - started < 0.5
        assert transport._sse_thread is not None
        assert transport._sse_thread.is_alive() is False


def test_sse_accepts_standard_crlf_event_framing():
    with _http_server("crlf_sse") as server:
        transport = SSETransport(_url(server), reconnect_interval=5)
        transport.connect()
        try:
            assert transport.receive_message(timeout=1)["method"] == "crlf-notice"
        finally:
            transport.close()


def test_sse_authentication_failure_is_terminal_during_connect():
    with _http_server("auth_rejected") as server:
        transport = SSETransport(_url(server), timeout=0.5, reconnect_interval=0.01)
        started = time.monotonic()
        with pytest.raises(MCPAuthenticationError):
            transport.connect()
        assert time.monotonic() - started < 0.4
        assert server.event_attempts == 1
        assert transport.is_connected() is False


def test_validated_remote_open_uses_one_dns_snapshot(monkeypatch):
    original = security_module.socket.getaddrinfo
    resolutions = []

    def counted_getaddrinfo(host, port, *args, **kwargs):
        resolutions.append((host, port))
        return original(host, port, *args, **kwargs)

    monkeypatch.setattr(security_module.socket, "getaddrinfo", counted_getaddrinfo)
    with _http_server("normal") as server:
        request = urllib.request.Request(_url(server).replace("/mcp", "/health"))
        with security_module.open_validated_url(request, timeout=1) as response:
            assert response.status == 200

    # The validated sockaddr is handed directly to socket.connect; urllib is
    # never allowed to resolve the original hostname a second time.
    assert resolutions == [server.server_address[:2]]


def test_pinned_https_handler_preserves_tls_hostname_context(monkeypatch):
    handler = security_module._PinnedHTTPSHandler([])

    def instantiate(factory, request):
        del request
        return factory("example.com", timeout=1)

    monkeypatch.setattr(handler, "do_open", instantiate)
    connection = handler.https_open(urllib.request.Request("https://example.com/mcp"))

    assert connection.host == "example.com"
    assert connection._context.check_hostname is True


@pytest.mark.parametrize(
    "reconnect_interval", [0, -1, float("nan"), float("inf"), True]
)
def test_sse_rejects_invalid_reconnect_interval(reconnect_interval):
    with _http_server("normal") as server:
        with pytest.raises(ValueError, match="positive finite"):
            SSETransport(_url(server), reconnect_interval=reconnect_interval)


@pytest.mark.parametrize(
    ("response_data", "error_type"),
    [
        ("{not-json", "JSONDecodeError"),
        (("[" * 10000) + ("0") + ("]" * 10000), "RecursionError"),
    ],
)
def test_http_malformed_or_pathologically_nested_json_fails_closed(
    monkeypatch, response_data, error_type
):
    with _http_server("normal") as server:
        transport = HTTPTransport(_url(server))
        transport.connect()
        monkeypatch.setattr(
            transport,
            "_send_http_request",
            lambda message, timeout=None: response_data,
        )

        with pytest.raises(MCPTransportError, match=error_type):
            transport.send_and_receive(MCPProtocol.list_tools().to_dict())

        assert transport.is_connected() is False
