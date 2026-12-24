"""A deterministic, loopback-only OpenAI-compatible conformance server.

The server is test infrastructure, not a mock provider implementation.  It
records the exact wire request and serves deliberately small, fixed responses
for success, streaming, tool, structured-output, and failure cases.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from typing_extensions import Self

CHAT_PATH = "/v1/chat/completions"
MODELS_PATH = "/v1/models"
OVERSIZED_RESPONSE_BYTES = 2 * 1024 * 1024
OVERSIZED_SSE_LINE_BYTES = 128 * 1024
SECRET_CANARY = "sk-conformance-canary-0123456789"

STATUS_SCENARIOS = {
    "status_400": (400, "invalid_request_error", "The request was invalid."),
    "status_401": (401, "authentication_error", "Authentication failed."),
    "status_403": (403, "permission_error", "Permission denied."),
    "status_404": (404, "model_not_found", "The model was not found."),
    "status_408": (408, "timeout", "The provider timed out."),
    "status_409": (409, "conflict_error", "The request conflicted."),
    "status_422": (422, "invalid_request_error", "The request was rejected."),
    "status_429": (429, "rate_limit_error", "The rate limit was exceeded."),
    "status_500": (500, "server_error", "The provider failed."),
    "status_502": (502, "server_error", "The upstream provider failed."),
    "status_503": (503, "server_error", "The provider is unavailable."),
}

SCENARIOS = frozenset(
    {
        "chat_text",
        "perplexity_search",
        "usage_absent",
        "usage_partial",
        "usage_present",
        "tools_zero",
        "tools_one",
        "tools_multiple",
        "tools_parallel",
        "structured_response",
        "structured_refusal",
        "schema_rejection",
        "stream_chunks",
        "stream_tools_one",
        "stream_tools_parallel",
        "stream_usage_trailer",
        "stream_malformed",
        "stream_early_close",
        "stream_delay",
        "stream_oversized_line",
        "secret_canary_error",
        "html_error",
        "invalid_json",
        "empty",
        "oversized",
        *STATUS_SCENARIOS,
    }
)


@dataclass(frozen=True)
class RecordedRequest:
    """The unmodified request details observed by the local server."""

    method: str
    path: str
    headers: tuple[tuple[str, str], ...]
    body: bytes

    def header(self, name: str) -> str | None:
        """Return the first header value using HTTP case-insensitive matching."""

        expected = name.casefold()
        return next(
            (value for key, value in self.headers if key.casefold() == expected), None
        )

    def json(self) -> Any:
        """Decode the recorded body as JSON without changing the stored bytes."""

        return json.loads(self.body)


class _ConformanceHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    owner: OpenAIConformanceServer


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "LLMSwapConformance/1"
    sys_version = ""

    @property
    def owner(self) -> OpenAIConformanceServer:
        return self.server.owner  # type: ignore[attr-defined,no-any-return]

    def log_message(self, format: str, *args: object) -> None:
        del format, args

    def do_GET(self) -> None:
        request = self._record_request()
        if request.path == MODELS_PATH:
            self._write_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": "conformance/chat-model",
                            "object": "model",
                            "created": 1_700_000_000,
                            "owned_by": "llmswap-conformance",
                        },
                        {
                            "id": "opaque:model/id",
                            "object": "model",
                            "created": 1_700_000_001,
                            "owned_by": "llmswap-conformance",
                        },
                    ],
                },
            )
            return
        self._write_json(404, _error("model_not_found", "Unknown test endpoint."))

    def do_POST(self) -> None:
        request = self._record_request()
        if request.path != CHAT_PATH:
            self._write_json(
                404, _error("invalid_request_error", "Unknown test endpoint.")
            )
            return

        scenario = self.owner.scenario
        if scenario in STATUS_SCENARIOS:
            status, error_type, message = STATUS_SCENARIOS[scenario]
            headers = {"x-request-id": f"req-conformance-{status}"}
            if status == 429:
                headers.update(
                    {
                        "retry-after": "2",
                        "x-ratelimit-limit-requests": "100",
                        "x-ratelimit-remaining-requests": "0",
                        "x-ratelimit-reset-requests": "2s",
                    }
                )
            self._write_json(
                status,
                _error(error_type, message, status=status),
                headers=headers,
            )
        elif scenario == "schema_rejection":
            self._write_json(
                422,
                {
                    "error": {
                        "message": "The response_format schema is invalid.",
                        "type": "invalid_request_error",
                        "param": "response_format.json_schema.schema",
                        "code": "invalid_json_schema",
                        "status": 422,
                    }
                },
                headers={"x-request-id": "req-conformance-schema"},
            )
        elif scenario == "secret_canary_error":
            self._write_json(
                500,
                _error(
                    "server_error",
                    f"Upstream rejected Authorization: Bearer {SECRET_CANARY}",
                    status=500,
                ),
                headers={"x-request-id": "req-conformance-secret"},
            )
        elif scenario == "html_error":
            self._write_bytes(
                502,
                b"<!doctype html><title>Bad Gateway</title>",
                "text/html; charset=utf-8",
            )
        elif scenario == "invalid_json":
            self._write_bytes(200, b'{"choices":[', "application/json")
        elif scenario == "empty":
            self._write_bytes(200, b"", "application/json")
        elif scenario == "oversized":
            self._write_bytes(
                200, b"x" * OVERSIZED_RESPONSE_BYTES, "application/octet-stream"
            )
        elif scenario.startswith("stream_"):
            self._write_stream(scenario)
        else:
            self._write_json(200, _chat_response(scenario))

    def _record_request(self) -> RecordedRequest:
        raw_length = self.headers.get("content-length", "0")
        try:
            length = max(0, int(raw_length))
        except ValueError:
            length = 0
        body = self.rfile.read(length) if length else b""
        request = RecordedRequest(
            method=self.command,
            path=self.path,
            headers=tuple(self.headers.raw_items()),
            body=body,
        )
        self.owner._record(request)
        return request

    def _write_json(
        self,
        status: int,
        value: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self._write_bytes(
            status,
            json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(),
            "application/json",
            headers=headers,
        )

    def _write_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(body)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if body:
            try:
                self.wfile.write(body)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _write_stream(self, scenario: str) -> None:
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("connection", "close")
        self.end_headers()

        if scenario == "stream_early_close":
            events = [_stream_chunk(content="partial", finish_reason=None)]
        elif scenario == "stream_tools_one":
            events = [
                _stream_tool_chunk(
                    index=0,
                    call_id="call_weather",
                    name="get_weather",
                    arguments="",
                ),
                _stream_tool_chunk(index=0, arguments='{"city":'),
                _stream_tool_chunk(
                    index=0, arguments='"Zürich"}', finish_reason="tool_calls"
                ),
                b"data: [DONE]\n\n",
            ]
        elif scenario == "stream_tools_parallel":
            events = [
                _stream_tool_chunk(
                    index=0,
                    call_id="call_weather",
                    name="get_weather",
                    arguments="",
                ),
                _stream_tool_chunk(
                    index=1,
                    call_id="call_time",
                    name="get_time",
                    arguments="",
                ),
                _stream_tool_chunk(index=0, arguments='{"city":"Zürich"}'),
                _stream_tool_chunk(
                    index=1, arguments='{"zone":"UTC"}', finish_reason="tool_calls"
                ),
                b"data: [DONE]\n\n",
            ]
        elif scenario == "stream_malformed":
            events = [
                _stream_chunk(content="valid", finish_reason=None),
                b"data: {not-json}\n\n",
                b"data: [DONE]\n\n",
            ]
        elif scenario == "stream_oversized_line":
            events = [b"data: " + (b"x" * OVERSIZED_SSE_LINE_BYTES) + b"\n\n"]
        elif scenario == "stream_usage_trailer":
            events = [
                _stream_chunk(content="hello ", finish_reason=None),
                _stream_chunk(content="world", finish_reason="stop"),
                _stream_chunk(content=None, finish_reason=None, usage=True),
                b"data: [DONE]\n\n",
            ]
        else:
            events = [
                _stream_chunk(content="hello ", finish_reason=None),
                _stream_chunk(content="world", finish_reason="stop"),
                b"data: [DONE]\n\n",
            ]

        for index, event in enumerate(events):
            try:
                self.wfile.write(event)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                break
            if scenario == "stream_delay" and index == 0:
                time.sleep(self.owner.delay_seconds)
        self.close_connection = True


def _error(error_type: str, message: str, *, status: int | None = None) -> dict:
    error: dict[str, Any] = {
        "message": message,
        "type": error_type,
        "param": None,
        "code": error_type,
    }
    if status is not None:
        error["status"] = status
    return {"error": error}


def _base_choice(message: Mapping[str, Any], finish_reason: str) -> dict:
    return {
        "index": 0,
        "message": dict(message),
        "logprobs": None,
        "finish_reason": finish_reason,
    }


def _tool_call(call_id: str, name: str, arguments: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _chat_response(scenario: str) -> dict:
    message: dict[str, Any] = {"role": "assistant", "content": "hello world"}
    finish_reason = "stop"
    response: dict[str, Any] = {
        "id": "chatcmpl-conformance",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": "conformance/chat-model",
        "system_fingerprint": "fp_conformance",
    }

    if scenario in {"tools_one", "tools_multiple", "tools_parallel"}:
        calls = [_tool_call("call_weather", "get_weather", '{"city":"Zürich"}')]
        if scenario in {"tools_multiple", "tools_parallel"}:
            calls.append(_tool_call("call_time", "get_time", '{"zone":"UTC"}'))
        message = {"role": "assistant", "content": None, "tool_calls": calls}
        finish_reason = "tool_calls"
    elif scenario == "structured_response":
        message["content"] = '{"answer":"yes","score":1}'
    elif scenario == "perplexity_search":
        response["citations"] = ["https://example.test/source"]
        response["search_results"] = [
            {"title": "Source", "url": "https://example.test/source"}
        ]
        response["usage"] = {
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "total_tokens": 18,
        }
    elif scenario == "structured_refusal":
        message = {
            "role": "assistant",
            "content": None,
            "refusal": "I cannot provide that response.",
        }

    choice = _base_choice(message, finish_reason)
    if scenario == "tools_parallel":
        choice["parallel_tool_calls"] = True
    response["choices"] = [choice]
    if scenario == "usage_present":
        response["usage"] = {
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "total_tokens": 18,
            "prompt_tokens_details": {"cached_tokens": 3},
        }
    elif scenario == "usage_partial":
        response["usage"] = {"total_tokens": 18}
    return response


def _stream_chunk(
    *, content: str | None, finish_reason: str | None, usage: bool = False
) -> bytes:
    choice = {
        "index": 0,
        "delta": {} if content is None else {"content": content},
        "logprobs": None,
        "finish_reason": finish_reason,
    }
    value: dict[str, Any] = {
        "id": "chatcmpl-conformance-stream",
        "object": "chat.completion.chunk",
        "created": 1_700_000_000,
        "model": "conformance/chat-model",
        "choices": [] if usage else [choice],
    }
    if usage:
        value["usage"] = {
            "prompt_tokens": 11,
            "completion_tokens": 2,
            "total_tokens": 13,
        }
    payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return f"data: {payload}\n\n".encode()


def _stream_tool_chunk(
    *,
    index: int,
    arguments: str,
    call_id: str | None = None,
    name: str | None = None,
    finish_reason: str | None = None,
) -> bytes:
    function: dict[str, Any] = {"arguments": arguments}
    if name is not None:
        function["name"] = name
    tool_call: dict[str, Any] = {"index": index, "function": function}
    if call_id is not None:
        tool_call.update({"id": call_id, "type": "function"})
    value = {
        "id": "chatcmpl-conformance-tools",
        "object": "chat.completion.chunk",
        "created": 1_700_000_000,
        "model": "conformance/chat-model",
        "choices": [
            {
                "index": 0,
                "delta": {"tool_calls": [tool_call]},
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
    }
    payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return f"data: {payload}\n\n".encode()


class OpenAIConformanceServer:
    """Thread-safe lifecycle wrapper around the deterministic HTTP server."""

    scenarios = SCENARIOS

    def __init__(
        self, *, default_scenario: str = "chat_text", delay_seconds: float = 0.1
    ) -> None:
        if delay_seconds < 0:
            raise ValueError("delay_seconds must not be negative")
        self.delay_seconds = delay_seconds
        self._lock = threading.RLock()
        self._request_available = threading.Condition(self._lock)
        self._requests: list[RecordedRequest] = []
        self._scenario = "chat_text"
        self.set_scenario(default_scenario)
        self._httpd = _ConformanceHTTPServer(("127.0.0.1", 0), _Handler)
        self._httpd.owner = self
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        if not isinstance(host, str) or not isinstance(port, int):
            raise TypeError("Conformance server has an unexpected socket address")
        return f"http://{host}:{port}"

    @property
    def scenario(self) -> str:
        with self._lock:
            return self._scenario

    @property
    def requests(self) -> tuple[RecordedRequest, ...]:
        with self._lock:
            return tuple(self._requests)

    @property
    def last_request(self) -> RecordedRequest | None:
        requests = self.requests
        return requests[-1] if requests else None

    def set_scenario(self, scenario: str) -> None:
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown conformance scenario: {scenario}")
        with self._lock:
            self._scenario = scenario

    def clear_requests(self) -> None:
        with self._request_available:
            self._requests.clear()

    def wait_for_requests(
        self, count: int, *, timeout: float = 1.0
    ) -> tuple[RecordedRequest, ...]:
        if count < 0:
            raise ValueError("count must not be negative")
        deadline = time.monotonic() + timeout
        with self._request_available:
            while len(self._requests) < count:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._request_available.wait(remaining)
            return tuple(self._requests)

    def start(self) -> Self:
        with self._lock:
            if self._thread is not None:
                return self
            thread = threading.Thread(
                target=self._httpd.serve_forever,
                kwargs={"poll_interval": 0.01},
                name="llmswap-openai-conformance",
                daemon=True,
            )
            self._thread = thread
            thread.start()
        return self

    def close(self) -> None:
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None:
            self._httpd.shutdown()
            thread.join(timeout=2)
        self._httpd.server_close()

    def _record(self, request: RecordedRequest) -> None:
        with self._request_available:
            self._requests.append(request)
            self._request_available.notify_all()

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *args: object) -> None:
        self.close()


def iter_sse_data(content: bytes) -> Iterable[bytes]:
    """Yield data payloads from the server's deliberately simple SSE frames."""

    for frame in content.split(b"\n\n"):
        if frame.startswith(b"data: "):
            yield frame[6:]
