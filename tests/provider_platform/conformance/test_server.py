from __future__ import annotations

import json
import socket
import threading
import time
from typing import Any

import httpx
import pytest

from .server import (
    CHAT_PATH,
    MODELS_PATH,
    OVERSIZED_RESPONSE_BYTES,
    OVERSIZED_SSE_LINE_BYTES,
    SCENARIOS,
    SECRET_CANARY,
    STATUS_SCENARIOS,
    OpenAIConformanceServer,
    iter_sse_data,
)


def _request(method: str, url: str, **kwargs: Any) -> httpx.Response:
    with httpx.Client(trust_env=False) as client:
        return client.request(method, url, **kwargs)


def _post_json(server: OpenAIConformanceServer) -> httpx.Response:
    return _request("POST", f"{server.base_url}{CHAT_PATH}", json={})


def _post_exact(
    client: httpx.Client, server: OpenAIConformanceServer
) -> httpx.Response:
    return client.post(
        f"{server.base_url}{CHAT_PATH}",
        headers={"authorization": "Bearer conformance-secret", "x-exact": "yes"},
        json={
            "model": "opaque:model/id",
            "messages": [{"role": "user", "content": "héllo"}],
        },
    )


def test_server_binds_only_ephemeral_ipv4_loopback_and_closes() -> None:
    server = OpenAIConformanceServer()
    host, port = server._httpd.server_address[:2]
    assert host == "127.0.0.1"
    assert port != 0

    with server:
        assert server.start() is server
        assert _request("GET", f"{server.base_url}{MODELS_PATH}").status_code == 200

    with socket.socket() as connection:
        connection.settimeout(0.1)
        assert connection.connect_ex((host, port)) != 0


def test_records_exact_method_path_headers_and_body() -> None:
    with OpenAIConformanceServer() as server, httpx.Client(trust_env=False) as client:
        response = _post_exact(client, server)

    assert response.status_code == 200
    request = server.last_request
    assert request is not None
    assert request.method == "POST"
    assert request.path == CHAT_PATH
    assert request.header("Authorization") == "Bearer conformance-secret"
    assert request.header("X-Exact") == "yes"
    assert request.body == (
        b'{"model":"opaque:model/id","messages":[{"role":"user",'
        b'"content":"h\xc3\xa9llo"}]}'
    )
    assert request.json()["model"] == "opaque:model/id"


def test_model_discovery_is_deterministic_and_recorded() -> None:
    with OpenAIConformanceServer() as server:
        response = _request("GET", f"{server.base_url}{MODELS_PATH}")

    assert response.json() == {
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
    }
    assert server.last_request is not None
    assert server.last_request.method == "GET"
    assert server.last_request.body == b""


@pytest.mark.parametrize("scenario", ["chat_text", "usage_absent", "tools_zero"])
def test_text_and_usage_absent_scenarios(scenario: str) -> None:
    with OpenAIConformanceServer(default_scenario=scenario) as server:
        response = _post_json(server)

    body = response.json()
    assert body["choices"][0]["message"]["content"] == "hello world"
    assert "usage" not in body
    assert body["choices"][0]["finish_reason"] == "stop"


def test_usage_present_scenario() -> None:
    with OpenAIConformanceServer(default_scenario="usage_present") as server:
        response = _post_json(server)

    assert response.json()["usage"] == {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
        "prompt_tokens_details": {"cached_tokens": 3},
    }


def test_usage_partial_scenario() -> None:
    with OpenAIConformanceServer(default_scenario="usage_partial") as server:
        response = _post_json(server)

    assert response.json()["usage"] == {"total_tokens": 18}


@pytest.mark.parametrize(
    ("scenario", "expected_count", "parallel"),
    [
        ("tools_one", 1, False),
        ("tools_multiple", 2, False),
        ("tools_parallel", 2, True),
    ],
)
def test_tool_scenarios(scenario: str, expected_count: int, parallel: bool) -> None:
    with OpenAIConformanceServer(default_scenario=scenario) as server:
        body = _post_json(server).json()

    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert len(choice["message"]["tool_calls"]) == expected_count
    assert choice.get("parallel_tool_calls", False) is parallel
    assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {
        "city": "Zürich"
    }


@pytest.mark.parametrize("scenario", ["structured_response", "structured_refusal"])
def test_structured_response_and_refusal(scenario: str) -> None:
    with OpenAIConformanceServer(default_scenario=scenario) as server:
        message = _post_json(server).json()["choices"][0]["message"]

    if scenario == "structured_response":
        assert json.loads(message["content"]) == {"answer": "yes", "score": 1}
    else:
        assert message == {
            "role": "assistant",
            "content": None,
            "refusal": "I cannot provide that response.",
        }


@pytest.mark.parametrize("scenario", ["stream_chunks", "stream_delay"])
def test_stream_chunks_and_done(scenario: str) -> None:
    with OpenAIConformanceServer(
        default_scenario=scenario, delay_seconds=0.01
    ) as server:
        response = _post_json(server)

    data = list(iter_sse_data(response.content))
    assert data[-1] == b"[DONE]"
    chunks = [json.loads(item) for item in data[:-1]]
    assert [item["choices"][0]["delta"]["content"] for item in chunks] == [
        "hello ",
        "world",
    ]


def test_stream_usage_trailer() -> None:
    with OpenAIConformanceServer(default_scenario="stream_usage_trailer") as server:
        response = _post_json(server)

    data = list(iter_sse_data(response.content))
    trailer = json.loads(data[-2])
    assert trailer["choices"] == []
    assert trailer["usage"]["total_tokens"] == 13
    assert data[-1] == b"[DONE]"


@pytest.mark.parametrize(
    ("scenario", "expected_indexes"),
    [("stream_tools_one", [0, 0, 0]), ("stream_tools_parallel", [0, 1, 0, 1])],
)
def test_streaming_tool_call_deltas(scenario: str, expected_indexes: list[int]) -> None:
    with OpenAIConformanceServer(default_scenario=scenario) as server:
        response = _post_json(server)

    data = list(iter_sse_data(response.content))
    assert data[-1] == b"[DONE]"
    chunks = [json.loads(item) for item in data[:-1]]
    tool_deltas = [item["choices"][0]["delta"]["tool_calls"][0] for item in chunks]
    assert [delta["index"] for delta in tool_deltas] == expected_indexes
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert tool_deltas[0]["id"] == "call_weather"
    if scenario == "stream_tools_parallel":
        assert tool_deltas[1]["id"] == "call_time"


def test_oversized_sse_line_scenario() -> None:
    with OpenAIConformanceServer(default_scenario="stream_oversized_line") as server:
        response = _post_json(server)

    data = list(iter_sse_data(response.content))
    assert len(data) == 1
    assert len(data[0]) == OVERSIZED_SSE_LINE_BYTES


def test_stream_malformed_and_early_close_are_distinct() -> None:
    with OpenAIConformanceServer(default_scenario="stream_malformed") as server:
        malformed = _post_json(server).content
        server.set_scenario("stream_early_close")
        early = _post_json(server).content

    malformed_data = list(iter_sse_data(malformed))
    assert b"{not-json}" in malformed_data
    assert malformed_data[-1] == b"[DONE]"
    early_data = list(iter_sse_data(early))
    assert len(early_data) == 1
    assert early_data[-1] != b"[DONE]"


@pytest.mark.parametrize(
    ("scenario", "expected_status", "expected_type"),
    [
        (scenario, status, error_type)
        for scenario, (status, error_type, _message) in STATUS_SCENARIOS.items()
    ],
)
def test_status_error_scenarios(
    scenario: str, expected_status: int, expected_type: str
) -> None:
    with OpenAIConformanceServer(default_scenario=scenario) as server:
        response = _post_json(server)

    assert response.status_code == expected_status
    assert response.json()["error"]["type"] == expected_type
    assert response.json()["error"]["status"] == expected_status
    assert response.headers.get("retry-after") == (
        "2" if expected_status == 429 else None
    )
    assert response.headers["x-request-id"] == f"req-conformance-{expected_status}"
    if expected_status == 429:
        assert response.headers["x-ratelimit-remaining-requests"] == "0"
        assert response.headers["x-ratelimit-reset-requests"] == "2s"


def test_schema_rejection_is_distinct_from_generic_422() -> None:
    with OpenAIConformanceServer(default_scenario="schema_rejection") as server:
        response = _post_json(server)

    assert response.status_code == 422
    assert response.headers["x-request-id"] == "req-conformance-schema"
    assert response.json()["error"] == {
        "message": "The response_format schema is invalid.",
        "type": "invalid_request_error",
        "param": "response_format.json_schema.schema",
        "code": "invalid_json_schema",
        "status": 422,
    }


def test_secret_canary_error_is_fixed_and_never_reads_environment() -> None:
    with OpenAIConformanceServer(default_scenario="secret_canary_error") as server:
        response = _post_json(server)

    assert response.status_code == 500
    assert SECRET_CANARY in response.json()["error"]["message"]
    assert response.headers["x-request-id"] == "req-conformance-secret"


@pytest.mark.parametrize(
    ("scenario", "status", "content_type"),
    [
        ("html_error", 502, "text/html; charset=utf-8"),
        ("invalid_json", 200, "application/json"),
        ("empty", 200, "application/json"),
        ("oversized", 200, "application/octet-stream"),
    ],
)
def test_nonstandard_response_scenarios(
    scenario: str, status: int, content_type: str
) -> None:
    with OpenAIConformanceServer(default_scenario=scenario) as server:
        response = _post_json(server)

    assert response.status_code == status
    assert response.headers["content-type"] == content_type
    if scenario == "invalid_json":
        with pytest.raises(json.JSONDecodeError):
            response.json()
    elif scenario == "empty":
        assert response.content == b""
    elif scenario == "oversized":
        assert len(response.content) == OVERSIZED_RESPONSE_BYTES
    else:
        assert response.text.startswith("<!doctype html>")


def test_scenario_validation_clear_and_wait_helpers() -> None:
    server = OpenAIConformanceServer()
    with pytest.raises(ValueError, match="Unknown conformance scenario"):
        server.set_scenario("not-a-scenario")
    with pytest.raises(ValueError, match="count must not be negative"):
        server.wait_for_requests(-1)

    with server:
        requester = threading.Thread(
            target=lambda: _request("GET", f"{server.base_url}{MODELS_PATH}"),
            daemon=True,
        )
        requester.start()
        requests = server.wait_for_requests(1)
        requester.join(timeout=1)

    assert len(requests) == 1
    server.clear_requests()
    assert server.requests == ()
    assert server.wait_for_requests(1, timeout=0.01) == ()
    assert SCENARIOS == server.scenarios


def test_unknown_endpoints_are_recorded_and_deterministic() -> None:
    with OpenAIConformanceServer() as server:
        get_response = _request("GET", f"{server.base_url}/unknown")
        post_response = _request("POST", f"{server.base_url}/unknown", content=b"exact")

    assert get_response.status_code == post_response.status_code == 404
    assert [request.path for request in server.requests] == ["/unknown", "/unknown"]
    assert server.requests[-1].body == b"exact"


def test_delay_occurs_between_sse_chunks() -> None:
    delay = 0.04
    with OpenAIConformanceServer(
        default_scenario="stream_delay", delay_seconds=delay
    ) as server:
        started = time.monotonic()
        response = _post_json(server)
        elapsed = time.monotonic() - started

    assert response.content.endswith(b"data: [DONE]\n\n")
    assert elapsed >= delay
