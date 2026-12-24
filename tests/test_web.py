"""Deterministic tests for the bounded, local LLMSwap Arena."""

from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

pytest.importorskip("flask")

from llmswap.response import LLMResponse
from llmswap.web import comparison as comparison_module
from llmswap.web.app import create_app, stream_comparison
from llmswap.web.comparison import (
    MAX_ARENA_MODELS,
    MAX_ARENA_PROMPT_CHARS,
    ArenaCapacityError,
    compare_models,
    compare_models_streaming,
    detect_winner,
)


@pytest.fixture
def app():
    return create_app(testing=True)


@pytest.fixture
def client(app):
    return app.test_client()


@dataclass
class FakeClient:
    provider: str
    model: str
    barrier: threading.Barrier | None = None
    fail: bool = False
    closed: int = 0

    def query(self, prompt):
        if self.barrier:
            self.barrier.wait(timeout=2)
        if self.fail:
            raise RuntimeError("provider failed")
        return LLMResponse(
            content=f"{self.provider}/{self.model}: {prompt}",
            provider=self.provider,
            model=self.model,
            usage={"prompt_tokens": -20, "completion_tokens": 8, "total_tokens": -12},
        )

    def close(self):
        self.closed += 1


def test_health_and_security_headers(client):
    response = client.get("/")
    assert response.status_code == 200
    csp = response.headers["Content-Security-Policy"]
    nonce = re.search(r"script-src 'self' 'nonce-([^']+)'", csp).group(1)
    html = response.get_data(as_text=True)
    assert f'<script nonce="{nonce}">' in html
    assert f'<style nonce="{nonce}">' in html
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "no-referrer"
    assert "Access-Control-Allow-Origin" not in response.headers
    assert client.get("/health").get_json() == {"status": "ok"}


def test_arena_rejects_host_rebinding_cross_origin_and_uses_single_use_bootstrap():
    secured_app = create_app(
        testing=True, access_token="test-token", bootstrap_code="one-time-code"
    )
    secured = secured_app.test_client()
    assert (
        secured.get("/health", headers={"Host": "attacker.example"}).status_code == 403
    )
    # LOW-01: userinfo Host spoofing rejected
    assert (
        secured.get("/health", headers={"Host": "evil.com@127.0.0.1:5005"}).status_code
        == 403
    )
    # API endpoints reject unauthenticated calls and never set RFC 6265 cookies
    assert secured.get("/api/models").status_code == 401
    assert (
        secured.post(
            "/api/auth/exchange",
            json={"bootstrap": "one-time-code"},
            headers={"Origin": "https://attacker.example"},
        ).status_code
        == 403
    )

    # HIGH-05: single-use bootstrap exchanges cleanly for bearer token with zero cookies
    exchange = secured.post("/api/auth/exchange", json={"bootstrap": "one-time-code"})
    assert exchange.status_code == 200
    assert "Set-Cookie" not in exchange.headers
    assert exchange.get_json() == {"token": "test-token"}

    # Reusing the same bootstrap code is rejected
    replay = secured.post("/api/auth/exchange", json={"bootstrap": "one-time-code"})
    assert replay.status_code == 401

    # Header bearer token unlocks API
    assert (
        secured.get(
            "/api/models", headers={"X-LLMSwap-Arena-Token": "test-token"}
        ).status_code
        == 200
    )


def test_arena_header_token_supports_non_browser_clients():
    secured = create_app(testing=True, access_token="test-token").test_client()
    response = secured.get(
        "/api/models", headers={"X-LLMSwap-Arena-Token": "test-token"}
    )
    assert response.status_code == 200


def test_frontend_is_self_contained_and_renders_untrusted_text_safely(client):
    html = client.get("/").get_data(as_text=True)
    assert "https://" not in html
    assert "http://" not in html
    assert "innerHTML" not in html
    assert "insertAdjacentHTML" not in html
    assert "marked.parse" not in html
    assert "textContent = result.error || result.response" in html
    assert "Create Best Answer" in html
    assert "Allow answers to cross providers" in html
    assert "Save comparison" in html
    assert 'name="viewport"' in html


@pytest.mark.parametrize(
    ("kwargs", "status"),
    [
        ({"data": "not-json", "content_type": "text/plain"}, 400),
        ({"data": "[1,2]", "content_type": "application/json"}, 400),
        ({"data": "{", "content_type": "application/json"}, 400),
        ({"json": {}}, 400),
        ({"json": {"prompt": "question"}}, 400),
        ({"json": {"prompt": "question", "models": "gpt-5.6"}}, 400),
        ({"json": {"prompt": "question", "models": [1]}}, 400),
        ({"json": {"prompt": "question", "models": ["gpt-5.6"] * 2}}, 400),
        (
            {
                "json": {
                    "prompt": "question",
                    "models": [
                        f"model-{index}" for index in range(MAX_ARENA_MODELS + 1)
                    ],
                }
            },
            400,
        ),
        (
            {
                "json": {
                    "prompt": "x" * (MAX_ARENA_PROMPT_CHARS + 1),
                    "models": ["gpt-5.6"],
                }
            },
            400,
        ),
    ],
)
def test_compare_rejects_malformed_or_unbounded_input(client, kwargs, status):
    assert client.post("/compare", **kwargs).status_code == status


def test_compare_rejects_oversized_body(client):
    response = client.post(
        "/compare",
        data=b"x" * (1024 * 1024 + 1),
        content_type="application/json",
    )
    assert response.status_code == 413
    assert "exceeds" in response.get_json()["error"]


def test_compare_route_preserves_hostile_provider_output_as_json_text(
    client, monkeypatch
):
    hostile = '<img src=x onerror="alert(1)"><script>alert(2)</script>'
    monkeypatch.setattr(
        "llmswap.web.app.compare_models",
        lambda prompt, models, **_kwargs: [
            {
                "target": models[0],
                "provider": "openai",
                "model": "gpt-5.6",
                "response": hostile,
                "time": 0.1,
                "tokens": 1,
                "cost": 0,
            }
        ],
    )
    response = client.post(
        "/compare", json={"prompt": "question", "models": ["openai:gpt-5.6"]}
    )
    assert response.status_code == 200
    assert response.get_json()["results"][0]["response"] == hostile
    assert response.mimetype == "application/json"


def test_each_worker_has_an_immutable_isolated_client_and_all_close():
    targets = [
        "openai:gpt-5.6",
        "anthropic:claude-sonnet-5",
        "gemini:gemini-3.6-flash",
    ]
    barrier = threading.Barrier(len(targets))
    created = []
    lock = threading.Lock()

    def factory(*, provider, model):
        instance = FakeClient(provider, model, barrier=barrier)
        with lock:
            created.append(instance)
        return instance

    results = compare_models("race-safe", targets, client_factory=factory)

    assert [item["target"] for item in results] == targets
    assert [item["provider"] for item in results] == ["openai", "anthropic", "gemini"]
    assert all(
        item["response"].startswith(f"{item['provider']}/{item['model']}")
        for item in results
    )
    assert len({id(instance) for instance in created}) == len(targets)
    assert all(instance.closed == 1 for instance in created)


def test_injected_shared_client_is_rejected_for_multi_model_comparison():
    with pytest.raises(ValueError, match="only safe for one model"):
        compare_models(
            "question",
            ["openai:gpt-5.6", "anthropic:claude-sonnet-5"],
            client=FakeClient("openai", "gpt-5.6"),
        )


@pytest.mark.parametrize("streaming", [False, True])
def test_partial_executor_submission_failure_releases_all_reserved_slots(
    monkeypatch, streaming
):
    class FailingExecutor:
        def __init__(self, **_kwargs):
            self.calls = 0

        def submit(self, *_args, **_kwargs):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("thread start failed")
            return Future()

        def shutdown(self, **_kwargs):
            return None

    monkeypatch.setattr(comparison_module, "ThreadPoolExecutor", FailingExecutor)
    call = compare_models_streaming if streaming else compare_models
    with pytest.raises(RuntimeError, match="thread start failed"):
        value = call(
            "question",
            ["openai:first", "openai:second"],
            client_factory=lambda **_kwargs: None,
        )
        if streaming:
            list(value)

    acquired = 0
    while comparison_module._ARENA_WORK_CAPACITY.acquire(blocking=False):
        acquired += 1
    try:
        assert acquired == 16
    finally:
        for _ in range(acquired):
            comparison_module._ARENA_WORK_CAPACITY.release()


def test_owned_client_closes_after_failure():
    clients = []

    def factory(*, provider, model):
        instance = FakeClient(provider, model, fail=True)
        clients.append(instance)
        return instance

    result = compare_models("question", ["openai:gpt-5.6"], client_factory=factory)[0]
    assert "error" in result
    assert clients[0].closed == 1


def test_comparison_deadline_returns_without_waiting_for_blocked_provider():
    release = threading.Event()
    clients = []

    class BlockedClient(FakeClient):
        def query(self, prompt):
            release.wait(timeout=2)
            return super().query(prompt)

    def factory(*, provider, model):
        instance = BlockedClient(provider, model)
        clients.append(instance)
        return instance

    started = time.monotonic()
    result = compare_models(
        "question",
        ["openai:gpt-5.6"],
        client_factory=factory,
        timeout_seconds=0.03,
    )[0]
    elapsed = time.monotonic() - started
    assert elapsed < 0.5
    assert "deadline" in result["error"].lower()
    assert result["cost"] is None
    release.set()
    deadline = time.monotonic() + 1
    while clients and clients[0].closed != 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert clients[0].closed == 1


def test_timed_out_provider_threads_cannot_grow_without_bound():
    release = threading.Event()
    started = threading.Barrier(16)

    class BlockedClient(FakeClient):
        def query(self, prompt):
            started.wait(timeout=2)
            release.wait(timeout=2)
            return super().query(prompt)

    def factory(*, provider, model):
        return BlockedClient(provider, model)

    def exhaust(prefix):
        return compare_models(
            "question",
            [f"openai:{prefix}-{index}" for index in range(8)],
            client_factory=factory,
            timeout_seconds=0.05,
        )

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            exhausted = list(executor.map(exhaust, ("a", "b")))
        assert all(
            "deadline" in item["error"].lower() for rows in exhausted for item in rows
        )
        with pytest.raises(ArenaCapacityError, match="worker capacity"):
            compare_models(
                "question",
                ["openai:after-deadline"],
                client_factory=factory,
                timeout_seconds=0.05,
            )
    finally:
        release.set()
        from llmswap.web import comparison as _comparison

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if getattr(_comparison._ARENA_WORK_CAPACITY, "_value", 0) >= 16:
                break
            time.sleep(0.01)


def test_streaming_is_result_level_bounded_and_closes_clients():
    clients = []

    def factory(*, provider, model):
        instance = FakeClient(provider, model)
        clients.append(instance)
        return instance

    events = list(
        compare_models_streaming(
            "question",
            ["openai:gpt-6-sol", "anthropic:claude-sonnet-5-6"],
            client_factory=factory,
        )
    )
    assert len(events) == 2
    assert all(event["event"] == "result" and event["done"] is True for event in events)
    assert all(event["cost"] >= 0 and event["tokens"] >= 0 for event in events)
    assert all(instance.closed == 1 for instance in clients)


def test_sse_contract_contains_results_rank_and_completion():
    clients = []

    def factory(*, provider, model):
        instance = FakeClient(provider, model)
        clients.append(instance)
        return instance

    payloads = [
        json.loads(chunk.removeprefix("data: ").strip())
        for chunk in stream_comparison(
            "question",
            ["openai:gpt-5.6", "anthropic:claude-sonnet-5"],
            client_factory=factory,
        )
    ]
    assert [item["event"] for item in payloads] == [
        "result",
        "result",
        "operational_rank",
        "complete",
    ]
    assert "not a quality score" in payloads[-2]["data"]["reasoning"]


def test_compare_route_negotiates_sse_without_token_stream_claims(client, monkeypatch):
    def completed_results(prompt, models, client_factory=None, **_kwargs):
        yield {
            "event": "result",
            "done": True,
            "target": models[0],
            "provider": "openai",
            "model": "gpt-5.6",
            "response": "complete answer",
            "time": 0.2,
            "tokens": 4,
            "cost": 0.01,
        }

    monkeypatch.setattr("llmswap.web.app.compare_models_streaming", completed_results)
    response = client.post(
        "/compare",
        json={"prompt": "question", "models": ["openai:gpt-5.6"]},
        headers={"Accept": "text/event-stream"},
    )
    payloads = [
        json.loads(line.removeprefix("data: "))
        for line in response.get_data(as_text=True).splitlines()
        if line.startswith("data: ")
    ]
    assert response.status_code == 200
    assert response.mimetype == "text/event-stream"
    assert response.headers["X-Accel-Buffering"] == "no"
    assert [item["event"] for item in payloads] == [
        "result",
        "operational_rank",
        "complete",
    ]
    assert payloads[0]["done"] is True


def test_detect_winner_does_not_reward_longer_output():
    ranked = detect_winner(
        [
            {"target": "fast", "time": 0.1, "cost": 0.02, "tokens": 1, "response": "x"},
            {
                "target": "long",
                "time": 1.0,
                "cost": 0.01,
                "tokens": 10000,
                "response": "x" * 10000,
            },
        ]
    )
    assert ranked["winner"] == "fast"
    assert ranked["metric"] == "latency_then_estimated_cost"


def test_provider_status_covers_registry_and_gemini_alias(client, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "configured")
    rows = client.get("/api/provider-status").get_json()
    assert len(rows) == 10
    assert {row["provider"] for row in rows} == {
        "anthropic",
        "openai",
        "gemini",
        "cohere",
        "perplexity",
        "watsonx",
        "groq",
        "ollama",
        "xai",
        "sarvam",
    }
    assert (
        next(row for row in rows if row["provider"] == "gemini")["configured"] is True
    )
    assert next(row for row in rows if row["provider"] == "ollama")["local"] is True


def test_workspace_routes_return_empty_after_workspace_removal(client):
    from llmswap.web.workspace_integration import get_workspace, list_workspaces

    assert list_workspaces() == []
    assert get_workspace("nonexistent") is None
    assert client.get("/api/workspaces").get_json() == []
    response = client.post(
        "/api/save-comparison",
        json={"workspace": "missing", "prompt": "again", "results": []},
    )
    assert response.status_code == 404


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_workspace_artifacts_reject_invalid_cost_metrics(value):
    from llmswap.web.workspace_integration import validate_comparison_data

    with pytest.raises(ValueError):
        validate_comparison_data(
            {
                "prompt": "question",
                "results": [{"target": "openai:gpt-5.6", "cost": value}],
            }
        )


def test_best_answer_requires_cross_provider_consent(client):
    response = client.post(
        "/best-answer",
        json={
            "prompt": "Question",
            "candidates": [
                {"target": "openai:gpt-5.6", "response": "First"},
                {"target": "anthropic:claude-sonnet-5", "response": "Second"},
            ],
            "judge": "openai:gpt-5.6",
        },
    )
    assert response.status_code == 403
    assert "consent" in response.get_json()["error"].lower()


def test_best_answer_rejects_non_finite_candidate_metrics(client):
    response = client.post(
        "/best-answer",
        json={
            "prompt": "Question",
            "candidates": [
                {
                    "target": "openai:gpt-5.6",
                    "response": "First",
                    "time": "nan",
                },
                {"target": "openai:gpt-5.6", "response": "Second"},
            ],
            "judge": "openai:gpt-5.6",
        },
    )
    assert response.status_code == 400
    assert "bounded" in response.get_json()["error"]


def test_best_answer_timeout_does_not_close_judge_during_active_query(app, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    instances = []

    class BlockingJudge:
        def __init__(self, **_kwargs):
            self.active = False
            self.concurrent_close = False
            instances.append(self)

        def query(self, _prompt, **_kwargs):
            self.active = True
            entered.set()
            release.wait(timeout=2)
            self.active = False
            return SimpleNamespace(
                content='{"best_answer":"answer"}', usage={"total_tokens": 1}
            )

        def close(self):
            self.concurrent_close = self.active
            closed.set()

    monkeypatch.setattr("llmswap.LLMClient", BlockingJudge)
    app.config["ARENA_REQUEST_TIMEOUT_SECONDS"] = 0.03
    response = app.test_client().post(
        "/best-answer",
        json={
            "prompt": "Question",
            "candidates": [
                {"target": "openai:gpt-5.6", "response": "First"},
                {"target": "openai:gpt-5.6", "response": "Second"},
            ],
            "judge": "openai:gpt-5.6",
        },
    )

    assert entered.is_set()
    assert response.status_code == 504
    assert instances and instances[0].active is True
    assert closed.is_set() is False
    release.set()
    assert closed.wait(timeout=1)
    assert instances[0].concurrent_close is False


def test_arena_blocks_credentials_before_provider_call(client, monkeypatch):
    called = False

    def compare(*args, **kwargs):
        nonlocal called
        called = True
        return []

    monkeypatch.setattr("llmswap.web.app.compare_models", compare)
    response = client.post(
        "/compare",
        json={
            "prompt": "Inspect sk-proj-abcdefghijklmnopqrstuvwxyz123456",
            "models": ["openai:gpt-5.6"],
        },
    )
    assert response.status_code == 422
    assert response.get_json()["blocked"] is True
    assert called is False
    assert "abcdefghijklmnopqrstuvwxyz" not in response.get_data(as_text=True)


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.20", "example.com"])
def test_arena_refuses_non_loopback_bindings(host):
    from llmswap.web.app import start_server

    with pytest.raises(ValueError, match="loopback"):
        start_server(host=host, open_browser=False)


def test_arena_refuses_debug_server():
    from llmswap.web.app import start_server

    with pytest.raises(ValueError, match="debug mode"):
        start_server(debug=True, open_browser=False)


def test_arena_rejects_work_before_unbounded_request_concurrency(client):
    from llmswap.web.comparison import _ARENA_CAPACITY

    assert _ARENA_CAPACITY.acquire(blocking=False)
    assert _ARENA_CAPACITY.acquire(blocking=False)
    try:
        response = client.post(
            "/compare",
            json={"prompt": "hello", "models": ["openai:gpt-5.6"]},
        )
    finally:
        _ARENA_CAPACITY.release()
        _ARENA_CAPACITY.release()

    assert response.status_code == 429
