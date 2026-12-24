"""Verification tests for zero-release model lifecycle, env overrides,
portable reasoning controls, provider_options pass-through, and opt-in discovery.
"""

from __future__ import annotations

import json
import os
import stat
import warnings
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from llmswap import (
    AsyncLLMClient,
    LLMClient,
    LLMSwap,
    RequestOptions,
    check_model_lifecycle,
    normalize_reasoning_effort,
    resolve_model_alias,
    resolve_model_capabilities,
    sync_catalog,
)
from llmswap.capabilities import (
    build_anthropic_kwargs,
    build_cohere_kwargs,
    build_gemini_config_kwargs,
    build_ollama_payload_options,
    build_openai_kwargs,
    resolve_env_reasoning_effort,
    sanitize_provider_options,
)
from llmswap.catalog import (
    _WARNED_DEPRECATIONS,
    fetch_remote_catalog,
    load_cached_catalog,
    resolve_env_model,
    save_cached_catalog,
    warn_if_deprecated,
)
from llmswap.doctor import diagnose
from llmswap.provider_platform.factory import ProviderFactory
from llmswap.providers import (
    AnthropicProvider,
    GeminiProvider,
    OllamaProvider,
    OpenAIProvider,
)
from llmswap.response import LLMResponse


class _FakeHTTPResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class _FakeTransport:
    def __init__(self, responses: dict[str, _FakeHTTPResponse]):
        self.responses = responses
        self.calls: list[tuple[str, str, dict | None]] = []
        self.closed = False

    def request(self, method: str, path: str, *, headers=None, json=None):
        self.calls.append((method, path, dict(headers or {})))
        return self.responses[path]

    def close(self):
        self.closed = True


# ---------------------------------------------------------------------------
# 1. Portable reasoning_effort and validated provider_options
# ---------------------------------------------------------------------------


def test_reasoning_effort_normalization_and_aliases():
    assert normalize_reasoning_effort("HIGH") == "high"
    assert normalize_reasoning_effort("xhigh") == "max"
    assert normalize_reasoning_effort("ultra") == "max"
    assert normalize_reasoning_effort("off") == "none"
    assert normalize_reasoning_effort("light") == "low"
    assert normalize_reasoning_effort(None) is None
    with pytest.raises(ValueError, match="Unsupported reasoning_effort"):
        normalize_reasoning_effort("galaxy-brain")


def test_env_reasoning_effort_override():
    assert resolve_env_reasoning_effort({"LLMSWAP_REASONING_EFFORT": "high"}) == "high"
    assert resolve_env_reasoning_effort({"LLMSWAP_REASONING_EFFORT": "ultra"}) == "max"
    assert resolve_env_reasoning_effort({}) is None


def test_provider_options_rejects_credentials_and_reserved_fields():
    with pytest.raises(ValueError, match="must not contain credentials"):
        sanitize_provider_options({"api_key": "sk-secret-value"}, "openai")
    with pytest.raises(ValueError, match="must not contain credentials"):
        sanitize_provider_options(
            {"openai": {"nested": {"authorization": "Bearer abc"}}}, "openai"
        )
    with pytest.raises(ValueError, match="cannot override core request field"):
        sanitize_provider_options({"model": "gpt-evil"}, "openai")
    with pytest.raises(ValueError, match="cannot override core request field"):
        sanitize_provider_options({"messages": []}, "openai")


def test_provider_options_namespaced_and_flat_resolution():
    namespaced = {
        "openai": {"service_tier": "priority"},
        "anthropic": {"metadata": {"user_id": "u-1"}},
    }
    assert sanitize_provider_options(namespaced, "openai") == {
        "service_tier": "priority"
    }
    assert sanitize_provider_options(namespaced, "anthropic") == {
        "metadata": {"user_id": "u-1"}
    }
    assert sanitize_provider_options(namespaced, "gemini") == {}
    assert sanitize_provider_options({"seed": 42}, "openai") == {"seed": 42}


def test_portable_reasoning_translations_across_providers():
    # OpenAI
    openai_kw = build_openai_kwargs(
        model="gpt-6.3-astra",
        reasoning_effort="high",
        max_tokens=8192,
        provider_options={"openai": {"service_tier": "flex"}},
    )
    assert openai_kw["max_completion_tokens"] == 8192
    assert openai_kw["reasoning_effort"] == "high"
    assert openai_kw["service_tier"] == "flex"

    # Anthropic adaptive thinking + effort (omits temperature automatically)
    anth_kw = build_anthropic_kwargs(
        reasoning_effort="high",
        temperature=0.7,
        provider_options={"anthropic": {"extra_body": {"future_flag": True}}},
    )
    assert anth_kw["thinking"] == {"type": "adaptive"}
    assert anth_kw["output_config"] == {"effort": "high"}
    assert "temperature" not in anth_kw
    assert anth_kw["extra_body"] == {"future_flag": True}

    # Gemini thinking_config
    gem_kw = build_gemini_config_kwargs(
        reasoning_effort="medium",
        max_tokens=2048,
        provider_options={"gemini": {"media_resolution": "HIGH"}},
    )
    assert gem_kw["thinking_config"] == {"thinking_level": "MEDIUM"}
    assert gem_kw["max_output_tokens"] == 2048
    assert gem_kw["media_resolution"] == "HIGH"

    # Gemini reasoning_effort="none" sets budget 0
    gem_none = build_gemini_config_kwargs(reasoning_effort="none")
    assert gem_none["thinking_config"] == {"thinking_budget": 0}

    # Ollama think parameter + options merge
    top, opts = build_ollama_payload_options(
        reasoning_effort="high",
        max_tokens=1024,
        provider_options={"ollama": {"keep_alive": "5m", "options": {"top_k": 20}}},
    )
    assert top["think"] == "high"
    assert top["keep_alive"] == "5m"
    assert opts["num_predict"] == 1024
    assert opts["top_k"] == 20

    # Cohere thinking budget
    coh_kw = build_cohere_kwargs(reasoning_effort="high")
    assert coh_kw["thinking"] == {"type": "enabled", "token_budget": 16384}
    assert build_cohere_kwargs(reasoning_effort="none")["thinking"] == {
        "type": "disabled"
    }


def test_request_options_validation():
    opts = RequestOptions(
        reasoning_effort="high",
        max_tokens=2048,
        temperature=0.2,
        provider_options={"openai": {"seed": 7}},
    )
    assert opts.reasoning_effort == "high"
    assert opts.max_tokens == 2048
    assert opts.temperature == 0.2
    with pytest.raises(ValueError, match="temperature"):
        RequestOptions(temperature=3.0)
    with pytest.raises(ValueError, match="max_tokens"):
        RequestOptions(max_tokens=0)


# ---------------------------------------------------------------------------
# 2. Live provider wire translation (OpenAI Chat + Responses API, Anthropic, Gemini, Ollama)
# ---------------------------------------------------------------------------


def test_openai_provider_forwards_reasoning_effort_and_responses_api():
    provider = OpenAIProvider.__new__(OpenAIProvider)
    provider.api_key = "sk-test-valid-key-1234567890"
    provider.model = "gpt-6.3-astra"
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )
    mock_client.responses.create.return_value = SimpleNamespace(
        id="resp_123",
        output_text="responses-ok",
        usage=SimpleNamespace(input_tokens=12, output_tokens=8),
    )
    provider.client = mock_client

    # Standard Chat Completions with reasoning_effort + future extra_body
    res = provider.query(
        "Solve this",
        reasoning_effort="high",
        provider_options={"openai": {"extra_body": {"future_knob": "v2"}}},
    )
    assert res.content == "ok"
    call_kw = mock_client.chat.completions.create.call_args.kwargs
    assert call_kw["reasoning_effort"] == "high"
    assert call_kw["extra_body"] == {"future_knob": "v2"}

    # Opt-in OpenAI Responses API path
    res2 = provider.query(
        "Deep analysis",
        reasoning_effort="max",
        provider_options={"openai": {"use_responses_api": True, "store": False}},
    )
    assert res2.content == "responses-ok"
    assert res2.metadata["api_surface"] == "responses"
    resp_kw = mock_client.responses.create.call_args.kwargs
    assert resp_kw["model"] == "gpt-6.3-astra"
    assert resp_kw["reasoning"] == {"effort": "max"}
    assert resp_kw["store"] is False


def test_anthropic_provider_adaptive_thinking_wire_call():
    provider = AnthropicProvider.__new__(AnthropicProvider)
    provider.api_key = "sk-ant-valid-key-1234567890"
    provider.model = "claude-sonnet-5-6"
    mock_client = MagicMock()
    mock_client.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(text="thoughtful")],
        usage=SimpleNamespace(input_tokens=15, output_tokens=20),
    )
    provider.client = mock_client

    res = provider.query("Reason carefully", reasoning_effort="high", max_tokens=6000)
    assert res.content == "thoughtful"
    kw = mock_client.messages.create.call_args.kwargs
    assert kw["thinking"] == {"type": "adaptive"}
    assert kw["output_config"] == {"effort": "high"}
    assert kw["max_tokens"] == 6000


def test_gemini_provider_thinking_config_wire_call():
    provider = GeminiProvider.__new__(GeminiProvider)
    provider.api_key = "AIzaSyValidKey1234567890123456"
    provider.model = "gemini-4-carbon"
    provider._types = None
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="gemini-ok",
        usage_metadata=SimpleNamespace(
            prompt_token_count=9, candidates_token_count=4, total_token_count=13
        ),
        safety_ratings=None,
        finish_reason="STOP",
    )
    provider.client = mock_client

    res = provider.query("Test", reasoning_effort="high", max_tokens=2048)
    assert res.content == "gemini-ok"
    kw = mock_client.models.generate_content.call_args.kwargs
    assert kw["config"]["thinking_config"] == {"thinking_level": "HIGH"}
    assert kw["config"]["max_output_tokens"] == 2048


def test_ollama_provider_think_and_provider_options():
    provider = OllamaProvider(model="qwen3.5:9b", url="http://127.0.0.1:11434")
    fake_transport = MagicMock()
    fake_transport.request.return_value = _FakeHTTPResponse(
        200, {"response": "local-ok", "prompt_eval_count": 5, "eval_count": 3}
    )
    provider._transport = fake_transport
    res = provider.query(
        "Hello",
        reasoning_effort="medium",
        provider_options={"ollama": {"keep_alive": "10m"}},
    )
    assert res.content == "local-ok"
    sent_payload = fake_transport.request.call_args.kwargs["json"]
    assert sent_payload["think"] == "medium"
    assert sent_payload["keep_alive"] == "10m"


def test_client_and_runtime_forward_options_and_isolate_cache():
    stub_provider = MagicMock()
    stub_provider.model = "gpt-6.3-astra"
    stub_provider.is_available.return_value = True
    stub_provider.query.side_effect = [
        LLMResponse(content="low-answer", provider="openai", model="gpt-6.3-astra"),
        LLMResponse(content="high-answer", provider="openai", model="gpt-6.3-astra"),
    ]

    client = LLMClient.__new__(LLMClient)
    client.fallback_enabled = False
    client.current_provider = stub_provider
    client._current_provider_name = "openai"
    client._closed = False
    client.data_policy = LLMClient.__init__.__globals__["DataPolicy"]("balanced")
    client.provider_order = ["openai"]
    client._cache = LLMClient.__init__.__globals__["InMemoryCache"](10, 300)
    client._mcp_servers = {}
    client._mcp_tools = {}
    client._mcp_enabled = False

    r1 = client.query("What is 2+2?", reasoning_effort="low")
    r2 = client.query("What is 2+2?", reasoning_effort="high")
    assert r1.content == "low-answer"
    assert r2.content == "high-answer"
    assert stub_provider.query.call_count == 2

    # Same effort hits cache
    r3 = client.query("What is 2+2?", reasoning_effort="high")
    assert r3.content == "high-answer"
    assert r3.from_cache is True
    assert stub_provider.query.call_count == 2


def test_async_client_forwards_reasoning_effort():
    import asyncio

    stub = MagicMock()
    stub.model = "claude-sonnet-5-6"
    stub.provider_name = "anthropic"
    stub.query = AsyncMock(
        return_value=LLMResponse(
            content="async-ok", provider="anthropic", model="claude-sonnet-5-6"
        )
    )
    client = AsyncLLMClient.__new__(AsyncLLMClient)
    client.fallback_enabled = False
    client.current_provider = stub
    client._current_provider_name = "anthropic"
    client._closed = False
    client.data_policy = AsyncLLMClient.__init__.__globals__["DataPolicy"]("balanced")
    client.provider_order = ["anthropic"]
    client._cache = None
    client.logger = None

    res = asyncio.run(
        client.query(
            "Async test",
            reasoning_effort="high",
            provider_options={"anthropic": {"extra_body": {"beta_v2": True}}},
        )
    )
    assert res.content == "async-ok"
    assert stub.query.call_args.kwargs["reasoning_effort"] == "high"
    assert stub.query.call_args.kwargs["provider_options"] == {
        "anthropic": {"extra_body": {"beta_v2": True}}
    }


def test_llmswap_runtime_forwards_reasoning_effort():
    captured = {}

    class _StubClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def query(self, prompt, **kwargs):
            captured["prompt"] = prompt
            captured["kwargs"] = kwargs
            return LLMResponse(
                content="runtime-ok",
                provider=self.kwargs["provider"],
                model=self.kwargs["model"],
            )

        def close(self):
            pass

    swap = LLMSwap(
        available_providers=["openai"],
        provider_models={"openai": "gpt-6.3-astra"},
        client_factory=_StubClient,
    )
    res = swap.run(
        "Evaluate architecture",
        reasoning_effort="high",
        provider_options={"openai": {"service_tier": "priority"}},
    )
    assert res.content == "runtime-ok"
    assert captured["kwargs"]["reasoning_effort"] == "high"
    assert captured["kwargs"]["provider_options"] == {
        "openai": {"service_tier": "priority"}
    }


# ---------------------------------------------------------------------------
# 3. Environment overrides, tier aliases, family rules, and deprecations
# ---------------------------------------------------------------------------


def test_env_model_override_and_factory_precedence(monkeypatch):
    env = {
        "LLMSWAP_OPENAI_MODEL": "gpt-6.3-astra",
        "LLMSWAP_GEMINI_MODEL": "@fast",
        "LLMSWAP_SUPPRESS_DEPRECATION_WARNINGS": "1",
    }
    assert resolve_env_model("openai", environ=env) == "gpt-6.3-astra"
    assert resolve_env_model("gemini", environ=env) == "@fast"

    # Global LLMSWAP_MODEL=provider:model syntax
    env2 = {"LLMSWAP_MODEL": "anthropic:claude-opus-5-6"}
    assert resolve_env_model("anthropic", environ=env2) == "claude-opus-5-6"
    assert resolve_env_model("openai", environ=env2) is None

    factory = ProviderFactory(environ=env)
    assert factory._model_for("openai", None) == "gpt-6.3-astra"
    assert factory._model_for("gemini", None) == "gemini-helium"
    # Explicit arg overrides env
    assert (
        factory._model_for("openai", "gpt-7-future-preview") == "gpt-7-future-preview"
    )


def test_logical_tier_aliases_and_cache_override(tmp_path):
    cache_file = tmp_path / "catalog_cache.json"
    assert (
        resolve_model_alias("openai", "@flagship", cache_path=cache_file)
        == "gpt-6.3-astra"
    )
    assert (
        resolve_model_alias("gemini", "@fast", cache_path=cache_file) == "gemini-helium"
    )
    assert (
        resolve_model_alias("anthropic", "@balanced", cache_path=cache_file)
        == "claude-sonnet-5-6"
    )

    # Synced catalog alias overrides built-in without a package update
    save_cached_catalog(
        {
            "schema_version": 1,
            "providers": {
                "openai": {
                    "models": {},
                    "aliases": {"@flagship": "gpt-7-nova"},
                }
            },
        },
        cache_path=cache_file,
    )
    assert (
        resolve_model_alias("openai", "@flagship", cache_path=cache_file)
        == "gpt-7-nova"
    )
    # Env tier override beats cache
    assert (
        resolve_model_alias(
            "openai",
            "@flagship",
            cache_path=cache_file,
            environ={"LLMSWAP_OPENAI_FLAGSHIP_MODEL": "gpt-7.1-custom"},
        )
        == "gpt-7.1-custom"
    )


def test_unknown_future_model_inherits_family_capabilities():
    caps_openai = resolve_model_capabilities("openai", "gpt-7.5-supernova")
    assert caps_openai.reasoning is True
    assert caps_openai.tools is True
    assert "high" in caps_openai.reasoning_levels
    assert caps_openai.source == "family_rule"

    caps_claude = resolve_model_capabilities("anthropic", "claude-sonnet-7-0")
    assert caps_claude.reasoning is True
    assert caps_claude.prompt_caching is True
    assert caps_claude.max_context_tokens == 1_000_000

    caps_gemini = resolve_model_capabilities("gemini", "gemini-5-quasar")
    assert caps_gemini.vision is True
    assert caps_gemini.audio is True


def test_deprecation_lifecycle_and_warnings():
    _WARNED_DEPRECATIONS.clear()
    info = check_model_lifecycle("openai", "gpt-5")
    assert info.status == "retired"
    assert info.sunset_date == "2026-12-11"
    assert info.replacement == "gpt-6-sol"

    info_4o = check_model_lifecycle("openai", "gpt-4o")
    assert info_4o.status == "deprecated"
    assert info_4o.sunset_date == "2027-01-14"

    info_argon = check_model_lifecycle("gemini", "gemini-4-argon")
    assert info_argon.status == "deprecated"
    assert info_argon.replacement == "gemini-4-carbon"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_if_deprecated("openai", "gpt-5", environ={})
        # Deduplicated on second call
        warn_if_deprecated("openai", "gpt-5", environ={})
    assert len(caught) == 1
    assert "retired" in str(caught[0].message)
    assert "gpt-6-sol" in str(caught[0].message)


def test_doctor_flags_deprecated_env_model(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-live-doctor-test-key-1234567890")
    monkeypatch.setenv("LLMSWAP_OPENAI_MODEL", "gpt-4o")
    report = diagnose(live=False, provider="openai")
    prov = report["providers"][0]
    assert prov["model"] == "gpt-4o"
    assert prov["model_status"] == "deprecated"
    assert prov["model_replacement"] == "gpt-6-sol"
    assert any(
        "gpt-4o" in rec and "gpt-6-sol" in rec for rec in report["recommendations"]
    )


# ---------------------------------------------------------------------------
# 4. Opt-in live discovery, remote models.dev parsing, security, and CLI
# ---------------------------------------------------------------------------


def test_live_discovery_and_sync_catalog_with_private_cache(tmp_path):
    cache_file = tmp_path / "catalog_cache.json"

    fake_responses = {
        "/v1/models": _FakeHTTPResponse(
            200,
            {
                "data": [
                    {
                        "id": "gpt-6.4-preview",
                        "context_window": 256000,
                        "status": "active",
                    },
                    {
                        "id": "gpt-legacy-test",
                        "deprecated": True,
                        "sunset_date": "2027-02-01",
                        "replacement": "gpt-6-sol",
                    },
                ]
            },
        ),
        "/v1beta/models": _FakeHTTPResponse(
            200,
            {
                "models": [
                    {
                        "name": "models/gemini-helium",
                        "displayName": "Gemini Helium",
                        "inputTokenLimit": 1000000,
                        "outputTokenLimit": 65536,
                    }
                ]
            },
        ),
        "/api.json": _FakeHTTPResponse(
            200,
            {
                "anthropic": {
                    "models": {
                        "claude-sonnet-6-0": {
                            "name": "Claude Sonnet 6.0",
                            "reasoning": True,
                            "tool_call": True,
                            "limit": {"context": 1000000, "output": 128000},
                            "modalities": {"input": ["text", "image"]},
                        }
                    }
                }
            },
        ),
    }

    transports: list[_FakeTransport] = []

    def factory(_config):
        t = _FakeTransport(fake_responses)
        transports.append(t)
        return t

    env = {
        "OPENAI_API_KEY": "sk-test-valid-key-1234567890",
        "GEMINI_API_KEY": "AIzaSyValidKey1234567890123456",
    }
    summary = sync_catalog(
        providers=["openai", "gemini"],
        include_remote=True,
        remote_url="https://models.dev/api.json",
        cache_path=cache_file,
        environ=env,
        transport_factory=factory,
    )
    assert summary["errors"] == {}
    assert summary["total_models"] == 4
    assert cache_file.is_file()
    if os.name != "nt":
        assert stat.S_IMODE(cache_file.stat().st_mode) == 0o600

    # Verify Gemini key was passed via header, NEVER query string
    gemini_calls = [c for t in transports for c in t.calls if c[1] == "/v1beta/models"]
    assert len(gemini_calls) == 1
    assert "x-goog-api-key" in (gemini_calls[0][2] or {})

    # Verify synced models immediately resolve in lifecycle + capabilities
    cached = load_cached_catalog(cache_path=cache_file)
    assert "gpt-6.4-preview" in cached["providers"]["openai"]["models"]
    assert "claude-sonnet-6-0" in cached["providers"]["anthropic"]["models"]
    dep = check_model_lifecycle("openai", "gpt-legacy-test", cache_path=cache_file)
    assert dep.status == "deprecated"
    assert dep.replacement == "gpt-6-sol"
    caps = resolve_model_capabilities(
        "anthropic", "claude-sonnet-6-0", cache_path=cache_file
    )
    assert caps.source == "remote_catalog"
    assert caps.vision is True


def test_remote_catalog_rejects_insecure_http_and_query_strings():
    with pytest.raises(ValueError, match="HTTPS"):
        fetch_remote_catalog("http://models.dev/api.json")
    with pytest.raises(ValueError, match="query parameters"):
        fetch_remote_catalog("https://models.dev/api.json?secret=1")


def test_cli_models_list_and_check(capsys, monkeypatch):
    from llmswap import app

    monkeypatch.setattr(
        "sys.argv",
        ["llmswap", "models", "list", "--provider", "openai", "--format", "json"],
    )
    assert app.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert "openai" in out["models"]
    ids = {m["id"] for m in out["models"]["openai"]}
    assert "gpt-6.3-astra" in ids
    assert "gpt-6-sol" in ids

    monkeypatch.setenv("LLMSWAP_OPENAI_MODEL", "gpt-5")
    monkeypatch.setattr(
        "sys.argv",
        ["llmswap", "models", "check", "--provider", "openai", "--format", "json"],
    )
    assert app.main() == 0
    check_out = json.loads(capsys.readouterr().out)
    assert check_out["has_warnings"] is True
    assert check_out["models"][0]["status"] == "retired"
    assert check_out["models"][0]["replacement"] == "gpt-6-sol"


# ---------------------------------------------------------------------------
# 5. Architectural boundary, native JSON Schema structured outputs, and reasoning_content
# ---------------------------------------------------------------------------


def test_core_modules_never_import_llmswap_web():
    """Verify strict dependency direction: llmswap.web depends on core, never core on web."""
    import ast
    from pathlib import Path

    pkg_root = Path(__file__).resolve().parent.parent / "llmswap"
    violations: list[str] = []
    for py_file in sorted(pkg_root.rglob("*.py")):
        rel = py_file.relative_to(pkg_root).as_posix()
        if rel.startswith("web/") or rel == "app.py":
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "llmswap.web" or alias.name.startswith(
                        "llmswap.web."
                    ):
                        violations.append(f"{rel}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if (
                    mod == "web"
                    or mod.startswith("web.")
                    or mod == "llmswap.web"
                    or mod.startswith("llmswap.web.")
                ):
                    violations.append(f"{rel}:{node.lineno} imports from {mod}")
    assert violations == [], f"Core must not import llmswap.web: {violations}"


def test_native_structured_options_and_anthropic_effort_merge():
    from llmswap.capabilities import build_native_structured_options

    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    openai_native = build_native_structured_options("openai", schema)
    assert openai_native["openai"]["response_format"]["type"] == "json_schema"
    assert openai_native["openai"]["response_format"]["json_schema"]["strict"] is True

    gemini_native = build_native_structured_options("gemini", schema)
    assert gemini_native["gemini"]["response_mime_type"] == "application/json"
    assert gemini_native["gemini"]["response_json_schema"] == schema

    ollama_native = build_native_structured_options("ollama", schema)
    assert ollama_native["ollama"]["format"] == schema

    # Anthropic merges native JSON schema output_config with reasoning_effort cleanly
    anth_native = build_native_structured_options("anthropic", schema)
    anth_kw = build_anthropic_kwargs(
        reasoning_effort="high",
        provider_options=anth_native,
    )
    assert anth_kw["thinking"] == {"type": "adaptive"}
    assert anth_kw["output_config"]["effort"] == "high"
    assert anth_kw["output_config"]["format"]["type"] == "json_schema"
    assert anth_kw["output_config"]["format"]["schema"] == schema


def test_query_structured_uses_native_schema_and_falls_back_on_invalid_request():
    from llmswap.exceptions import InvalidRequestError
    from llmswap.structured import query_structured

    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
    }

    calls: list[dict] = []

    class _NativeThenFallbackClient:
        def get_current_provider(self):
            return "openai"

        def query(self, prompt, cache_bypass=False, provider_options=None, **kwargs):
            calls.append({"provider_options": provider_options, "kwargs": kwargs})
            if provider_options and "openai" in provider_options:
                raise InvalidRequestError("openai", "unsupported schema keyword")
            return LLMResponse(
                content='{"ok": true}', provider="openai", model="gpt-6-sol"
            )

    result = query_structured(
        _NativeThenFallbackClient(),
        "Return ok=true",
        schema=schema,
        reasoning_effort="medium",
    )
    assert result.data == {"ok": True}
    assert result.attempts == 1
    assert len(calls) == 2
    assert (
        calls[0]["provider_options"]["openai"]["response_format"]["type"]
        == "json_schema"
    )
    assert calls[1]["provider_options"] is None
    assert calls[1]["kwargs"]["reasoning_effort"] == "medium"


def test_query_structured_async_uses_native_schema_and_falls_back():
    import asyncio
    from llmswap.exceptions import InvalidRequestError
    from llmswap.structured import query_structured_async

    schema = {
        "type": "object",
        "properties": {"score": {"type": "integer"}},
        "required": ["score"],
    }
    calls: list[dict] = []

    class _AsyncNativeClient:
        def get_current_provider(self):
            return "anthropic"

        async def query(
            self, prompt, cache_bypass=False, provider_options=None, **kwargs
        ):
            calls.append({"provider_options": provider_options})
            if provider_options and "anthropic" in provider_options:
                raise InvalidRequestError("anthropic", "schema rejected")
            return LLMResponse(
                content='{"score": 10}', provider="anthropic", model="claude-sonnet-5-6"
            )

    result = asyncio.run(
        query_structured_async(_AsyncNativeClient(), "Score 10", schema=schema)
    )
    assert result.data == {"score": 10}
    assert len(calls) == 2
    assert (
        calls[0]["provider_options"]["anthropic"]["output_config"]["format"]["type"]
        == "json_schema"
    )
    assert calls[1]["provider_options"] is None


def test_reasoning_content_extraction_across_providers_and_cache():
    # Anthropic thinking block stays separate from final content
    anth = AnthropicProvider.__new__(AnthropicProvider)
    anth.api_key = "sk-ant-valid-key-1234567890"
    anth.model = "claude-sonnet-5-6"
    anth.client = MagicMock()
    anth.client.messages.create.return_value = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking="Step 1: verify math."),
            SimpleNamespace(type="text", text="42"),
        ],
        usage=SimpleNamespace(input_tokens=10, output_tokens=12),
    )
    res_anth = anth.query("What is 6*7?", reasoning_effort="high")
    assert res_anth.content == "42"
    assert res_anth.reasoning_content == "Step 1: verify math."

    # OpenAI reasoning_content
    oa = OpenAIProvider.__new__(OpenAIProvider)
    oa.api_key = "sk-test-valid-key-1234567890"
    oa.model = "gpt-6.3-astra"
    oa.client = MagicMock()
    oa.client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="42", reasoning_content="Checked 6*7=42"
                ),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=8, completion_tokens=6),
    )
    res_oa = oa.query("6*7?", reasoning_effort="high")
    assert res_oa.content == "42"
    assert res_oa.reasoning_content == "Checked 6*7=42"

    # Gemini thought=True part
    gem = GeminiProvider.__new__(GeminiProvider)
    gem.api_key = "AIzaSyValidKey1234567890123456"
    gem.model = "gemini-4-carbon"
    gem._types = None
    gem.client = MagicMock()
    gem.client.models.generate_content.return_value = SimpleNamespace(
        text="42",
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[
                        SimpleNamespace(thought=True, text="Internal Gemini thought"),
                        SimpleNamespace(thought=False, text="42"),
                    ]
                )
            )
        ],
        usage_metadata=SimpleNamespace(
            prompt_token_count=6, candidates_token_count=4, total_token_count=10
        ),
        safety_ratings=None,
        finish_reason="STOP",
    )
    res_gem = gem.query("6*7?", reasoning_effort="high")
    assert res_gem.content == "42"
    assert res_gem.reasoning_content == "Internal Gemini thought"

    # Ollama thinking field
    ol = OllamaProvider(model="qwen3.5:9b", url="http://127.0.0.1:11434")
    fake_t = MagicMock()
    fake_t.request.return_value = _FakeHTTPResponse(
        200, {"response": "42", "thinking": "Local Qwen thought"}
    )
    ol._transport = fake_t
    res_ol = ol.query("6*7?", reasoning_effort="high")
    assert res_ol.content == "42"
    assert res_ol.reasoning_content == "Local Qwen thought"

    # Cache preserves reasoning_content cleanly
    cached_snapshot = LLMClient._cache_response_data(res_anth)
    restored = LLMClient._response_from_cache(cached_snapshot)
    assert restored.content == "42"
    assert restored.reasoning_content == "Step 1: verify math."
    assert restored.from_cache is True


def test_model_router_resolves_explicit_tier_aliases():
    from llmswap.routing import ModelRouter, RoutingPolicy

    router = ModelRouter(
        available_providers=["openai", "gemini"],
        provider_models={"openai": "@flagship", "gemini": "@fast"},
    )
    route_openai = router.select(RoutingPolicy(allowed_providers=("openai",)))
    assert route_openai.model == "gpt-6.3-astra"
    route_gemini = router.select(RoutingPolicy(allowed_providers=("gemini",)))
    assert route_gemini.model == "gemini-helium"
