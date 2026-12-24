"""Stage 6 tests: Eval-verified model swapping (shadow/verify), SLSA CI gates, demos, and README Claim Ledger."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from llmswap import (
    DataPolicyViolation,
    ShadowSample,
    app,
    load_shadow_dataset,
    run_shadow_eval,
)
from llmswap.response import LLMResponse

ROOT = Path(__file__).resolve().parents[1]


class _FakeEvalClient:
    def __init__(self, provider, model, **kwargs):
        self.provider = provider
        self.model = model
        self.closed = False

    def query(self, prompt, **kwargs):
        if "Return JSON" in prompt:
            if self.provider == "ollama" and "broken" in self.model:
                return LLMResponse(
                    content="not valid json", provider=self.provider, model=self.model
                )
            return LLMResponse(
                content='{"severity":"high","category":"billing"}',
                provider=self.provider,
                model=self.model,
            )
        if self.provider == "ollama" and "weak" in self.model:
            return LLMResponse(
                content="unrelated answer", provider=self.provider, model=self.model
            )
        return LLMResponse(
            content="Reset password via account settings page",
            provider=self.provider,
            model=self.model,
        )

    def close(self):
        self.closed = True


def test_shadow_eval_recommends_swap_safe_on_high_parity_and_schema_pass():
    schema = {
        "type": "object",
        "properties": {
            "severity": {"type": "string", "enum": ["low", "high"]},
            "category": {"type": "string"},
        },
        "required": ["severity", "category"],
        "additionalProperties": False,
    }
    samples = [
        ShadowSample(
            sample_id="s1",
            prompt="How do I reset my password?",
            required_keywords=("password",),
        ),
        ShadowSample(
            sample_id="s2",
            prompt="Return JSON for billing urgency",
            schema=schema,
        ),
    ]
    report = run_shadow_eval(
        samples,
        baseline="openai:gpt-6-sol",
        candidate="ollama:qwen3.5:9b",
        min_parity=0.90,
        client_factory=_FakeEvalClient,
    )
    assert report.recommendation == "swap_safe"
    assert report.passed_count == 2
    assert report.parity_rate == 1.0
    assert report.schema_pass_rate == 1.0


def test_shadow_eval_recommends_do_not_swap_on_schema_or_parity_failure():
    schema = {
        "type": "object",
        "properties": {"severity": {"type": "string"}},
        "required": ["severity"],
    }
    samples = [
        ShadowSample(sample_id="s1", prompt="Return JSON", schema=schema),
    ]
    report = run_shadow_eval(
        samples,
        baseline="openai:gpt-6-sol",
        candidate="ollama:broken-local",
        min_parity=0.85,
        client_factory=_FakeEvalClient,
    )
    assert report.recommendation == "do_not_swap"
    assert report.schema_pass_rate == 0.0

    weak_report = run_shadow_eval(
        [ShadowSample(sample_id="s1", prompt="How do I reset my password?")],
        baseline="openai:gpt-6-sol",
        candidate="ollama:weak-local",
        min_parity=0.85,
        client_factory=_FakeEvalClient,
    )
    assert weak_report.recommendation == "do_not_swap"


def test_shadow_eval_enforces_data_policy_before_dispatch():
    samples = [
        ShadowSample(
            sample_id="secret",
            prompt="Check key sk-proj-abcdefghijklmnopqrstuvwxyz123456",
        )
    ]
    with pytest.raises(DataPolicyViolation):
        run_shadow_eval(
            samples,
            baseline="openai:gpt-6-sol",
            candidate="ollama:qwen3.5:9b",
            data_policy="balanced",
            client_factory=_FakeEvalClient,
        )


def test_shadow_cli_loads_jsonl_and_outputs_json_report(tmp_path, monkeypatch, capsys):
    dataset = tmp_path / "samples.jsonl"
    dataset.write_text(
        json.dumps({"id": "case-1", "prompt": "How do I reset my password?"}) + "\n",
        encoding="utf-8",
    )
    loaded = load_shadow_dataset(dataset)
    assert len(loaded) == 1
    assert loaded[0].sample_id == "case-1"

    monkeypatch.setattr("llmswap.shadow.LLMClient", _FakeEvalClient)
    monkeypatch.setattr("llmswap.best_answer.load_customer_env", lambda: [])
    rc = app.cmd_shadow(
        SimpleNamespace(
            baseline="openai:gpt-6-sol",
            candidate="ollama:qwen3.5:9b",
            dataset=str(dataset),
            min_parity=0.85,
            data_policy="balanced",
            format="json",
        )
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["recommendation"] == "swap_safe"
    assert payload["passed_count"] == 1


def test_offline_proof_demos_execute_cleanly():
    import importlib.util

    for name, rel in (
        ("zero_trust_mcp_demo", "examples/zero_trust_mcp_demo.py"),
        ("zero_proxy_dlp_routing_demo", "examples/zero_proxy_dlp_routing_demo.py"),
    ):
        spec = importlib.util.spec_from_file_location(name, ROOT / rel)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.main() == 0


def test_slsa_level3_release_workflow_and_claim_ledger_readme():
    release_yml = (ROOT / ".github" / "workflows" / "release.yml").read_text(
        encoding="utf-8"
    )
    assert "actions/attest-build-provenance@" in release_yml
    assert "cyclonedx-py" in release_yml
    assert "SHA256SUMS" in release_yml
    assert '"llmswap/py.typed"' in release_yml
    assert "'3.9'" not in release_yml
    assert "'3.10'" not in release_yml

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "\u2014" not in readme  # no em-dashes
    assert "\u2013" not in readme  # no en-dashes
    assert "guard_mcp_session" in readme
    assert "SandboxPolicy" in readme
    assert "llmswap shadow" in readme
    # Verify every test file cited in the README Claim Ledger actually exists
    for test_rel in (
        "tests/test_zero_trust_security_lockdown.py",
        "tests/provider_platform/test_transport_security.py",
        "tests/test_stage5_zero_trust_mcp_v2.py",
        "tests/test_stage4_platform_and_sdk.py",
        "tests/test_stage6_eval_and_claims.py",
    ):
        assert (ROOT / test_rel).is_file()
