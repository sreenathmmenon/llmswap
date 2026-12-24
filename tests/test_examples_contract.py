"""Executable contracts for the customer-facing examples shipped in v6."""

import asyncio
import importlib.util
import os
import stat
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import SimpleNamespace

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(
        name,
        path,
        loader=SourceFileLoader(name, str(path)) if not path.suffix else None,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_private_artifact(path: Path) -> None:
    assert path.is_file()
    if os.name != "nt":
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_support_triage_runs_with_fake_provider_and_writes_private_output(
    tmp_path, monkeypatch
):
    module = _load_module(
        "support_triage_contract",
        REPOSITORY_ROOT / "examples/customer_demos/support_triage/triage.py",
    )
    (tmp_path / "tickets.json").write_text(
        '[{"ticket_id":"T-1","text":"Cannot sign in"}]', encoding="utf-8"
    )

    class FakeClient:
        calls = 0

        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def query(self, _prompt):
            self.calls += 1
            return SimpleNamespace(
                content=(
                    '[{"ticket_id":"T-1","category":"Access",'
                    '"priority":"High","sentiment":"Negative",'
                    '"next_action":"Reset credentials"}]'
                ),
                provider="fake",
                model="fake-model",
                usage={"total_tokens": 7},
                from_cache=self.calls > 1,
            )

    monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(module, "LLMClient", FakeClient)
    monkeypatch.setattr(module, "load_customer_env", lambda: [])
    module.main()

    artifact = tmp_path / "outputs/triage_report.json"
    _assert_private_artifact(artifact)
    assert '"cache_verified": true' in artifact.read_text(encoding="utf-8")


def test_product_feedback_runs_with_fake_provider_and_writes_private_output(
    tmp_path, monkeypatch
):
    module = _load_module(
        "product_feedback_contract",
        REPOSITORY_ROOT
        / "examples/customer_demos/product_feedback/feedback_analyst.py",
    )
    (tmp_path / "reviews.json").write_text(
        '[{"rating":5,"comment":"Fast"}]', encoding="utf-8"
    )

    class FakeAsyncClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def stream(self, _prompt):
            for chunk in ("# Executive Summary\n", "Fast feedback.\n"):
                yield chunk

    monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(module, "AsyncLLMClient", FakeAsyncClient)
    monkeypatch.setattr(module, "load_customer_env", lambda: [])
    asyncio.run(module.main())

    artifact = tmp_path / "outputs/product_brief.md"
    _assert_private_artifact(artifact)
    assert "Fast feedback" in artifact.read_text(encoding="utf-8")


def test_mcp_account_agent_runs_with_fake_client_and_closes_every_resource(
    tmp_path, monkeypatch
):
    module = _load_module(
        "mcp_account_contract",
        REPOSITORY_ROOT / "examples/customer_demos/mcp_account_agent/account_agent.py",
    )

    class FakeClient:
        instance = None

        def __init__(self, **_kwargs):
            self.removed = []
            self.closed = False
            FakeClient.instance = self

        def add_mcp_server(self, *_args, **_kwargs):
            return None

        def list_mcp_tools(self, _server):
            return ["read_text_file"]

        def chat(self, *_args, **_kwargs):
            return SimpleNamespace(content="# Account Brief\nGrounded.", tool_calls=[])

        def get_current_provider(self):
            return "fake"

        def get_current_model(self):
            return "fake-model"

        def list_mcp_servers(self):
            return [] if self.removed else ["filesystem"]

        def remove_mcp_server(self, server):
            self.removed.append(server)

        def close(self):
            self.closed = True

    monkeypatch.setattr(module, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(module, "LLMClient", FakeClient)
    monkeypatch.setattr(module, "load_customer_env", lambda: [])
    module.main()

    artifact = tmp_path / "outputs/account_brief.md"
    _assert_private_artifact(artifact)
    assert FakeClient.instance.removed == ["filesystem"]
    assert FakeClient.instance.closed is True


def test_ask_returns_success_and_nonzero_without_leaking_unexpected_error(
    monkeypatch, capsys
):
    module = _load_module("ask_contract", REPOSITORY_ROOT / "examples/ask")

    class SuccessfulClient:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def query(self, _question):
            return SimpleNamespace(content="answer", from_cache=False)

    monkeypatch.setattr(module, "LLMClient", SuccessfulClient)
    monkeypatch.setattr(sys, "argv", ["ask", "question"])
    assert module.main() == 0
    assert "[fresh] answer" in capsys.readouterr().out

    class BrokenClient(SuccessfulClient):
        def query(self, _question):
            raise RuntimeError("SECRET_PROVIDER_BODY")

    monkeypatch.setattr(module, "LLMClient", BrokenClient)
    assert module.main() == 1
    captured = capsys.readouterr()
    assert "RuntimeError" in captured.err
    assert "SECRET_PROVIDER_BODY" not in captured.err + captured.out


def test_pdf_example_tool_definition_rejects_extra_and_invalid_arguments(
    monkeypatch,
):
    # The optional document dependencies are imported only while loading PDFs.
    module = _load_module(
        "pdf_revenue_contract",
        REPOSITORY_ROOT / "examples/pdf_revenue_comparison.py",
    )
    tool = module.Tool(
        name="calculate",
        description="bounded arithmetic",
        parameters={"expression": {"type": "string"}},
        required=["expression"],
        input_schema={
            "type": "object",
            "properties": {"expression": {"type": "string", "maxLength": 256}},
            "required": ["expression"],
            "additionalProperties": False,
        },
    )
    definition = module._execution_definition(tool)
    invocation = module.ExecutionGuard().prepare(definition, {"expression": "2+2"})

    assert invocation.arguments == {"expression": "2+2"}
    with pytest.raises(module.MCPError):
        module.ExecutionGuard().prepare(
            definition, {"expression": "2+2", "command": "ignored"}
        )
