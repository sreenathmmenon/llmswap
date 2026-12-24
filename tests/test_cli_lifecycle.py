"""CLI commands close owned SDK clients on success, early return, and failure."""

from types import SimpleNamespace
from typing import ClassVar

import pytest

from llmswap import app
from llmswap.exceptions import LLMSwapError


class FakeClient:
    instances: ClassVar[list] = []
    fail: ClassVar[bool] = False

    def __init__(self, *args, **kwargs):
        self.closed = 0
        self.kwargs = kwargs
        self.__class__.instances.append(self)

    def query(self, prompt):
        if self.fail:
            raise LLMSwapError("provider failed")
        return SimpleNamespace(content="answer")

    def close(self):
        self.closed += 1


def _ask_args():
    return SimpleNamespace(
        question="question", provider="openai", no_cache=True, quiet=True
    )


def test_ask_closes_owned_client_after_success(monkeypatch):
    FakeClient.instances.clear()
    FakeClient.fail = False
    monkeypatch.setattr(app, "LLMClient", FakeClient)
    assert app.cmd_ask(_ask_args()) == 0
    assert FakeClient.instances[-1].closed == 1


def test_ask_closes_owned_client_after_provider_failure(monkeypatch):
    FakeClient.instances.clear()
    FakeClient.fail = True
    monkeypatch.setattr(app, "LLMClient", FakeClient)
    assert app.cmd_ask(_ask_args()) == 1
    assert FakeClient.instances[-1].closed == 1
    FakeClient.fail = False


def test_web_help_does_not_advertise_disabled_debug_mode(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["llmswap", "web", "--help"])

    with pytest.raises(SystemExit) as exit_info:
        app.main()

    assert exit_info.value.code == 0
    assert "--debug" not in capsys.readouterr().out


def test_removed_legacy_cli_subcommands_are_not_registered(monkeypatch):
    for removed in (
        "review",
        "debug",
        "logs",
        "generate",
        "workspace",
        "usage",
        "costs",
        "compare",
    ):
        monkeypatch.setattr("sys.argv", ["llmswap", removed])
        with pytest.raises(SystemExit) as exit_info:
            app.main()
        assert exit_info.value.code == 2
