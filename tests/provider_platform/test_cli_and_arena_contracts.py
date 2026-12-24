"""Golden deterministic CLI and Arena response envelopes."""

import argparse
import json
from types import SimpleNamespace

import pytest

from llmswap.app import cmd_providers
from llmswap.provider_registry import DEFAULT_PROVIDER_MODELS, get_provider_names


class _ParserCaptured(Exception):
    pass


def _capture_cli_parser(monkeypatch):
    from llmswap import app as cli_app

    def capture(parser, *args, **kwargs):
        raise _ParserCaptured(parser)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    with pytest.raises(_ParserCaptured) as caught:
        cli_app.main()
    return caught.value.args[0]


def _action(parser, destination):
    return next(action for action in parser._actions if action.dest == destination)


def test_cli_keeps_existing_commands_and_global_provider_choices(monkeypatch):
    parser = _capture_cli_parser(monkeypatch)
    subcommands = next(
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    ).choices

    assert list(_action(parser, "provider").choices) == get_provider_names()
    assert list(subcommands) == [
        "run",
        "ask",
        "best",
        "chat",
        "config",
        "providers",
        "doctor",
        "web",
        "mcp",
        "shadow",
        "verify",
        "models",
    ]
    assert (
        list(_action(subcommands["run"], "allow_provider").choices)
        == get_provider_names()
    )
    assert (
        list(_action(subcommands["run"], "exclude_provider").choices)
        == get_provider_names()
    )
    assert (
        list(_action(subcommands["doctor"], "provider").choices) == get_provider_names()
    )


def test_providers_json_output_envelope_without_credentials_or_network(
    monkeypatch, capsys
):
    from llmswap import app as cli_app
    from llmswap.provider_platform.transport import SyncHTTPTransport

    for spec_name in get_provider_names():
        env_key = cli_app.PROVIDER_SPECS[spec_name].env_key
        if env_key:
            monkeypatch.delenv(env_key, raising=False)
    monkeypatch.delenv("WATSONX_PROJECT_ID", raising=False)
    monkeypatch.setattr("llmswap.best_answer.load_customer_env", lambda: None)
    monkeypatch.setattr(
        cli_app,
        "get_config",
        lambda: {"provider.models": dict(DEFAULT_PROVIDER_MODELS)},
    )
    monkeypatch.setattr(
        SyncHTTPTransport,
        "request",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("offline test")),
    )

    result = cmd_providers(
        SimpleNamespace(format="json", verify=False, provider=None, timeout=1)
    )
    payload = json.loads(capsys.readouterr().out)

    assert result == 0
    assert set(payload) == {"providers", "summary"}
    assert payload["summary"] == {"total": 10, "available": 0, "configured": 0}
    assert [row[0] for row in payload["providers"]] == [
        name.upper() for name in get_provider_names()
    ]
    assert all(len(row) == 4 for row in payload["providers"])
    assert payload["providers"][7] == [
        "OLLAMA",
        "qwen3.5:9b",
        "⚠️ NOT RUNNING",
        "Local server not running",
    ]


def test_arena_models_api_keeps_models_and_featured_envelope(monkeypatch):
    pytest.importorskip("flask")
    from llmswap.web import models as web_models
    from llmswap.web.app import create_app

    models = {"example": [{"id": "vendor/model", "name": "Example"}]}
    featured = [{"id": "vendor/model", "name": "Example", "provider": "example"}]
    monkeypatch.setattr(web_models, "get_available_models", lambda: models)
    monkeypatch.setattr(web_models, "get_featured_models", lambda: featured)

    response = create_app(testing=True).test_client().get("/api/models")

    assert response.status_code == 200
    assert response.get_json() == {"models": models, "featured": featured}


def test_builtin_arena_model_record_shape_is_stable():
    from llmswap.web.models import DEFAULT_MODELS

    assert list(DEFAULT_MODELS) == [
        "openai",
        "anthropic",
        "google",
        "xai",
        "groq",
        "perplexity",
        "cohere",
        "ollama",
        "watsonx",
        "sarvam",
    ]
    for provider, models in DEFAULT_MODELS.items():
        assert models, provider
        for model in models:
            assert {"id", "name", "description", "pricing", "status"} <= set(model)
            assert set(model["pricing"]) == {"input", "output"}
