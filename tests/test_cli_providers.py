"""Provider-status CLI regressions."""

import json
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

from llmswap.app import cmd_providers


def test_provider_status_reports_missing_configured_ollama_model(capsys):
    config = Mock()
    config.get.return_value = {
        "ollama": "configured-but-missing:latest",
    }
    response = Mock(status_code=200)
    response.json.return_value = {
        "models": [{"name": "llama3.2:latest", "model": "llama3.2:latest"}]
    }
    args = SimpleNamespace(verify=False, format="json", provider=None, timeout=10)

    with (
        patch("llmswap.app.get_config", return_value=config),
        patch(
            "llmswap.provider_platform.transport.SyncHTTPTransport.request",
            return_value=response,
        ),
    ):
        assert cmd_providers(args) == 0

    output = json.loads(capsys.readouterr().out)
    ollama = next(row for row in output["providers"] if row[0] == "OLLAMA")
    assert ollama[2] == "⚠️ MODEL MISSING"
    assert ollama[3] == "Run: ollama pull configured-but-missing:latest"


def test_provider_status_recognizes_google_api_key_for_gemini(capsys):
    config = Mock()
    config.get.return_value = {"gemini": "gemini-3.6-flash"}
    args = SimpleNamespace(verify=False, format="json", provider=None, timeout=10)

    with (
        patch.dict(os.environ, {"GOOGLE_API_KEY": "secret-value"}, clear=True),
        patch("llmswap.best_answer.load_customer_env"),
        patch("llmswap.app.get_config", return_value=config),
        patch(
            "llmswap.provider_platform.transport.SyncHTTPTransport.request",
            side_effect=RuntimeError("offline"),
        ),
    ):
        assert cmd_providers(args) == 0

    output = json.loads(capsys.readouterr().out)
    gemini = next(row for row in output["providers"] if row[0] == "GEMINI")
    assert gemini[2] == "✅ CONFIGURED"
    assert gemini[3] == ""
    assert "secret-value" not in json.dumps(output)
