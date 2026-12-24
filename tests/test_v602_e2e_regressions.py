"""Regression tests for live end-user bugs fixed in v6.0.2."""

import json
import os
from unittest.mock import MagicMock, Mock, patch

import pytest

from llmswap.app import main as cli_main
from llmswap.capabilities import adapt_anthropic_sdk_kwargs, build_anthropic_kwargs
from llmswap.doctor import diagnose
from llmswap.exceptions import ConfigurationError
from llmswap.response import LLMResponse
from llmswap.security import validate_network_address
from llmswap.verification import verify_provider


def test_adapt_anthropic_sdk_kwargs_routes_unsupported_kwargs_into_extra_body():
    def legacy_create(model, max_tokens, messages, thinking=None, extra_body=None):
        return (model, max_tokens, messages, thinking, extra_body)

    def modern_create(
        model,
        max_tokens,
        messages,
        thinking=None,
        output_config=None,
        extra_body=None,
    ):
        return (model, max_tokens, messages, thinking, output_config, extra_body)

    built = build_anthropic_kwargs(
        reasoning_effort="low",
        provider_options={"future_flag": True},
    )
    payload = {
        "model": "claude-sonnet-5-6",
        "messages": [{"role": "user", "content": "hi"}],
        **built,
    }

    adapted_legacy = adapt_anthropic_sdk_kwargs(legacy_create, payload)
    assert "output_config" not in adapted_legacy
    assert "future_flag" not in adapted_legacy
    assert adapted_legacy["thinking"] == {"type": "adaptive"}
    assert adapted_legacy["extra_body"] == {
        "output_config": {"effort": "low"},
        "future_flag": True,
    }

    adapted_modern = adapt_anthropic_sdk_kwargs(modern_create, payload)
    assert adapted_modern["output_config"] == {"effort": "low"}
    assert adapted_modern["extra_body"] == {"future_flag": True}


def test_ipv6_loopback_explicit_allowed_while_rebinding_and_reserved_stay_blocked():
    # Explicit loopback (e.g. localhost -> ::1 on macOS/IPv6) must be allowed.
    validate_network_address(
        "::1",
        allow_private_network=True,
        explicit_loopback=True,
        context="provider",
    )

    # Implicit loopback resolution (DNS rebinding) must still fail closed.
    with pytest.raises(ValueError, match="loopback"):
        validate_network_address(
            "::1",
            allow_private_network=True,
            explicit_loopback=False,
            context="provider",
        )

    # Unspecified, IMDS, link-local, and non-loopback reserved ranges remain blocked.
    for blocked in ("::", "fe80::1", "fd00:ec2::254", "240.0.0.1"):
        with pytest.raises(ValueError):
            validate_network_address(
                blocked,
                allow_private_network=True,
                explicit_loopback=True,
                context="provider",
            )


def test_doctor_recommends_exact_extra_and_does_not_mislabel_missing_sdk_as_invalid_key():
    fake_config = Mock()
    fake_config.validate.return_value = []
    fake_config.get.return_value = {}
    fake_config.config_path = "/tmp/llmswap-test-config.yaml"

    def fake_module_available(module_name: str) -> bool:
        return module_name == "httpx"

    with (
        patch.dict(
            os.environ, {"ANTHROPIC_API_KEY": "placeholder-test-val"}, clear=True
        ),
        patch("llmswap.doctor._load_env_files", return_value=[]),
        patch("llmswap.doctor.get_config", return_value=fake_config),
        patch("llmswap.doctor._module_available", side_effect=fake_module_available),
        patch("llmswap.doctor.shutil.which", return_value="/usr/local/bin/llmswap"),
        patch("llmswap.verification.verify_provider") as verify_mock,
    ):
        report = diagnose(live=True, provider="anthropic")

    verify_mock.assert_not_called()
    assert report["providers"][0]["status"] == "sdk_missing"
    assert any("llmswap[anthropic]" in rec for rec in report["recommendations"])
    assert not any("Replace or rotate" in rec for rec in report["recommendations"])
    assert "placeholder-test-val" not in json.dumps(report)


def test_verify_provider_classifies_missing_sdk_as_sdk_missing():
    with (
        patch.dict(
            os.environ, {"ANTHROPIC_API_KEY": "placeholder-test-val"}, clear=True
        ),
        patch(
            "llmswap.verification.LLMClient",
            side_effect=ConfigurationError(
                "anthropic package not installed. Run: pip install llmswap[anthropic]"
            ),
        ),
    ):
        result = verify_provider("anthropic", timeout=3)

    assert result["status"] == "sdk_missing"
    assert "placeholder-test-val" not in json.dumps(result)


def test_ask_cli_accepts_model_flag_and_forwards_to_client(capsys):
    fake_client = MagicMock()
    fake_client.query.return_value = LLMResponse(
        content="PONG", provider="openai", model="gpt-6-luna"
    )
    with (
        patch("llmswap.app.LLMClient", return_value=fake_client) as mock_cls,
        patch(
            "sys.argv",
            ["llmswap", "--provider", "openai", "ask", "--model", "@fast", "Ping"],
        ),
    ):
        rc = cli_main()

    assert rc == 0
    assert capsys.readouterr().out.strip() == "PONG"
    assert mock_cls.call_args.kwargs["provider"] == "openai"
    assert mock_cls.call_args.kwargs["model"] == "@fast"


def test_runtime_discovery_active_cache_does_not_mask_builtin_deprecation(tmp_path):
    from llmswap.catalog import check_model_lifecycle

    cache_file = tmp_path / "catalog_cache.json"
    cache_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "providers": {
                    "openai": {
                        "models": {
                            "gpt-4o": {
                                "id": "gpt-4o",
                                "status": "active",
                                "source": "runtime_discovery",
                            }
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    info = check_model_lifecycle("openai", "gpt-4o", cache_path=cache_file)
    assert info.status == "deprecated"
    assert info.replacement == "gpt-6-sol"
