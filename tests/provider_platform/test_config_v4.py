"""Schema-v4 configuration migration and secret-safety tests."""

import os
import stat
from pathlib import Path

import pytest
import yaml

from llmswap.config import LLMSwapConfig
from llmswap.exceptions import ConfigurationError
from llmswap.provider_registry import PROVIDER_SPECS, get_provider_names

FIXTURES = Path(__file__).parent / "fixtures"
LEGACY_FIXTURES = (
    "config_v55.yaml",
    "config_v56.yaml",
    "config_v57.yaml",
    "config_v6rc.yaml",
)


def assert_contains(actual, expected):
    """Assert defaults were added without changing explicit nested values."""
    for key, expected_value in expected.items():
        assert key in actual
        if isinstance(expected_value, dict):
            assert_contains(actual[key], expected_value)
        else:
            assert actual[key] == expected_value


@pytest.mark.parametrize("fixture_name", LEGACY_FIXTURES)
def test_real_shaped_legacy_configs_migrate_without_losing_choices(
    tmp_path, fixture_name
):
    source = FIXTURES / fixture_name
    original_text = source.read_text()
    original = yaml.safe_load(original_text)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(original_text)

    config = LLMSwapConfig(str(config_path))

    assert config.get("config_version") == 4
    assert config.get("provider.default") == original["provider"]["default"]
    for provider, model in original["provider"]["models"].items():
        assert config.get(f"provider.models.{provider}") == model
    if original["config_version"] == 3:
        # A current v3 fallback order is an explicit user policy. The v4
        # migration must not silently broaden it.
        assert (
            config.get("provider.fallback_order")
            == original["provider"]["fallback_order"]
        )
    else:
        # Historical v3 migration behavior remains intact for older schemas.
        original_order = original["provider"]["fallback_order"]
        assert (
            config.get("provider.fallback_order")[: len(original_order)]
            == original_order
        )

    for section in ("output", "performance", "chat", "security", "catalog"):
        if section in original:
            assert_contains(config.get(section), original[section])

    backup = tmp_path / "config.yaml.pre-v4.bak"
    assert backup.read_text() == original_text
    if os.name != "nt":
        assert stat.S_IMODE(backup.stat().st_mode) == 0o600


def test_v4_adds_compatible_builtin_deployments_and_safe_catalog_defaults(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "config_version": 3,
                "provider": {
                    "default": "openai",
                    "fallback_order": ["openai", "ollama"],
                    "models": {
                        "openai": "my-openai-model",
                        "ollama": "my-local-model:latest",
                    },
                },
            },
            sort_keys=False,
        )
    )

    config = LLMSwapConfig(str(config_path))
    deployments = config.get("deployments")

    assert list(deployments) == get_provider_names()
    for name, spec in PROVIDER_SPECS.items():
        assert deployments[name]["provider"] == name
        assert deployments[name]["routing_owner"] == "llmswap"
        assert deployments[name]["trust_mode"] == (
            "loopback" if spec.is_local else "public"
        )
        if spec.env_key:
            assert deployments[name]["credential_env"] == spec.env_key
        else:
            assert "credential_env" not in deployments[name]

    assert config.get("catalog.remote_enabled") is False
    assert config.get("catalog.discovery_enabled") is False
    assert config.get("provider.models.openai") == "my-openai-model"
    assert config.get("provider.models.ollama") == "my-local-model:latest"


def test_existing_user_deployment_and_catalog_choices_survive(tmp_path):
    source = FIXTURES / "config_v6rc.yaml"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(source.read_text())

    config = LLMSwapConfig(str(config_path))

    assert config.get("deployments.company-proxy") == {
        "provider": "openai",
        "credential_env": "COMPANY_LLM_KEY",
        "routing_owner": "upstream",
        "region": "ap-south",
    }
    assert config.get("catalog.remote_enabled") is True
    assert config.get("catalog.discovery_enabled") is False


def test_same_named_user_deployment_is_not_filled_from_builtin_defaults(tmp_path):
    config_path = tmp_path / "config.yaml"
    user_deployment = {
        "provider": "openai",
        "credential_env": "COMPANY_OPENAI_KEY",
        "routing_owner": "upstream",
        "trust_mode": "public",
        "region": "customer-region",
    }
    config_path.write_text(
        yaml.safe_dump(
            {
                "config_version": 3,
                "deployments": {"openai": user_deployment},
            }
        )
    )

    config = LLMSwapConfig(str(config_path))

    assert config.get("deployments.openai") == user_deployment


def test_migration_is_idempotent_and_valid_v4_load_does_not_rewrite(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text((FIXTURES / "config_v6rc.yaml").read_text())

    LLMSwapConfig(str(config_path))
    migrated_bytes = config_path.read_bytes()
    backup = tmp_path / "config.yaml.pre-v4.bak"
    backup_bytes = backup.read_bytes()

    LLMSwapConfig(str(config_path))

    assert config_path.read_bytes() == migrated_bytes
    assert backup.read_bytes() == backup_bytes

    # A valid v4 file is also left byte-for-byte untouched just by loading it.
    custom_v4_path = tmp_path / "custom-v4.yaml"
    custom_v4_text = "config_version: 4\nprovider:\n  default: auto\n"
    custom_v4_path.write_text(custom_v4_text)
    LLMSwapConfig(str(custom_v4_path))
    assert custom_v4_path.read_text() == custom_v4_text
    assert not (tmp_path / "custom-v4.yaml.pre-v4.bak").exists()


def test_migration_uses_credential_names_not_environment_values(tmp_path, monkeypatch):
    secret_canary = "sk-live-secret-canary-must-not-be-written"
    monkeypatch.setenv("OPENAI_API_KEY", secret_canary)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("config_version: 3\nprovider:\n  default: openai\n")

    LLMSwapConfig(str(config_path))

    saved = config_path.read_text()
    assert secret_canary not in saved
    assert "credential_env: OPENAI_API_KEY" in saved


@pytest.mark.parametrize("secret_key", ["api_key", "token", "password", "secret"])
def test_deployment_secret_values_are_never_serialized(tmp_path, secret_key):
    config_path = tmp_path / "config.yaml"
    config = LLMSwapConfig(str(config_path))
    before = config_path.read_bytes()

    with pytest.raises(ConfigurationError, match="use credential_env"):
        config.set(f"deployments.openai.{secret_key}", "secret-canary")

    assert config_path.read_bytes() == before
    assert config.get(f"deployments.openai.{secret_key}") is None


def test_credential_env_must_be_an_environment_variable_name(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "config_version": 4,
                "deployments": {
                    "unsafe": {
                        "provider": "openai",
                        "credential_env": "sk-secret-value",
                    }
                },
            }
        )
    )

    with pytest.raises(ConfigurationError, match="environment variable name"):
        LLMSwapConfig(str(config_path))


def test_get_returns_a_copy_so_mutation_cannot_inject_a_deployment_secret(tmp_path):
    config = LLMSwapConfig(str(tmp_path / "config.yaml"))
    config.get("deployments.openai")["authorization"] = "Bearer secret-canary"
    export_path = tmp_path / "export.yaml"

    config.export_config(str(export_path))

    exported = yaml.safe_load(export_path.read_text())
    assert "authorization" not in exported["deployments"]["openai"]


@pytest.mark.parametrize(
    "secret_mapping",
    [
        {"headers": {"Authorization": "Bearer secret-canary"}},
        {"options": {"client_secret": "secret-canary"}},
        {"options": [{"access-token": "secret-canary"}]},
        {"apiKey": "secret-canary"},
    ],
)
def test_nested_or_variant_secret_fields_are_rejected(tmp_path, secret_mapping):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "config_version": 4,
                "deployments": {"unsafe": {"provider": "openai", **secret_mapping}},
            }
        )
    )

    with pytest.raises(ConfigurationError, match="use credential_env"):
        LLMSwapConfig(str(config_path))


def test_failed_secret_import_does_not_replace_usable_in_memory_config(tmp_path):
    config = LLMSwapConfig(str(tmp_path / "config.yaml"))
    before = config.get("deployments.openai").copy()
    unsafe_import = tmp_path / "unsafe.yaml"
    unsafe_import.write_text(
        yaml.safe_dump(
            {
                "config_version": 4,
                "deployments": {
                    "openai": {
                        "provider": "openai",
                        "api_key": "secret-canary",
                    }
                },
            }
        )
    )

    with pytest.raises(ConfigurationError, match="use credential_env"):
        config.import_config(str(unsafe_import))

    assert config.get("deployments.openai") == before


def test_failed_unset_does_not_mutate_deployment(tmp_path):
    config = LLMSwapConfig(str(tmp_path / "config.yaml"))
    before = config.get("deployments.openai").copy()

    with pytest.raises(ConfigurationError, match="provider"):
        config.unset("deployments.openai.provider")

    assert config.get("deployments.openai") == before
