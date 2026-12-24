"""Configuration migrations for provider defaults."""

import os
import stat

import pytest
import yaml

from llmswap.config import LLMSwapConfig


def test_legacy_defaults_migrate_and_custom_choices_survive(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "provider": {
                    "default": "openai",
                    "fallback_order": ["anthropic", "openai", "gemini"],
                    "models": {
                        "openai": "gpt-4o-mini",
                        "gemini": "gemini-2.0-flash-exp",
                        "perplexity": "sonar",
                        "ollama": "granite-code:8b",
                        "sarvam": "sarvam-m",
                    },
                }
            }
        )
    )

    config = LLMSwapConfig(str(config_path))

    assert config.get("config_version") == 4
    assert config.get("provider.models.openai") == "gpt-6-sol"
    assert config.get("provider.models.gemini") == "gemini-3.8-flash"
    assert config.get("provider.models.sarvam") == "sarvam-105b"
    assert config.get("provider.models.perplexity") == "sonar"
    assert config.get("provider.models.ollama") == "granite-code:8b"
    assert set(config.get("provider.fallback_order")) == {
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
    assert config.get("output.permissions") == "600"
    assert config.get("security.data_policy") == "balanced"
    assert config.get("security.mcp.approve_tools") is True
    assert (tmp_path / "config.yaml.pre-v4.bak").exists()


def test_v2_config_is_securely_migrated_without_changing_custom_model(tmp_path):
    config_path = tmp_path / "config.yaml"
    original = {
        "config_version": 2,
        "provider": {"models": {"openai": "my-custom-model"}},
    }
    config_path.write_text(yaml.safe_dump(original))

    config = LLMSwapConfig(str(config_path))

    assert config.get("provider.models.openai") == "my-custom-model"
    assert config.get("config_version") == 4
    assert config.get("output.permissions") == "600"
    assert (tmp_path / "config.yaml.pre-v4.bak").exists()


def test_merge_import_preserves_current_values_and_replaces_deployment_atomically(
    tmp_path,
):
    config_path = tmp_path / "config.yaml"
    config = LLMSwapConfig(str(config_path))
    config.set("provider.default", "openai")
    config.set("chat.context_limit", 17)
    config.set(
        "deployments.custom",
        {
            "provider": "openai",
            "base_url": "https://old.example/v1",
            "credential_env": "OPENAI_API_KEY",
            "trust_mode": "public",
            "routing_owner": "llmswap",
        },
    )

    imported_path = tmp_path / "fragment.yaml"
    imported_path.write_text(
        yaml.safe_dump(
            {
                "chat": {"context_limit": 23},
                "deployments": {
                    "custom": {
                        "provider": "openai",
                        "trust_mode": "public",
                        "routing_owner": "llmswap",
                    }
                },
            }
        )
    )

    config.import_config(str(imported_path), merge=True)

    assert config.get("provider.default") == "openai"
    assert config.get("chat.context_limit") == 23
    assert config.get("deployments.custom.provider") == "openai"
    assert config.get("deployments.custom.base_url") is None
    assert config.get("deployments.custom.credential_env") is None


def test_config_reads_return_defensive_copies(tmp_path):
    config = LLMSwapConfig(str(tmp_path / "config.yaml"))

    provider = config.get("provider")
    provider["default"] = "mutated"
    section = config.get_section("chat")
    section["context_limit"] = -1
    everything = config.list_all()
    everything["security"]["data_policy"] = "off"

    assert config.get("provider.default") == "auto"
    assert config.get("chat.context_limit") == 50
    assert config.get("security.data_policy") == "balanced"


def test_config_export_preserves_existing_parent_permissions(tmp_path):
    config = LLMSwapConfig(str(tmp_path / "private" / "config.yaml"))
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o755)
    if os.name != "nt":
        os.chmod(shared, 0o755)
    exported = shared / "config.yaml"

    config.export_config(str(exported))

    assert exported.exists()
    if os.name != "nt":
        assert stat.S_IMODE(shared.stat().st_mode) == 0o755
        assert stat.S_IMODE(exported.stat().st_mode) == 0o600


@pytest.mark.parametrize("schema_version", [0, 1, 2])
def test_supported_v5_config_generations_migrate_to_v6(tmp_path, schema_version):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "config_version": schema_version,
                "provider": {"models": {"openai": "customer-model"}},
            }
        )
    )

    config = LLMSwapConfig(str(config_path))
    backup = tmp_path / "config.yaml.pre-v4.bak"

    assert config.get("config_version") == 4
    assert config.get("provider.models.openai") == "customer-model"
    if os.name != "nt":
        assert stat.S_IMODE(config_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(backup.stat().st_mode) == 0o600
