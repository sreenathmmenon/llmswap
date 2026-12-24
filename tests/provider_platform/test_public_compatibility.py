"""Golden public contracts captured before the provider-platform refactor."""

import inspect
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import yaml

from llmswap.async_client import AsyncLLMClient
from llmswap.client import LLMClient
from llmswap.config import LLMSwapConfig
from llmswap.provider_registry import (
    DEFAULT_PROVIDER_MODELS,
    PROVIDER_SPECS,
    get_provider_names,
)

FIXTURES = Path(__file__).with_name("fixtures")
REQUIRED = "<required>"


def _parameters(callable_object):
    """Return stable signature data without freezing annotations/reprs."""
    result = []
    for parameter in inspect.signature(callable_object).parameters.values():
        if parameter.name == "self":
            continue
        default = (
            REQUIRED
            if parameter.default is inspect.Parameter.empty
            else parameter.default
        )
        result.append((parameter.name, parameter.kind.name, default))
    return result


def test_provider_registry_metadata_matches_v6rc1_golden_fixture():
    expected = json.loads(
        (FIXTURES / "provider_registry_v6rc1.json").read_text(encoding="utf-8")
    )

    actual = {name: asdict(spec) for name, spec in PROVIDER_SPECS.items()}

    assert actual == expected
    assert get_provider_names() == list(expected)
    assert DEFAULT_PROVIDER_MODELS == {
        name: spec["default_model"] for name, spec in expected.items()
    }


def test_current_provider_classes_remain_directly_importable_with_signatures():
    from llmswap import async_providers, providers

    ordinary = [
        ("api_key", "POSITIONAL_OR_KEYWORD", None),
        ("model", "POSITIONAL_OR_KEYWORD", None),
    ]
    watsonx = [
        ("api_key", "POSITIONAL_OR_KEYWORD", REQUIRED),
        ("model", "POSITIONAL_OR_KEYWORD", None),
        ("project_id", "POSITIONAL_OR_KEYWORD", None),
        ("url", "POSITIONAL_OR_KEYWORD", "https://eu-de.ml.cloud.ibm.com"),
    ]
    ollama = [
        ("model", "POSITIONAL_OR_KEYWORD", None),
        ("url", "POSITIONAL_OR_KEYWORD", "http://localhost:11434"),
    ]

    for name, spec in PROVIDER_SPECS.items():
        sync_class = getattr(providers, spec.sync_class)
        async_class = getattr(async_providers, spec.async_class)
        expected = (
            watsonx if name == "watsonx" else ollama if name == "ollama" else ordinary
        )

        assert inspect.isclass(sync_class)
        assert inspect.isclass(async_class)
        assert _parameters(sync_class) == expected
        assert _parameters(async_class) == expected


def test_llm_client_constructor_signature_is_backward_compatible():
    assert _parameters(LLMClient) == [
        ("provider", "POSITIONAL_OR_KEYWORD", "auto"),
        ("model", "POSITIONAL_OR_KEYWORD", None),
        ("api_key", "POSITIONAL_OR_KEYWORD", None),
        ("fallback", "POSITIONAL_OR_KEYWORD", True),
        ("cache_enabled", "POSITIONAL_OR_KEYWORD", False),
        ("cache_ttl", "POSITIONAL_OR_KEYWORD", 3600),
        ("cache_max_size_mb", "POSITIONAL_OR_KEYWORD", 100),
        ("analytics_enabled", "POSITIONAL_OR_KEYWORD", False),
        ("workspace_enabled", "POSITIONAL_OR_KEYWORD", False),
        ("data_policy", "POSITIONAL_OR_KEYWORD", None),
    ]


def test_async_llm_client_constructor_signature_is_backward_compatible():
    assert _parameters(AsyncLLMClient) == [
        ("provider", "POSITIONAL_OR_KEYWORD", "auto"),
        ("model", "POSITIONAL_OR_KEYWORD", None),
        ("api_key", "POSITIONAL_OR_KEYWORD", None),
        ("fallback", "POSITIONAL_OR_KEYWORD", True),
        ("log_file", "POSITIONAL_OR_KEYWORD", None),
        ("log_level", "POSITIONAL_OR_KEYWORD", "info"),
        ("cache_enabled", "POSITIONAL_OR_KEYWORD", False),
        ("cache_ttl", "POSITIONAL_OR_KEYWORD", 3600),
        ("cache_max_size_mb", "POSITIONAL_OR_KEYWORD", 100),
        ("workspace_enabled", "POSITIONAL_OR_KEYWORD", False),
        ("data_policy", "POSITIONAL_OR_KEYWORD", None),
    ]


def test_full_v3_config_shape_is_preserved_when_loaded_or_migrated(tmp_path):
    source = FIXTURES / "config_v3.yaml"
    config_path = tmp_path / "config.yaml"
    shutil.copyfile(source, config_path)
    original = config_path.read_bytes()
    expected = yaml.safe_load(source.read_text(encoding="utf-8"))

    config = LLMSwapConfig(str(config_path))

    assert expected["config_version"] == 3
    assert config.get("config_version") == LLMSwapConfig.CONFIG_VERSION
    for section in (
        "provider",
        "output",
        "chat",
        "performance",
        "security",
        "cli",
        "integrations",
        "aliases",
        "advanced",
    ):
        assert config.get_section(section) == expected[section]

    if LLMSwapConfig.CONFIG_VERSION == 3:
        assert config_path.read_bytes() == original
        assert not (tmp_path / "config.yaml.pre-v3.bak").exists()
    else:
        backup = tmp_path / f"config.yaml.pre-v{LLMSwapConfig.CONFIG_VERSION}.bak"
        assert backup.read_bytes() == original
