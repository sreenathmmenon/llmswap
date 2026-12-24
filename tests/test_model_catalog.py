"""Regression tests for stable model identity and catalog merging."""

from copy import deepcopy

import pytest

from llmswap.provider_registry import DEFAULT_PROVIDER_MODELS
from llmswap.web import models as catalog
from llmswap.web.models import DEFAULT_MODELS, get_model_provider


def _model_ids(provider):
    catalog_provider = "google" if provider == "gemini" else provider
    return {model["id"] for model in DEFAULT_MODELS[catalog_provider]}


def test_every_provider_default_is_in_web_catalog():
    for provider, model in DEFAULT_PROVIDER_MODELS.items():
        assert model in _model_ids(provider), (provider, model)


def test_retired_models_are_not_built_in():
    all_ids = {
        model["id"]
        for provider_models in DEFAULT_MODELS.values()
        for model in provider_models
    }
    retired = {
        "claude-sonnet-4-20250514",
        "claude-opus-4-20250514",
        "gemini-3-pro-preview",
        "ibm/granite-3-3-8b-instruct",
        "mixtral-8x7b-32768",
        "command-r",
        "sarvam-m",
    }
    assert all_ids.isdisjoint(retired)


def test_shared_gpt_oss_id_routes_to_groq():
    assert get_model_provider("openai/gpt-oss-120b") == "groq"


def test_current_model_families_route_correctly():
    assert get_model_provider("gpt-5.6") == "openai"
    assert get_model_provider("claude-sonnet-5") == "anthropic"
    assert get_model_provider("gemini-3.6-flash") == "gemini"
    assert get_model_provider("grok-4.5") == "xai"
    assert get_model_provider("ibm/granite-4-h-small") == "watsonx"
    assert get_model_provider("qwen3.5:9b") == "ollama"


def test_catalog_reads_are_idempotent_and_do_not_mutate_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("LLMSWAP_CUSTOM_MODELS", raising=False)
    before = deepcopy(DEFAULT_MODELS)

    first = catalog.get_available_models()
    second = catalog.get_available_models()

    assert first == second
    assert DEFAULT_MODELS == before
    assert all(
        model["target"] == f"{model['provider']}:{model['id']}"
        for models in first.values()
        for model in models
    )


def test_merge_does_not_mutate_inputs_and_replaces_same_provider_id():
    base = {
        "openai": [
            {
                "id": "shared",
                "name": "Original",
                "pricing": {"input": 1, "output": 2},
            }
        ]
    }
    custom = {
        "openai": [
            {
                "id": "shared",
                "name": "Replacement",
                "pricing": {"input": 3, "output": 4},
            }
        ]
    }
    untouched_base = deepcopy(base)
    untouched_custom = deepcopy(custom)

    merged = catalog.merge_models(base, custom)

    assert base == untouched_base
    assert custom == untouched_custom
    assert len(merged["openai"]) == 1
    assert merged["openai"][0]["name"] == "Replacement"
    assert merged["openai"][0]["custom"] is True
    assert merged["openai"][0]["target"] == "openai:shared"


def test_catalog_rejects_unsafe_provider_names_and_drops_unknown_fields():
    merged = catalog.merge_models(
        {
            "bad:provider": [{"id": "ignored"}],
            "openai": [
                {
                    "id": "kept",
                    "name": "Safe",
                    "unexpected": {"huge": "not part of the public schema"},
                }
            ],
        },
        {},
    )
    assert "bad:provider" not in merged
    assert "unexpected" not in merged["openai"][0]
    assert "safe" not in merged


def test_duplicate_model_ids_require_explicit_provider(monkeypatch):
    duplicated = catalog.merge_models(
        {
            "openai": [{"id": "shared", "name": "A"}],
            "anthropic": [{"id": "shared", "name": "B"}],
        },
        {},
    )
    monkeypatch.setattr(catalog, "get_available_models", lambda: duplicated)

    with pytest.raises(ValueError, match="ambiguous"):
        catalog.resolve_model_target("shared")
    assert catalog.resolve_model_target("openai:shared") == ("openai", "shared")
    assert catalog.resolve_model_target("anthropic:shared") == ("anthropic", "shared")


def test_colon_in_ollama_model_is_not_mistaken_for_provider():
    assert catalog.resolve_model_target("qwen3.5:9b") == ("ollama", "qwen3.5:9b")


def test_provider_alias_is_canonical_in_targets():
    provider, model = catalog.resolve_model_target("gemini-3.6-flash")
    assert (provider, model) == ("gemini", "gemini-3.6-flash")
    google = catalog.get_available_models()["google"][0]
    assert google["provider"] == "gemini"
    assert google["target"].startswith("gemini:")


def test_google_and_gemini_custom_entries_share_one_identity():
    merged = catalog.merge_models(
        {"google": [{"id": "same", "name": "Built in"}]},
        {"gemini": [{"id": "same", "name": "Override"}]},
    )
    assert list(merged) == ["google"]
    assert len(merged["google"]) == 1
    assert merged["google"][0]["name"] == "Override"
    assert merged["google"][0]["target"] == "gemini:same"


def test_explicit_target_gets_provider_specific_pricing(monkeypatch):
    duplicated = catalog.merge_models(
        {
            "openai": [
                {"id": "shared", "name": "A", "pricing": {"input": 1, "output": 2}}
            ],
            "anthropic": [
                {"id": "shared", "name": "B", "pricing": {"input": 9, "output": 10}}
            ],
        },
        {},
    )
    monkeypatch.setattr(catalog, "get_available_models", lambda: duplicated)

    assert catalog.get_model_pricing("openai:shared") == {"input": 1, "output": 2}
    assert catalog.get_model_pricing("anthropic:shared") == {"input": 9, "output": 10}
    assert catalog.get_model_pricing("shared") == {"input": 0, "output": 0}


def test_featured_models_are_independent_copies(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    first = catalog.get_featured_models()
    assert first
    first[0]["name"] = "mutated"
    assert catalog.get_featured_models()[0]["name"] != "mutated"


def test_unknown_pricing_is_not_reported_as_free(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    cohere = catalog.get_model_pricing_info("cohere:command-a-plus-05-2026")
    ollama = catalog.get_model_pricing_info("ollama:qwen3.5:9b")
    missing = catalog.get_model_pricing_info("openai:not-in-catalog")
    assert cohere == {"input": 0.0, "output": 0.0, "known": False}
    assert ollama["known"] is True and ollama["input"] == 0
    assert missing["known"] is False


def test_custom_catalog_extends_models_only_for_supported_adapters():
    merged = catalog.merge_models(
        {},
        {
            "unimplemented": [{"id": "fictional"}],
            "openai": [{"id": "private-deployment"}],
        },
    )
    assert "unimplemented" not in merged
    assert merged["openai"][0]["pricing_known"] is False
