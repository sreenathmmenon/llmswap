"""
Dynamic model configuration for LLMSwap Web UI.

Allows users to customize available models via:
1. Default models (built-in, December 2026)
2. Synced catalog cache (~/.llmswap/catalog_cache.json)
3. Config file (~/.llmswap/models.json)
4. Environment variables (LLMSWAP_CUSTOM_MODELS, LLMSWAP_<PROVIDER>_MODEL)

Copyright (c) 2025 Sreenath M Menon
Licensed under the MIT License
"""

from __future__ import annotations

import json
import math
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

from ..catalog import get_builtin_catalog_models_for_web
from ..private_storage import atomic_write_text, ensure_private_dir
from ..provider_registry import get_provider_names

MAX_CUSTOM_PROVIDERS = 64
MAX_MODELS_PER_PROVIDER = 1_000
MAX_MODEL_FIELD_CHARS = 2_048
MAX_CATALOG_FILE_BYTES = 4 * 1024 * 1024
MAX_PRICE_PER_MILLION = 1_000_000.0

# Sourced from core llmswap.catalog so core never depends on llmswap.web.
DEFAULT_MODELS = get_builtin_catalog_models_for_web()


def _canonical_provider(provider: str) -> str:
    normalized = provider.strip().lower()
    return "gemini" if normalized == "google" else normalized


def _catalog_provider(provider: str) -> str | None:
    """Return a supported catalog key; catalog entries are model, not adapter, extensions."""

    if (
        not isinstance(provider, str)
        or not provider
        or provider != provider.strip()
        or len(provider) > 128
    ):
        return None
    canonical = _canonical_provider(provider)
    if canonical not in set(get_provider_names()):
        return None
    return "google" if canonical == "gemini" else canonical


def resolve_model_target(target: str) -> tuple[str, str]:
    """Resolve ``provider:model`` or one unambiguous legacy model ID."""

    if not isinstance(target, str) or not target or target != target.strip():
        raise ValueError("Model target must be a non-empty string")
    if len(target) > MAX_MODEL_FIELD_CHARS:
        raise ValueError("Model target is too long")

    provider_prefix, separator, explicit_model = target.partition(":")
    known_providers = {
        _canonical_provider(provider) for provider in get_available_models()
    }
    explicit_provider = _canonical_provider(provider_prefix)
    if separator and explicit_provider in known_providers and explicit_model:
        return explicit_provider, explicit_model

    matches = []
    for catalog_provider, models in get_available_models().items():
        provider = _canonical_provider(catalog_provider)
        if any(model["id"] == target for model in models):
            matches.append(provider)
    matches = list(dict.fromkeys(matches))
    if len(matches) == 1:
        return matches[0], target
    if len(matches) > 1:
        choices = ", ".join(f"{provider}:{target}" for provider in matches)
        raise ValueError(f"Model ID is ambiguous; use one of: {choices}")

    lowered = target.lower()
    prefixes = {
        "claude": "anthropic",
        "gemini": "gemini",
        "grok": "xai",
        "sonar": "perplexity",
        "command": "cohere",
        "sarvam": "sarvam",
        "ibm/": "watsonx",
        "gpt": "openai",
        "o1": "openai",
        "o3": "openai",
        "o4": "openai",
    }
    for prefix, provider in prefixes.items():
        if lowered.startswith(prefix):
            return provider, target
    return "ollama", target


def get_model_provider(model_id: str) -> str:
    """Resolve a built-in model ID to the llmswap provider name.

    Exact catalog lookup is important for IDs such as ``openai/gpt-oss-120b``:
    the same model family can be served by Groq or watsonx, so substring-based
    routing alone is ambiguous. Custom models should be passed with an explicit
    provider.
    """
    return resolve_model_target(model_id)[0]


def get_config_path() -> Path:
    """Get path to user config file."""
    config_dir = Path.home() / ".llmswap"
    ensure_private_dir(config_dir)
    return config_dir / "models.json"


def load_custom_models() -> Dict[str, List[Dict]]:
    """Load custom models from config file."""
    config_path = get_config_path()

    if not config_path.exists():
        return {}

    try:
        if config_path.stat().st_size > MAX_CATALOG_FILE_BYTES:
            print("Warning: Custom model catalog exceeds the size limit")
            return {}
        with open(config_path, "r") as f:
            value = json.load(f)
            return value if isinstance(value, dict) else {}
    except (json.JSONDecodeError, IOError) as e:
        print(f"Warning: Could not load custom models: {e}")
        return {}


def load_env_models() -> List[Dict]:
    """Load custom models from environment variable."""
    env_models = os.getenv("LLMSWAP_CUSTOM_MODELS")

    if not env_models:
        return []

    try:
        value = json.loads(env_models)
        return value if isinstance(value, list) else []
    except json.JSONDecodeError as e:
        print(f"Warning: Invalid LLMSWAP_CUSTOM_MODELS format: {e}")
        return []


def _validated_model(provider: str, model: object, *, custom: bool) -> Dict | None:
    catalog_provider = _catalog_provider(provider)
    if catalog_provider is None:
        return None
    if not isinstance(model, dict):
        return None
    model_id = model.get("id")
    if (
        not isinstance(model_id, str)
        or not model_id
        or model_id != model_id.strip()
        or len(model_id) > MAX_MODEL_FIELD_CHARS
    ):
        return None
    record: Dict[str, Any] = {"id": model_id}
    for field in ("name", "description", "status"):
        value = model.get(field)
        if value is not None and (
            not isinstance(value, str) or len(value) > MAX_MODEL_FIELD_CHARS
        ):
            return None
        if value is not None:
            record[field] = value
    if model.get("featured") is not None:
        if not isinstance(model["featured"], bool):
            return None
        record["featured"] = model["featured"]
    pricing_present = "pricing" in model
    pricing = model.get("pricing", {"input": 0, "output": 0})
    if not isinstance(pricing, dict):
        return None
    clean_pricing = {}
    for field in ("input", "output"):
        try:
            price = float(pricing.get(field, 0) or 0)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(price) or not 0 <= price <= MAX_PRICE_PER_MILLION:
            return None
        clean_pricing[field] = price
    record["pricing"] = clean_pricing
    pricing_known = model.get("pricing_known", pricing_present or not custom)
    if not isinstance(pricing_known, bool):
        return None
    record["pricing_known"] = pricing_known
    canonical = _canonical_provider(catalog_provider)
    record["provider"] = canonical
    record["target"] = f"{canonical}:{model_id}"
    if custom:
        record["custom"] = True
    return record


def merge_models(base: Dict, custom: Dict) -> Dict:
    """Merge without mutating inputs; later records replace same-provider IDs."""

    result: Dict[str, List[Dict]] = {}
    for source, is_custom in ((base, False), (custom, True)):
        if not isinstance(source, dict):
            continue
        for provider, models in list(source.items())[:MAX_CUSTOM_PROVIDERS]:
            if not isinstance(provider, str) or not isinstance(models, list):
                continue
            catalog_provider = _catalog_provider(provider)
            if catalog_provider is None:
                continue
            bucket = result.setdefault(catalog_provider, [])
            positions = {model["id"]: index for index, model in enumerate(bucket)}
            for raw_model in models[:MAX_MODELS_PER_PROVIDER]:
                model = _validated_model(catalog_provider, raw_model, custom=is_custom)
                if model is None:
                    continue
                position = positions.get(model["id"])
                if position is None:
                    positions[model["id"]] = len(bucket)
                    bucket.append(model)
                else:
                    bucket[position] = model
    return result


def get_available_models() -> Dict[str, List[Dict]]:
    """
    Get all available models.

    Priority:
    1. Start with DEFAULT_MODELS (August 2026 audit)
    2. Load custom models from ~/.llmswap/models.json
    3. Load custom models from LLMSWAP_CUSTOM_MODELS env var
    4. Merge all together

    Returns:
        Dict mapping provider name to list of model configs
    """
    models = merge_models(DEFAULT_MODELS, {})

    # Load from config file
    custom_file = load_custom_models()
    if custom_file:
        models = merge_models(models, custom_file)

    # Load from environment
    env_models = load_env_models()
    if env_models:
        # Group env models by provider
        env_by_provider: Dict[str, List[Dict]] = {}
        for model in env_models[: MAX_CUSTOM_PROVIDERS * MAX_MODELS_PER_PROVIDER]:
            if not isinstance(model, dict):
                continue
            provider = model.get("provider", "custom")
            if not isinstance(provider, str):
                continue
            if provider not in env_by_provider:
                env_by_provider[provider] = []
            env_by_provider[provider].append(model)

        models = merge_models(models, env_by_provider)

    return models


def save_custom_model(provider: str, model: Dict):
    """
    Save a custom model to config file.

    Args:
        provider: Provider name (e.g., "openai", "custom")
        model: Model configuration dict
    """
    catalog_provider = _catalog_provider(provider)
    if catalog_provider is None:
        raise ValueError("Invalid provider name")
    validated = _validated_model(catalog_provider, model, custom=True)
    if validated is None:
        raise ValueError("Invalid custom model record")
    config_path = get_config_path()

    # Load existing through the same bounded parser used by the Arena.
    models = load_custom_models()
    if not isinstance(models, dict):
        models = {}

    # Add new model
    if catalog_provider not in models or not isinstance(models[catalog_provider], list):
        models[catalog_provider] = []

    stored = {
        key: deepcopy(value)
        for key, value in validated.items()
        if key not in {"provider", "target"}
    }
    stored["custom"] = True
    models[catalog_provider] = [
        item
        for item in models[catalog_provider]
        if isinstance(item, dict) and item.get("id") != stored["id"]
    ]
    models[catalog_provider].append(stored)

    # Save
    atomic_write_text(config_path, json.dumps(models, indent=2))


def remove_custom_model(provider: str, model_id: str) -> bool:
    """
    Remove a custom model from config file.

    Args:
        provider: Provider name
        model_id: Model ID to remove

    Returns:
        True if removed, False if not found
    """
    catalog_provider = _catalog_provider(provider)
    if catalog_provider is None or not isinstance(model_id, str) or not model_id:
        return False
    config_path = get_config_path()

    if not config_path.exists():
        return False

    models = load_custom_models()

    if (
        not isinstance(models, dict)
        or catalog_provider not in models
        or not isinstance(models[catalog_provider], list)
    ):
        return False

    # Remove model
    original_len = len(models[catalog_provider])
    models[catalog_provider] = [
        model
        for model in models[catalog_provider]
        if not isinstance(model, dict) or model.get("id") != model_id
    ]

    if len(models[catalog_provider]) == original_len:
        return False  # Not found

    # Save
    atomic_write_text(config_path, json.dumps(models, indent=2))

    return True


def get_featured_models() -> List[Dict]:
    """Get list of featured models (shown by default in UI)."""
    all_models = get_available_models()
    featured = []

    for provider, models in all_models.items():
        for model in models:
            if model.get("featured"):
                featured.append(deepcopy(model))

    return featured


def get_model_pricing(model_id: str) -> Dict[str, float]:
    """
    Get pricing for a specific model.

    Args:
        model_id: Model identifier

    Returns:
        Dict with 'input' and 'output' pricing per 1M tokens
    """
    info = get_model_pricing_info(model_id)
    return {"input": info["input"], "output": info["output"]}


def get_model_pricing_info(model_id: str) -> Dict[str, float | bool]:
    """Return rates plus whether the catalog has authoritative pricing.

    Unknown pricing is deliberately distinct from a known zero price such as a
    local Ollama model.
    """

    try:
        wanted_provider, wanted_model = resolve_model_target(model_id)
    except ValueError:
        return {"input": 0.0, "output": 0.0, "known": False}
    for provider, models in get_available_models().items():
        if _canonical_provider(provider) != wanted_provider:
            continue
        for model in models:
            if model["id"] == wanted_model:
                pricing = deepcopy(model.get("pricing", {"input": 0, "output": 0}))
                return {
                    "input": float(pricing.get("input", 0) or 0),
                    "output": float(pricing.get("output", 0) or 0),
                    "known": bool(model.get("pricing_known", True)),
                }

    # Default pricing if not found
    return {"input": 0.0, "output": 0.0, "known": False}
