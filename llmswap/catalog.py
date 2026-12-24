"""Zero-trust dynamic model catalog, deprecation lifecycle, and opt-in live discovery.

Design invariants:
- Importing this module or resolving models NEVER triggers a network request.
- Model resolution follows strict layered precedence:
    explicit arg > environment override > user override > synced cache > built-in.
- Unknown/future model IDs are never rejected; regex family rules infer sensible
  capabilities so brand-new models work on Day 0 without a package update.
- Live discovery and remote catalog sync are strictly opt-in (``llmswap models sync``
  or ``sync_catalog()``), use the hardened DNS-pinned HTTP transport, enforce
  HTTPS + size caps, and write private ``0600`` atomic cache files.
"""

from __future__ import annotations

import json
import os
import re
import time
import warnings
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Optional

from .private_storage import atomic_write_text
from .provider_registry import (
    DEFAULT_PROVIDER_MODELS,
    PROVIDER_SPECS,
    get_provider_names,
    resolve_provider_api_key,
)

CATALOG_SCHEMA_VERSION = 1
MAX_CATALOG_BYTES = 4 * 1024 * 1024
DEFAULT_CACHE_TTL_SECONDS = 7 * 24 * 3600
DEFAULT_REMOTE_CATALOG_URL = "https://models.dev/api.json"

_WARNED_DEPRECATIONS: set[tuple[str, str]] = set()

# Canonical logical aliases that resolve without hardcoding static slugs in app code.
# Callers pass "@flagship", "@balanced", "@fast", "@reasoning", or "@latest".
SUPPORTED_TIER_ALIASES = frozenset(
    {"@flagship", "@balanced", "@fast", "@reasoning", "@latest"}
)


@dataclass(frozen=True)
class ModelCapabilities:
    """Normalized capability profile for one provider/model pair."""

    tools: bool = False
    reasoning: bool = False
    reasoning_levels: tuple[str, ...] = ()
    structured_outputs: bool = True
    vision: bool = False
    audio: bool = False
    prompt_caching: bool = False
    max_context_tokens: Optional[int] = None
    max_output_tokens: Optional[int] = None
    source: str = "built_in"

    def to_dict(self) -> dict[str, Any]:
        return {
            "tools": self.tools,
            "reasoning": self.reasoning,
            "reasoning_levels": list(self.reasoning_levels),
            "structured_outputs": self.structured_outputs,
            "vision": self.vision,
            "audio": self.audio,
            "prompt_caching": self.prompt_caching,
            "max_context_tokens": self.max_context_tokens,
            "max_output_tokens": self.max_output_tokens,
            "source": self.source,
        }


@dataclass(frozen=True)
class ModelLifecycleInfo:
    """Operational lifecycle and deprecation metadata for a model."""

    provider: str
    model: str
    status: str = "active"  # active | preview | deprecated | retired | unknown
    sunset_date: Optional[str] = None
    replacement: Optional[str] = None
    note: Optional[str] = None
    source: str = "built_in"

    @property
    def is_deprecated_or_retired(self) -> bool:
        return self.status in {"deprecated", "retired"}

    def days_until_sunset(self, *, today: Optional[date] = None) -> Optional[int]:
        if not self.sunset_date:
            return None
        try:
            sunset = date.fromisoformat(self.sunset_date)
        except ValueError:
            return None
        current = today or date.today()
        return (sunset - current).days

    def to_dict(self, *, today: Optional[date] = None) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "status": self.status,
            "sunset_date": self.sunset_date,
            "days_until_sunset": self.days_until_sunset(today=today),
            "replacement": self.replacement,
            "note": self.note,
            "source": self.source,
        }


# Built-in tier defaults audited on 2026-12-24.
BUILTIN_TIER_ALIASES: dict[str, dict[str, str]] = {
    "openai": {
        "@flagship": "gpt-6.3-astra",
        "@latest": "gpt-6.3-astra",
        "@balanced": "gpt-6-sol",
        "@fast": "gpt-6-luna",
        "@reasoning": "gpt-6.3-astra",
    },
    "anthropic": {
        "@flagship": "claude-opus-5-6",
        "@latest": "claude-sonnet-5-6",
        "@balanced": "claude-sonnet-5-6",
        "@fast": "claude-haiku-5-5",
        "@reasoning": "claude-opus-5-6",
    },
    "gemini": {
        "@flagship": "gemini-4-carbon",
        "@latest": "gemini-4-neon",
        "@balanced": "gemini-3.8-flash",
        "@fast": "gemini-helium",
        "@reasoning": "gemini-4-carbon",
    },
    "xai": {
        "@flagship": "grok-4.7",
        "@latest": "grok-4.7",
        "@balanced": "grok-4.6",
        "@fast": "grok-4.6",
        "@reasoning": "grok-4.20-0309-reasoning",
    },
    "groq": {
        "@flagship": "openai/gpt-oss-120b",
        "@latest": "openai/gpt-oss-120b",
        "@balanced": "openai/gpt-oss-120b",
        "@fast": "openai/gpt-oss-20b",
        "@reasoning": "openai/gpt-oss-120b",
    },
    "cohere": {
        "@flagship": "command-a-plus-05-2026",
        "@latest": "command-a-plus-05-2026",
        "@balanced": "command-a-plus-05-2026",
        "@fast": "command-a-03-2025",
        "@reasoning": "command-a-reasoning-08-2025",
    },
    "perplexity": {
        "@flagship": "sonar-deep-research",
        "@latest": "sonar-pro",
        "@balanced": "sonar-pro",
        "@fast": "sonar",
        "@reasoning": "sonar-reasoning-pro",
    },
    "ollama": {
        "@flagship": "qwen3.5:9b",
        "@latest": "qwen3.5:9b",
        "@balanced": "qwen3.5:9b",
        "@fast": "qwen3.5:9b",
        "@reasoning": "deepseek-r1:8b",
    },
    "watsonx": {
        "@flagship": "ibm/granite-4-h-small",
        "@latest": "ibm/granite-4-h-small",
        "@balanced": "ibm/granite-4-h-small",
        "@fast": "ibm/granite-4-h-small",
        "@reasoning": "ibm/granite-4-h-small",
    },
    "sarvam": {
        "@flagship": "sarvam-105b",
        "@latest": "sarvam-105b",
        "@balanced": "sarvam-105b",
        "@fast": "sarvam-30b",
        "@reasoning": "sarvam-105b",
    },
}


# Audited deprecation and sunset schedule as of 2026-12-24.
BUILTIN_DEPRECATIONS: dict[str, dict[str, dict[str, Optional[str]]]] = {
    "openai": {
        "gpt-5": {
            "status": "retired",
            "sunset_date": "2026-12-11",
            "replacement": "gpt-6-sol",
            "note": "GPT-5 family retired on 2026-12-11.",
        },
        "gpt-5-mini": {
            "status": "retired",
            "sunset_date": "2026-12-11",
            "replacement": "gpt-6-luna",
            "note": "GPT-5 Mini retired on 2026-12-11.",
        },
        "gpt-5-nano": {
            "status": "retired",
            "sunset_date": "2026-12-11",
            "replacement": "gpt-6-luna",
            "note": "GPT-5 Nano retired on 2026-12-11.",
        },
        "gpt-5-pro": {
            "status": "retired",
            "sunset_date": "2026-12-11",
            "replacement": "gpt-6.3-astra",
            "note": "GPT-5 Pro retired on 2026-12-11.",
        },
        "o3": {
            "status": "retired",
            "sunset_date": "2026-12-11",
            "replacement": "gpt-6.3-astra",
            "note": "OpenAI o3 retired on 2026-12-11.",
        },
        "o3-pro": {
            "status": "retired",
            "sunset_date": "2026-12-11",
            "replacement": "gpt-6.3-astra",
            "note": "OpenAI o3-pro retired on 2026-12-11.",
        },
        "gpt-4.1": {
            "status": "deprecated",
            "sunset_date": "2027-01-14",
            "replacement": "gpt-6-sol",
            "note": "GPT-4.1 is scheduled for shutdown on 2027-01-14.",
        },
        "gpt-4.1-mini": {
            "status": "deprecated",
            "sunset_date": "2027-01-14",
            "replacement": "gpt-6-luna",
            "note": "GPT-4.1 Mini is scheduled for shutdown on 2027-01-14.",
        },
        "gpt-4o": {
            "status": "deprecated",
            "sunset_date": "2027-01-14",
            "replacement": "gpt-6-sol",
            "note": "GPT-4o is scheduled for shutdown on 2027-01-14.",
        },
        "gpt-4o-mini": {
            "status": "deprecated",
            "sunset_date": "2027-01-14",
            "replacement": "gpt-6-luna",
            "note": "GPT-4o Mini is scheduled for shutdown on 2027-01-14.",
        },
        "gpt-5.2": {
            "status": "deprecated",
            "sunset_date": None,
            "replacement": "gpt-6-sol",
            "note": "Superseded by GPT-6 family.",
        },
    },
    "anthropic": {
        "claude-3-7-sonnet-20250219": {
            "status": "retired",
            "sunset_date": "2026-02-19",
            "replacement": "claude-sonnet-5-6",
            "note": "Claude 3.7 Sonnet is retired.",
        },
        "claude-sonnet-4-20250514": {
            "status": "deprecated",
            "sunset_date": None,
            "replacement": "claude-sonnet-5-6",
            "note": "Superseded by dateless Claude 5.6 models.",
        },
        "claude-opus-4-20250514": {
            "status": "deprecated",
            "sunset_date": None,
            "replacement": "claude-opus-5-6",
            "note": "Superseded by dateless Claude 5.6 models.",
        },
        "claude-sonnet-4-5": {
            "status": "deprecated",
            "sunset_date": None,
            "replacement": "claude-sonnet-5-6",
            "note": "Superseded by claude-sonnet-5-6.",
        },
        "claude-sonnet-5": {
            "status": "deprecated",
            "sunset_date": None,
            "replacement": "claude-sonnet-5-6",
            "note": "Superseded by claude-sonnet-5-6.",
        },
    },
    "gemini": {
        "gemini-4-argon": {
            "status": "deprecated",
            "sunset_date": "2026-12-15",
            "replacement": "gemini-4-carbon",
            "note": "Deprecated on 2026-12-15; auto-reroutes to gemini-4-carbon.",
        },
        "gemini-2.5-pro": {
            "status": "retired",
            "sunset_date": "2026-10-01",
            "replacement": "gemini-4-neon",
            "note": "Gemini 2.5 Pro is phased out.",
        },
        "gemini-2.5-flash": {
            "status": "retired",
            "sunset_date": "2026-10-01",
            "replacement": "gemini-3.8-flash",
            "note": "Gemini 2.5 Flash is phased out.",
        },
        "gemini-2.0-flash-exp": {
            "status": "retired",
            "sunset_date": "2026-03-01",
            "replacement": "gemini-helium",
            "note": "Experimental Gemini 2.0 model is retired.",
        },
    },
    "xai": {
        "grok-4-0709": {
            "status": "deprecated",
            "sunset_date": None,
            "replacement": "grok-4.7",
            "note": "Superseded by grok-4.7.",
        },
        "grok-4.3-latest": {
            "status": "deprecated",
            "sunset_date": None,
            "replacement": "grok-4.7",
            "note": "Superseded by grok-4.7.",
        },
    },
    "cohere": {
        "command-r": {
            "status": "retired",
            "sunset_date": None,
            "replacement": "command-a-plus-05-2026",
            "note": "Command R is retired; use Command A+.",
        },
        "command-r-08-2024": {
            "status": "retired",
            "sunset_date": None,
            "replacement": "command-a-plus-05-2026",
            "note": "Command R 08-2024 is retired; use Command A+.",
        },
    },
    "groq": {
        "mixtral-8x7b-32768": {
            "status": "retired",
            "sunset_date": None,
            "replacement": "openai/gpt-oss-120b",
            "note": "Retired on Groq.",
        },
        "llama-3.1-8b-instant": {
            "status": "deprecated",
            "sunset_date": None,
            "replacement": "openai/gpt-oss-20b",
            "note": "Superseded by GPT-OSS 20B on Groq.",
        },
    },
    "watsonx": {
        "ibm/granite-3-8b-instruct": {
            "status": "deprecated",
            "sunset_date": None,
            "replacement": "ibm/granite-4-h-small",
            "note": "Superseded by Granite 4.",
        },
        "ibm/granite-3-3-8b-instruct": {
            "status": "deprecated",
            "sunset_date": None,
            "replacement": "ibm/granite-4-h-small",
            "note": "Superseded by Granite 4.",
        },
    },
    "sarvam": {
        "sarvam-m": {
            "status": "deprecated",
            "sunset_date": None,
            "replacement": "sarvam-105b",
            "note": "Superseded by sarvam-105b.",
        },
    },
}


# Regex family fallback rules so brand-new future models inherit capabilities on Day 0.
_FAMILY_CAPABILITY_RULES: tuple[tuple[str, re.Pattern[str], ModelCapabilities], ...] = (
    (
        "openai",
        re.compile(r"^(?:gpt-[5-9]|o[1-9])", re.IGNORECASE),
        ModelCapabilities(
            tools=True,
            reasoning=True,
            reasoning_levels=("none", "minimal", "low", "medium", "high", "max"),
            structured_outputs=True,
            vision=True,
            audio=True,
            prompt_caching=True,
            source="family_rule",
        ),
    ),
    (
        "anthropic",
        re.compile(r"^claude-", re.IGNORECASE),
        ModelCapabilities(
            tools=True,
            reasoning=True,
            reasoning_levels=("none", "low", "medium", "high", "max"),
            structured_outputs=True,
            vision=True,
            prompt_caching=True,
            max_context_tokens=1_000_000,
            max_output_tokens=128_000,
            source="family_rule",
        ),
    ),
    (
        "gemini",
        re.compile(r"^gemini-", re.IGNORECASE),
        ModelCapabilities(
            tools=True,
            reasoning=True,
            reasoning_levels=("none", "minimal", "low", "medium", "high"),
            structured_outputs=True,
            vision=True,
            audio=True,
            prompt_caching=True,
            max_context_tokens=1_000_000,
            source="family_rule",
        ),
    ),
    (
        "xai",
        re.compile(r"^grok-", re.IGNORECASE),
        ModelCapabilities(
            tools=True,
            reasoning=True,
            reasoning_levels=("low", "medium", "high"),
            structured_outputs=True,
            vision=True,
            prompt_caching=True,
            source="family_rule",
        ),
    ),
    (
        "groq",
        re.compile(r"^(?:openai/gpt-oss|qwen/|deepseek|llama)", re.IGNORECASE),
        ModelCapabilities(
            tools=True,
            reasoning=True,
            reasoning_levels=("none", "low", "medium", "high"),
            structured_outputs=True,
            source="family_rule",
        ),
    ),
    (
        "cohere",
        re.compile(r"^command-", re.IGNORECASE),
        ModelCapabilities(
            tools=True,
            reasoning=True,
            reasoning_levels=("none", "low", "medium", "high"),
            structured_outputs=True,
            max_context_tokens=256_000,
            source="family_rule",
        ),
    ),
    (
        "perplexity",
        re.compile(r"^sonar", re.IGNORECASE),
        ModelCapabilities(
            tools=False,
            reasoning=True,
            reasoning_levels=("low", "medium", "high"),
            structured_outputs=True,
            source="family_rule",
        ),
    ),
    (
        "ollama",
        re.compile(r".+"),
        ModelCapabilities(
            tools=True,
            reasoning=True,
            reasoning_levels=("none", "low", "medium", "high"),
            structured_outputs=True,
            source="family_rule",
        ),
    ),
    (
        "sarvam",
        re.compile(r"^sarvam-", re.IGNORECASE),
        ModelCapabilities(
            tools=False,
            reasoning=True,
            reasoning_levels=("low", "medium", "high"),
            structured_outputs=True,
            source="family_rule",
        ),
    ),
    (
        "watsonx",
        re.compile(r"^ibm/granite-", re.IGNORECASE),
        ModelCapabilities(
            tools=True,
            reasoning=True,
            reasoning_levels=("low", "medium", "high"),
            structured_outputs=True,
            source="family_rule",
        ),
    ),
)


def _canonical_provider(provider: str) -> str:
    normalized = str(provider).strip().lower()
    return "gemini" if normalized == "google" else normalized


def get_catalog_cache_path(environ: Optional[Mapping[str, str]] = None) -> Path:
    """Return the local catalog cache path (respects LLMSWAP_CATALOG_PATH / LLMSWAP_CONFIG_HOME)."""
    env = os.environ if environ is None else environ
    override = env.get("LLMSWAP_CATALOG_PATH")
    if override and override.strip():
        return Path(override.strip()).expanduser()
    config_home = env.get("LLMSWAP_CONFIG_HOME")
    if config_home and config_home.strip():
        try:
            return Path(config_home.strip()).expanduser() / "catalog_cache.json"
        except RuntimeError:
            return Path(config_home.strip()) / "catalog_cache.json"
    expanded = os.path.expanduser("~/.llmswap")
    try:
        return Path(expanded).expanduser() / "catalog_cache.json"
    except RuntimeError:
        return Path(expanded) / "catalog_cache.json"


def resolve_env_model(
    provider: str,
    environ: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Resolve an environment-variable model override for ``provider``.

    Checks:
    1. ``LLMSWAP_<PROVIDER>_MODEL`` (for example ``LLMSWAP_OPENAI_MODEL=gpt-6.3-astra``)
    2. ``LLMSWAP_MODEL`` if formatted as ``<provider>:<model>`` matching ``provider``
       (or bare model string when ``LLMSWAP_PROVIDER`` matches ``provider``).
    """
    env = os.environ if environ is None else environ
    canonical = _canonical_provider(provider)
    env_keys = [f"LLMSWAP_{canonical.upper()}_MODEL"]
    if canonical == "gemini":
        env_keys.append("LLMSWAP_GOOGLE_MODEL")
    for key in env_keys:
        val = env.get(key)
        if val and val.strip():
            return val.strip()

    global_model = (env.get("LLMSWAP_MODEL") or "").strip()
    if global_model:
        if ":" in global_model:
            prefix, _, model_id = global_model.partition(":")
            if _canonical_provider(prefix) == canonical and model_id.strip():
                return model_id.strip()
        else:
            global_provider = (env.get("LLMSWAP_PROVIDER") or "").strip()
            if global_provider and _canonical_provider(global_provider) == canonical:
                return global_model
    return None


def load_cached_catalog(
    cache_path: Optional[Path] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    """Load the local catalog cache without making any network requests."""
    try:
        path = cache_path or get_catalog_cache_path(environ=environ)
        if not path.is_file() or path.is_symlink():
            return {}
        if path.stat().st_size > MAX_CATALOG_BYTES:
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        return data
    except (OSError, RuntimeError, json.JSONDecodeError, ValueError):
        return {}


def save_cached_catalog(
    payload: Mapping[str, Any],
    cache_path: Optional[Path] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
) -> Path:
    """Persist catalog cache atomically with private 0600 permissions."""
    path = cache_path or get_catalog_cache_path(environ=environ)
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    if len(serialized.encode("utf-8")) > MAX_CATALOG_BYTES:
        raise ValueError("Catalog cache exceeds maximum safe size (4 MiB)")
    atomic_write_text(path, serialized, mode=0o600)
    return path


def resolve_model_alias(
    provider: str,
    model_or_alias: str,
    *,
    cache_path: Optional[Path] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> str:
    """Resolve a logical tier alias (e.g. ``@flagship``, ``@fast``) to a concrete model ID.

    Regular model IDs pass through unchanged.
    """
    if not isinstance(model_or_alias, str):
        return model_or_alias
    stripped = model_or_alias.strip()
    if not stripped.startswith("@"):
        return stripped
    alias = stripped.lower()
    canonical = _canonical_provider(provider)

    # 1. Check env override for the tier, e.g. LLMSWAP_OPENAI_FAST_MODEL
    tier_name = alias.lstrip("@").upper()
    env = os.environ if environ is None else environ
    env_tier = env.get(f"LLMSWAP_{canonical.upper()}_{tier_name}_MODEL")
    if env_tier and env_tier.strip():
        return env_tier.strip()

    # 2. Check cached catalog tier aliases (from remote sync or user edit)
    cache = load_cached_catalog(cache_path=cache_path, environ=environ)
    cached_aliases = (
        cache.get("providers", {}).get(canonical, {}).get("aliases", {})
        if isinstance(cache.get("providers"), dict)
        else {}
    )
    if isinstance(cached_aliases, dict):
        resolved = cached_aliases.get(alias) or cached_aliases.get(alias.lstrip("@"))
        if isinstance(resolved, str) and resolved.strip():
            return resolved.strip()

    # 3. Fallback to built-in audited tier defaults
    builtin = BUILTIN_TIER_ALIASES.get(canonical, {}).get(alias)
    if builtin:
        return builtin

    # 4. Fallback to provider default model
    if canonical in DEFAULT_PROVIDER_MODELS:
        return DEFAULT_PROVIDER_MODELS[canonical]
    return stripped


def resolve_model_capabilities(
    provider: str,
    model: str,
    *,
    cache_path: Optional[Path] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> ModelCapabilities:
    """Return normalized capabilities for any (including brand-new/unknown) model."""
    canonical = _canonical_provider(provider)
    concrete_model = resolve_model_alias(
        canonical, model, cache_path=cache_path, environ=environ
    )

    # 1. Check synced local cache first
    cache = load_cached_catalog(cache_path=cache_path, environ=environ)
    provider_entry = (
        cache.get("providers", {}).get(canonical, {})
        if isinstance(cache.get("providers"), dict)
        else {}
    )
    models_map = (
        provider_entry.get("models", {}) if isinstance(provider_entry, dict) else {}
    )
    if isinstance(models_map, dict) and concrete_model in models_map:
        meta = models_map[concrete_model]
        if isinstance(meta, dict):
            caps = meta.get("capabilities")
            if isinstance(caps, dict):
                return ModelCapabilities(
                    tools=bool(caps.get("tools", False)),
                    reasoning=bool(caps.get("reasoning", False)),
                    reasoning_levels=tuple(
                        str(item)
                        for item in caps.get("reasoning_levels", ())
                        if isinstance(item, str)
                    ),
                    structured_outputs=bool(caps.get("structured_outputs", True)),
                    vision=bool(caps.get("vision", False)),
                    audio=bool(caps.get("audio", False)),
                    prompt_caching=bool(caps.get("prompt_caching", False)),
                    max_context_tokens=caps.get("max_context_tokens"),
                    max_output_tokens=caps.get("max_output_tokens"),
                    source=str(meta.get("source", "runtime_discovery")),
                )

    # 2. Match regex family rules so future models work out of the box
    for rule_provider, pattern, capabilities in _FAMILY_CAPABILITY_RULES:
        if rule_provider == canonical and pattern.search(concrete_model):
            return capabilities

    # 3. Fallback to ProviderSpec defaults
    spec = PROVIDER_SPECS.get(canonical)
    if spec is not None:
        return ModelCapabilities(
            tools=spec.supports_tools,
            reasoning=spec.supports_reasoning,
            structured_outputs=spec.supports_structured,
            source="built_in",
        )
    return ModelCapabilities(source="unknown")


def check_model_lifecycle(
    provider: str,
    model: str,
    *,
    cache_path: Optional[Path] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> ModelLifecycleInfo:
    """Check whether a provider/model pair is active, deprecated, or retired."""
    canonical = _canonical_provider(provider)
    concrete_model = resolve_model_alias(
        canonical, model, cache_path=cache_path, environ=environ
    )

    # 1. Cached discovery / remote catalog lifecycle metadata takes precedence
    cache = load_cached_catalog(cache_path=cache_path, environ=environ)
    provider_entry = (
        cache.get("providers", {}).get(canonical, {})
        if isinstance(cache.get("providers"), dict)
        else {}
    )
    models_map = (
        provider_entry.get("models", {}) if isinstance(provider_entry, dict) else {}
    )
    if isinstance(models_map, dict) and concrete_model in models_map:
        meta = models_map[concrete_model]
        if isinstance(meta, dict):
            status = str(meta.get("status") or "active").lower()
            source = str(meta.get("source", "runtime_discovery"))
            builtin_dep = BUILTIN_DEPRECATIONS.get(canonical, {}).get(concrete_model)
            # Raw provider /v1/models discovery rarely includes deprecation dates;
            # never let an unannotated "active" entry mask a known deprecation/retirement.
            if not (
                status == "active"
                and builtin_dep is not None
                and source == "runtime_discovery"
            ) and status in {"deprecated", "retired", "preview", "active"}:
                return ModelLifecycleInfo(
                    provider=canonical,
                    model=concrete_model,
                    status=status,
                    sunset_date=meta.get("sunset_date"),
                    replacement=meta.get("replacement"),
                    note=meta.get("note"),
                    source=source,
                )

    # 2. Built-in audited deprecation schedule
    builtin_dep = BUILTIN_DEPRECATIONS.get(canonical, {}).get(concrete_model)
    if builtin_dep is not None:
        return ModelLifecycleInfo(
            provider=canonical,
            model=concrete_model,
            status=str(builtin_dep.get("status") or "deprecated"),
            sunset_date=builtin_dep.get("sunset_date"),
            replacement=builtin_dep.get("replacement"),
            note=builtin_dep.get("note"),
            source="built_in",
        )

    return ModelLifecycleInfo(
        provider=canonical,
        model=concrete_model,
        status="active",
        source="built_in",
    )


def warn_if_deprecated(
    provider: str,
    model: str,
    *,
    cache_path: Optional[Path] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Optional[ModelLifecycleInfo]:
    """Emit a single deduplicated DeprecationWarning when a model is deprecated/retired."""
    env = os.environ if environ is None else environ
    if env.get("LLMSWAP_SUPPRESS_DEPRECATION_WARNINGS", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }:
        return None
    info = check_model_lifecycle(
        provider, model, cache_path=cache_path, environ=environ
    )
    if not info.is_deprecated_or_retired:
        return info
    key = (info.provider, info.model)
    if key not in _WARNED_DEPRECATIONS:
        _WARNED_DEPRECATIONS.add(key)
        parts = [f"Model '{info.provider}:{info.model}' is {info.status}."]
        if info.sunset_date:
            parts.append(f"Sunset date: {info.sunset_date}.")
        if info.replacement:
            parts.append(f"Recommended replacement: '{info.replacement}'.")
        parts.append(
            f"Override via LLMSWAP_{info.provider.upper()}_MODEL or `llmswap config set`."
        )
        warnings.warn(" ".join(parts), DeprecationWarning, stacklevel=3)
    return info


def _parse_provider_models_payload(
    provider: str, payload: Any
) -> dict[str, dict[str, Any]]:
    """Normalize provider /v1/models, Gemini /v1beta/models, or Ollama /api/tags responses."""
    canonical = _canonical_provider(provider)
    discovered: dict[str, dict[str, Any]] = {}
    if not isinstance(payload, dict):
        return discovered

    if canonical == "gemini" and isinstance(payload.get("models"), list):
        for item in payload["models"]:
            if not isinstance(item, dict):
                continue
            raw_name = item.get("name")
            if not isinstance(raw_name, str) or not raw_name.strip():
                continue
            model_id = raw_name.removeprefix("models/").strip()
            if not model_id:
                continue
            caps = resolve_model_capabilities(canonical, model_id).to_dict()
            caps["source"] = "runtime_discovery"
            if isinstance(item.get("inputTokenLimit"), int):
                caps["max_context_tokens"] = item["inputTokenLimit"]
            if isinstance(item.get("outputTokenLimit"), int):
                caps["max_output_tokens"] = item["outputTokenLimit"]
            discovered[model_id] = {
                "id": model_id,
                "name": item.get("displayName") or model_id,
                "status": "deprecated" if item.get("deprecated") else "active",
                "sunset_date": item.get("deprecationDate") or item.get("sunset_date"),
                "capabilities": caps,
                "source": "runtime_discovery",
            }
        return discovered

    if canonical == "ollama" and isinstance(payload.get("models"), list):
        for item in payload["models"]:
            if not isinstance(item, dict):
                continue
            model_id = item.get("name") or item.get("model")
            if not isinstance(model_id, str) or not model_id.strip():
                continue
            model_id = model_id.strip()
            caps = resolve_model_capabilities(canonical, model_id).to_dict()
            caps["source"] = "runtime_discovery"
            discovered[model_id] = {
                "id": model_id,
                "name": model_id,
                "status": "active",
                "capabilities": caps,
                "source": "runtime_discovery",
            }
        return discovered

    # OpenAI / Anthropic / xAI / Groq / OpenRouter standard {"data": [{"id": ...}]}
    items = payload.get("data")
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            model_id = item.get("id")
            if not isinstance(model_id, str) or not model_id.strip():
                continue
            model_id = model_id.strip()
            caps = resolve_model_capabilities(canonical, model_id).to_dict()
            caps["source"] = "runtime_discovery"
            context_len = (
                item.get("context_length")
                or item.get("context_window")
                or item.get("max_input_tokens")
            )
            if isinstance(context_len, int):
                caps["max_context_tokens"] = context_len
            max_out = item.get("max_output_tokens") or item.get("max_tokens")
            if isinstance(max_out, int):
                caps["max_output_tokens"] = max_out
            status = "active"
            sunset_date = None
            if item.get("deprecated") is True or item.get("status") == "deprecated":
                status = "deprecated"
            if item.get("status") == "retired":
                status = "retired"
            if isinstance(item.get("sunset_date"), str):
                sunset_date = item["sunset_date"]
            elif isinstance(item.get("deprecation_date"), str):
                sunset_date = item["deprecation_date"]
            discovered[model_id] = {
                "id": model_id,
                "name": item.get("display_name") or item.get("name") or model_id,
                "status": status,
                "sunset_date": sunset_date,
                "replacement": item.get("replacement"),
                "capabilities": caps,
                "source": "runtime_discovery",
            }
    return discovered


def _discovery_endpoint_for(
    provider: str,
    *,
    api_key: Optional[str] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Optional[tuple[str, str, dict[str, str], bool]]:
    """Return (base_url, path, headers, allow_private_network) for live model discovery."""
    env = os.environ if environ is None else environ
    canonical = _canonical_provider(provider)
    key = (
        api_key
        if api_key is not None
        else resolve_provider_api_key(canonical, environ=env)
    )

    if canonical == "ollama":
        base_url = (env.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        return base_url, "/api/tags", {"Accept": "application/json"}, True

    if not key:
        return None

    if canonical == "openai":
        return (
            "https://api.openai.com",
            "/v1/models",
            {"Authorization": f"Bearer {key}", "Accept": "application/json"},
            False,
        )
    if canonical == "anthropic":
        return (
            "https://api.anthropic.com",
            "/v1/models",
            {
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "Accept": "application/json",
            },
            False,
        )
    if canonical == "gemini":
        # Send API key in header rather than query string to keep secrets out of URLs/logs.
        return (
            "https://generativelanguage.googleapis.com",
            "/v1beta/models",
            {"x-goog-api-key": key, "Accept": "application/json"},
            False,
        )
    if canonical == "xai":
        return (
            "https://api.x.ai",
            "/v1/models",
            {"Authorization": f"Bearer {key}", "Accept": "application/json"},
            False,
        )
    if canonical == "groq":
        return (
            "https://api.groq.com",
            "/openai/v1/models",
            {"Authorization": f"Bearer {key}", "Accept": "application/json"},
            False,
        )
    return None


def discover_provider_models(
    provider: str,
    *,
    api_key: Optional[str] = None,
    timeout_seconds: float = 10.0,
    environ: Optional[Mapping[str, str]] = None,
    transport_factory: Any = None,
) -> dict[str, dict[str, Any]]:
    """Explicitly query one provider's live models endpoint via hardened HTTP transport."""
    canonical = _canonical_provider(provider)
    endpoint = _discovery_endpoint_for(canonical, api_key=api_key, environ=environ)
    if endpoint is None:
        return {}
    base_url, path, headers, allow_private = endpoint

    from .provider_platform.transport import HTTPTransportConfig, SyncHTTPTransport

    config = HTTPTransportConfig(
        base_url,
        timeout_seconds=timeout_seconds,
        connect_timeout_seconds=min(5.0, timeout_seconds),
        max_response_bytes=MAX_CATALOG_BYTES,
        allow_private_network=allow_private,
    )
    sensitive = tuple(
        v
        for k, v in headers.items()
        if k.lower() in {"authorization", "x-api-key", "x-goog-api-key"}
    )
    transport = (
        transport_factory(config)
        if transport_factory is not None
        else SyncHTTPTransport(config, sensitive_values=sensitive)
    )
    try:
        response = transport.request(
            "GET",
            path,
            headers=headers,
        )
        if response.status_code >= 400:
            raise RuntimeError(
                f"Provider '{canonical}' model discovery returned HTTP {response.status_code}"
            )
        payload = response.json()
        return _parse_provider_models_payload(canonical, payload)
    finally:
        close = getattr(transport, "close", None)
        if callable(close):
            close()


def _parse_remote_catalog_payload(payload: Any) -> dict[str, dict[str, Any]]:
    """Parse either LLMSwap native catalog JSON or models.dev api.json format."""
    providers_out: dict[str, dict[str, Any]] = {}
    if not isinstance(payload, dict):
        return providers_out

    # Format A: LLMSwap native catalog schema {"schema_version": 1, "providers": {...}}
    if isinstance(payload.get("providers"), dict):
        for raw_provider, section in payload["providers"].items():
            if not isinstance(raw_provider, str) or not isinstance(section, dict):
                continue
            canonical = _canonical_provider(raw_provider)
            models_in = section.get("models")
            if not isinstance(models_in, dict):
                continue
            clean_models: dict[str, dict[str, Any]] = {}
            for model_id, entry in models_in.items():
                if not isinstance(model_id, str) or not isinstance(entry, dict):
                    continue
                clean_models[model_id] = {
                    "id": model_id,
                    "name": str(entry.get("name") or model_id),
                    "status": str(entry.get("status") or "active").lower(),
                    "sunset_date": entry.get("sunset_date"),
                    "replacement": entry.get("replacement"),
                    "note": entry.get("note"),
                    "capabilities": (
                        entry["capabilities"]
                        if isinstance(entry.get("capabilities"), dict)
                        else resolve_model_capabilities(canonical, model_id).to_dict()
                    ),
                    "source": "remote_catalog",
                }
            aliases_in = section.get("aliases")
            clean_aliases = (
                {
                    str(k): str(v)
                    for k, v in aliases_in.items()
                    if isinstance(k, str) and isinstance(v, str)
                }
                if isinstance(aliases_in, dict)
                else {}
            )
            providers_out[canonical] = {
                "models": clean_models,
                "aliases": clean_aliases,
            }
        return providers_out

    # Format B: models.dev api.json {"openai": {"models": {"gpt-6-sol": {...}}}, "google": {...}}
    supported = set(get_provider_names()) | {"google"}
    for raw_provider, section in payload.items():
        if not isinstance(raw_provider, str) or raw_provider.lower() not in supported:
            continue
        if not isinstance(section, dict) or not isinstance(section.get("models"), dict):
            continue
        canonical = _canonical_provider(raw_provider)
        clean_models = {}
        for model_id, entry in section["models"].items():
            if not isinstance(model_id, str) or not isinstance(entry, dict):
                continue
            limit = entry.get("limit") if isinstance(entry.get("limit"), dict) else {}
            modalities = (
                entry.get("modalities")
                if isinstance(entry.get("modalities"), dict)
                else {}
            )
            input_mods = (
                set(modalities.get("input", ()))
                if isinstance(modalities.get("input"), list)
                else set()
            )
            base_caps = resolve_model_capabilities(canonical, model_id).to_dict()
            base_caps.update(
                {
                    "tools": bool(entry.get("tool_call", base_caps["tools"])),
                    "reasoning": bool(entry.get("reasoning", base_caps["reasoning"])),
                    "structured_outputs": bool(
                        entry.get("structured_output", base_caps["structured_outputs"])
                    ),
                    "vision": ("image" in input_mods)
                    or bool(entry.get("attachment", base_caps["vision"])),
                    "audio": "audio" in input_mods,
                    "max_context_tokens": limit.get("context")
                    or base_caps["max_context_tokens"],
                    "max_output_tokens": limit.get("output")
                    or base_caps["max_output_tokens"],
                    "source": "remote_catalog",
                }
            )
            status = str(entry.get("status") or "active").lower()
            clean_models[model_id] = {
                "id": model_id,
                "name": str(entry.get("name") or model_id),
                "status": status,
                "sunset_date": entry.get("sunset_date"),
                "replacement": entry.get("replacement"),
                "capabilities": base_caps,
                "source": "remote_catalog",
            }
        if clean_models:
            providers_out[canonical] = {"models": clean_models, "aliases": {}}
    return providers_out


def fetch_remote_catalog(
    url: Optional[str] = None,
    *,
    timeout_seconds: float = 15.0,
    environ: Optional[Mapping[str, str]] = None,
    transport_factory: Any = None,
) -> dict[str, dict[str, Any]]:
    """Explicitly fetch and validate a remote HTTPS JSON model catalog (e.g. models.dev)."""
    env = os.environ if environ is None else environ
    target_url = (
        url or env.get("LLMSWAP_CATALOG_URL") or DEFAULT_REMOTE_CATALOG_URL
    ).strip()
    if not target_url.startswith("https://"):
        raise ValueError("Remote catalog URL must use HTTPS")

    from urllib.parse import urlsplit

    parsed = urlsplit(target_url)
    if parsed.query or parsed.fragment:
        raise ValueError(
            "Remote catalog URL must not contain query parameters or fragments"
        )
    base_url = f"{parsed.scheme}://{parsed.netloc}"
    path = parsed.path or "/"

    from .provider_platform.transport import HTTPTransportConfig, SyncHTTPTransport

    config = HTTPTransportConfig(
        base_url,
        timeout_seconds=timeout_seconds,
        connect_timeout_seconds=min(5.0, timeout_seconds),
        max_response_bytes=MAX_CATALOG_BYTES,
        allow_private_network=False,
    )
    transport = (
        transport_factory(config)
        if transport_factory is not None
        else SyncHTTPTransport(config)
    )
    try:
        response = transport.request(
            "GET",
            path,
            headers={"Accept": "application/json"},
        )
        if response.status_code >= 400:
            raise RuntimeError(f"Remote catalog returned HTTP {response.status_code}")
        payload = response.json()
        return _parse_remote_catalog_payload(payload)
    finally:
        close = getattr(transport, "close", None)
        if callable(close):
            close()


def sync_catalog(
    *,
    providers: Optional[Sequence[str]] = None,
    include_remote: bool = False,
    remote_url: Optional[str] = None,
    timeout_seconds: float = 10.0,
    cache_path: Optional[Path] = None,
    environ: Optional[Mapping[str, str]] = None,
    transport_factory: Any = None,
) -> dict[str, Any]:
    """Run opt-in live discovery and/or remote catalog sync and save atomically to cache."""
    existing = load_cached_catalog(cache_path=cache_path, environ=environ)
    merged_providers: dict[str, dict[str, Any]] = {}
    if isinstance(existing.get("providers"), dict):
        for k, v in existing["providers"].items():
            if isinstance(k, str) and isinstance(v, dict):
                merged_providers[k] = {
                    "models": (
                        dict(v.get("models", {}))
                        if isinstance(v.get("models"), dict)
                        else {}
                    ),
                    "aliases": (
                        dict(v.get("aliases", {}))
                        if isinstance(v.get("aliases"), dict)
                        else {}
                    ),
                }

    errors: dict[str, str] = {}
    synced_counts: dict[str, int] = {}

    if include_remote:
        try:
            remote_data = fetch_remote_catalog(
                url=remote_url,
                timeout_seconds=timeout_seconds,
                environ=environ,
                transport_factory=transport_factory,
            )
            for prov, section in remote_data.items():
                target = merged_providers.setdefault(
                    prov, {"models": {}, "aliases": {}}
                )
                target["models"].update(section.get("models", {}))
                target["aliases"].update(section.get("aliases", {}))
                synced_counts[f"remote:{prov}"] = len(section.get("models", {}))
        except Exception as exc:
            errors["remote"] = str(exc)

    target_providers = (
        [_canonical_provider(p) for p in providers]
        if providers is not None
        else list(get_provider_names())
    )
    for prov in target_providers:
        try:
            models = discover_provider_models(
                prov,
                timeout_seconds=timeout_seconds,
                environ=environ,
                transport_factory=transport_factory,
            )
            if models:
                target = merged_providers.setdefault(
                    prov, {"models": {}, "aliases": {}}
                )
                target["models"].update(models)
                synced_counts[prov] = len(models)
        except Exception as exc:
            errors[prov] = str(exc)

    payload = {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "synced_at": int(time.time()),
        "ttl_seconds": DEFAULT_CACHE_TTL_SECONDS,
        "providers": merged_providers,
    }
    saved_path = save_cached_catalog(payload, cache_path=cache_path, environ=environ)
    return {
        "cache_path": str(saved_path),
        "synced_at": payload["synced_at"],
        "synced_counts": synced_counts,
        "errors": errors,
        "total_models": sum(
            len(section.get("models", {})) for section in merged_providers.values()
        ),
    }


# Audited against provider documentation on 2026-12-24. Prices are USD per
# million input/output tokens and exclude provider-specific search/tool fees.
# Canonical core catalog; optional UIs (such as llmswap[web]) read from here.
BUILTIN_CATALOG_MODELS: dict[str, list[dict[str, Any]]] = {
    "openai": [
        {
            "id": "gpt-6.3-astra",
            "name": "GPT-6.3 Astra",
            "description": "OpenAI • Flagship reasoning and multimodal frontier model",
            "featured": True,
            "pricing": {"input": 5.0, "output": 30.0},
            "status": "stable",
        },
        {
            "id": "gpt-6-sol",
            "name": "GPT-6 Sol",
            "description": "OpenAI • Recommended workhorse frontier model",
            "featured": True,
            "pricing": {"input": 4.0, "output": 24.0},
            "status": "stable",
        },
        {
            "id": "gpt-6.2-sol",
            "name": "GPT-6.2 Sol",
            "description": "OpenAI • Updated workhorse model",
            "pricing": {"input": 4.0, "output": 24.0},
            "status": "stable",
        },
        {
            "id": "gpt-6.2-astra",
            "name": "GPT-6.2 Astra",
            "description": "OpenAI • High-reasoning frontier model",
            "pricing": {"input": 5.0, "output": 30.0},
            "status": "stable",
        },
        {
            "id": "gpt-6-luna",
            "name": "GPT-6 Luna",
            "description": "OpenAI • Fast and economical",
            "featured": True,
            "pricing": {"input": 0.80, "output": 4.80},
            "status": "stable",
        },
    ],
    "anthropic": [
        {
            "id": "claude-sonnet-5-6",
            "name": "Claude Sonnet 5.6",
            "description": "Anthropic • Recommended balanced frontier model",
            "featured": True,
            "pricing": {"input": 2.0, "output": 10.0},
            "status": "stable",
        },
        {
            "id": "claude-opus-5-6",
            "name": "Claude Opus 5.6",
            "description": "Anthropic • Most capable frontier model",
            "featured": True,
            "pricing": {"input": 4.0, "output": 20.0},
            "status": "stable",
        },
        {
            "id": "claude-fable-5-2",
            "name": "Claude Fable 5.2",
            "description": "Anthropic • Premium long-horizon reasoning",
            "pricing": {"input": 8.0, "output": 40.0},
            "status": "stable",
        },
        {
            "id": "claude-haiku-5-5",
            "name": "Claude Haiku 5.5",
            "description": "Anthropic • Fast and economical",
            "pricing": {"input": 0.80, "output": 4.0},
            "status": "stable",
        },
        {
            "id": "claude-sonnet-5",
            "name": "Claude Sonnet 5",
            "description": "Anthropic • Previous Sonnet generation",
            "pricing": {"input": 3.0, "output": 15.0},
            "status": "stable",
        },
    ],
    "gemini": [
        {
            "id": "gemini-4-carbon",
            "name": "Gemini 4 Carbon",
            "description": "Google • Flagship Gemini 4 reasoning frontier",
            "featured": True,
            "pricing": {"input": 3.0, "output": 15.0},
            "status": "stable",
        },
        {
            "id": "gemini-4-neon",
            "name": "Gemini 4 Neon",
            "description": "Google • Balanced Gemini 4 production powerhouse",
            "featured": True,
            "pricing": {"input": 1.50, "output": 7.50},
            "status": "stable",
        },
        {
            "id": "gemini-3.8-flash",
            "name": "Gemini 3.8 Flash",
            "description": "Google • Recommended multimodal default",
            "featured": True,
            "pricing": {"input": 1.0, "output": 5.0},
            "status": "stable",
        },
        {
            "id": "gemini-helium",
            "name": "Gemini Helium",
            "description": "Google • High-speed, high-volume efficiency model",
            "featured": True,
            "pricing": {"input": 0.30, "output": 1.50},
            "status": "stable",
        },
        {
            "id": "gemini-4-hydrogen",
            "name": "Gemini 4 Hydrogen",
            "description": "Google • Lightweight Gemini 4 tier",
            "pricing": {"input": 0.50, "output": 2.50},
            "status": "stable",
        },
    ],
    "xai": [
        {
            "id": "grok-4.7",
            "name": "Grok 4.7",
            "description": "xAI • Current flagship (500K context)",
            "featured": True,
            "pricing": {"input": 2.0, "output": 6.0},
            "status": "stable",
        },
        {
            "id": "grok-4.6",
            "name": "Grok 4.6",
            "description": "xAI • Fast balanced model",
            "pricing": {"input": 1.50, "output": 4.50},
            "status": "stable",
        },
        {
            "id": "grok-4.20-0309-reasoning",
            "name": "Grok 4.20 Reasoning",
            "description": "xAI • Dedicated reasoning model",
            "pricing": {"input": 2.0, "output": 6.0},
            "status": "stable",
        },
        {
            "id": "grok-4.5",
            "name": "Grok 4.5",
            "description": "xAI • Previous generation",
            "pricing": {"input": 2.0, "output": 6.0},
            "status": "stable",
        },
    ],
    "groq": [
        {
            "id": "openai/gpt-oss-120b",
            "name": "GPT-OSS 120B",
            "description": "Groq • Production Open-Weight",
            "featured": True,
            "pricing": {"input": 0.15, "output": 0.60},
            "status": "stable",
        },
        {
            "id": "openai/gpt-oss-20b",
            "name": "GPT-OSS 20B",
            "description": "Groq • Fast Open-Weight",
            "featured": True,
            "pricing": {"input": 0.075, "output": 0.30},
            "status": "stable",
        },
        {
            "id": "qwen/qwen3.6-27b",
            "name": "Qwen 3.6 27B",
            "description": "Groq • Fast preview model",
            "pricing": {"input": 0.60, "output": 3.0},
            "status": "preview",
        },
    ],
    "perplexity": [
        {
            "id": "sonar",
            "name": "Sonar",
            "description": "Perplexity • Search-enhanced",
            "pricing": {"input": 1.0, "output": 1.0},
            "status": "stable",
        },
        {
            "id": "sonar-pro",
            "name": "Sonar Pro",
            "description": "Perplexity • Advanced search",
            "featured": True,
            "pricing": {"input": 3.0, "output": 15.0},
            "status": "stable",
        },
        {
            "id": "sonar-reasoning-pro",
            "name": "Sonar Reasoning Pro",
            "description": "Perplexity • Search with reasoning",
            "pricing": {"input": 2.0, "output": 8.0},
            "status": "stable",
        },
        {
            "id": "sonar-deep-research",
            "name": "Sonar Deep Research",
            "description": "Perplexity • Multi-step research",
            "pricing": {"input": 2.0, "output": 8.0},
            "status": "stable",
        },
    ],
    "cohere": [
        {
            "id": "command-a-plus-05-2026",
            "name": "Command A+",
            "description": "Cohere • Agentic Multimodal",
            "featured": True,
            "pricing": {"input": 0, "output": 0},
            "pricing_known": False,
            "status": "stable",
        },
        {
            "id": "command-a-03-2025",
            "name": "Command A",
            "description": "Cohere • Enterprise agentic model",
            "pricing": {"input": 2.5, "output": 10.0},
            "status": "stable",
        },
        {
            "id": "command-a-reasoning-08-2025",
            "name": "Command A Reasoning",
            "description": "Cohere • Reasoning model",
            "pricing": {"input": 2.5, "output": 10.0},
            "status": "stable",
        },
    ],
    "ollama": [
        {
            "id": "qwen3.5:9b",
            "name": "Qwen 3.5 9B (Local)",
            "description": "Ollama • Free, Self-hosted",
            "featured": True,
            "pricing": {"input": 0, "output": 0},
            "status": "local",
        },
        {
            "id": "gpt-oss:20b",
            "name": "GPT-OSS 20B (Local)",
            "description": "Ollama • Local open-weight model",
            "pricing": {"input": 0, "output": 0},
            "status": "local",
        },
        {
            "id": "deepseek-r1:8b",
            "name": "DeepSeek R1 8B (Local)",
            "description": "Ollama • Reasoning Model",
            "pricing": {"input": 0, "output": 0},
            "status": "local",
        },
    ],
    "watsonx": [
        {
            "id": "ibm/granite-4-h-small",
            "name": "Granite 4 H Small",
            "description": "IBM watsonx • Current IBM model",
            "featured": True,
            "pricing": {"input": 0.0636, "output": 0.265},
            "status": "stable",
        },
    ],
    "sarvam": [
        {
            "id": "sarvam-105b",
            "name": "Sarvam 105B",
            "description": "Sarvam AI • Indic Frontier",
            "featured": True,
            "pricing": {"input": 0.50, "output": 1.50},
            "status": "stable",
        },
        {
            "id": "sarvam-30b",
            "name": "Sarvam 30B",
            "description": "Sarvam AI • Efficient Indic model",
            "pricing": {"input": 0.25, "output": 0.75},
            "status": "stable",
        },
    ],
}


def get_builtin_catalog_models_for_web() -> dict[str, list[dict[str, Any]]]:
    """Return a deep copy of BUILTIN_CATALOG_MODELS using the Arena provider key order."""
    ordered: dict[str, list[dict[str, Any]]] = {}
    for canonical, models in BUILTIN_CATALOG_MODELS.items():
        web_key = "google" if canonical == "gemini" else canonical
        ordered[web_key] = deepcopy(models)
    return ordered


def list_catalog_models(
    provider: Optional[str] = None,
    *,
    cache_path: Optional[Path] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> dict[str, list[dict[str, Any]]]:
    """Return merged built-in + synced models with capabilities and lifecycle status."""
    cache = load_cached_catalog(cache_path=cache_path, environ=environ)
    selected = (
        [_canonical_provider(provider)] if provider else list(get_provider_names())
    )
    result: dict[str, list[dict[str, Any]]] = {}

    for prov in selected:
        entries: dict[str, dict[str, Any]] = {}
        # 1. Built-in audited defaults from core catalog
        for item in BUILTIN_CATALOG_MODELS.get(prov, []):
            model_id = item["id"]
            lifecycle = check_model_lifecycle(
                prov, model_id, cache_path=cache_path, environ=environ
            )
            caps = resolve_model_capabilities(
                prov, model_id, cache_path=cache_path, environ=environ
            )
            entries[model_id] = {
                "id": model_id,
                "name": item.get("name", model_id),
                "status": lifecycle.status,
                "sunset_date": lifecycle.sunset_date,
                "replacement": lifecycle.replacement,
                "capabilities": caps.to_dict(),
                "source": "built_in",
            }
        # 2. Overlay synced cache entries
        cached_models = (
            cache.get("providers", {}).get(prov, {}).get("models", {})
            if isinstance(cache.get("providers"), dict)
            else {}
        )
        if isinstance(cached_models, dict):
            for model_id, meta in cached_models.items():
                if not isinstance(meta, dict):
                    continue
                entries[model_id] = {
                    "id": model_id,
                    "name": meta.get("name", model_id),
                    "status": meta.get("status", "active"),
                    "sunset_date": meta.get("sunset_date"),
                    "replacement": meta.get("replacement"),
                    "capabilities": meta.get("capabilities")
                    or resolve_model_capabilities(
                        prov, model_id, cache_path=cache_path, environ=environ
                    ).to_dict(),
                    "source": meta.get("source", "runtime_discovery"),
                }
        result[prov] = sorted(entries.values(), key=lambda x: x["id"])
    return result


__all__ = [
    "BUILTIN_CATALOG_MODELS",
    "BUILTIN_DEPRECATIONS",
    "BUILTIN_TIER_ALIASES",
    "CATALOG_SCHEMA_VERSION",
    "DEFAULT_REMOTE_CATALOG_URL",
    "ModelCapabilities",
    "ModelLifecycleInfo",
    "SUPPORTED_TIER_ALIASES",
    "check_model_lifecycle",
    "discover_provider_models",
    "fetch_remote_catalog",
    "get_builtin_catalog_models_for_web",
    "get_catalog_cache_path",
    "list_catalog_models",
    "load_cached_catalog",
    "resolve_env_model",
    "resolve_model_alias",
    "resolve_model_capabilities",
    "save_cached_catalog",
    "sync_catalog",
    "warn_if_deprecated",
]
