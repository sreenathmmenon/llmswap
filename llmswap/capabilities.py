"""Portable request options, reasoning controls, and safe provider_options pass-through.

This module gives callers two layers of control so LLMSwap never blocks access to
newly launched vendor features between package releases:

1. Portable options (``reasoning_effort``, ``max_tokens``, ``temperature``) that
   translate cleanly into each provider's native API wire shape.
2. Validated ``provider_options`` pass-through (flat or provider-namespaced) that
   forwards arbitrary future vendor parameters while rejecting credentials.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Optional

VALID_REASONING_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "max"})

# Normalized mapping from portable effort level to concrete token budgets when a
# vendor requires an explicit budget integer (e.g. Cohere or legacy thinking APIs).
_EFFORT_TO_BUDGET = {
    "none": 0,
    "minimal": 1024,
    "low": 2048,
    "medium": 8192,
    "high": 16384,
    "max": 32768,
}

# Portable effort -> OpenAI/xAI/Groq/Perplexity wire strings.
_OPENAI_COMPATIBLE_EFFORT = {
    "none": "none",
    "minimal": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "max": "high",
}

# Portable effort -> Anthropic output_config.effort strings.
_ANTHROPIC_EFFORT = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "max": "max",
}

# Portable effort -> Google Gemini 3.x/4.x thinking_level strings.
_GEMINI_THINKING_LEVEL = {
    "minimal": "MINIMAL",
    "low": "LOW",
    "medium": "MEDIUM",
    "high": "HIGH",
    "max": "HIGH",
}

_SENSITIVE_OPTION_KEY = re.compile(
    r"(?i)(?:^|[_-])(?:api[_-]?key|subscription[_-]?key|access[_-]?token|"
    r"auth[_-]?token|client[_-]?secret|authorization|password|secret|cookie)(?:$|[_-])"
)
_SENSITIVE_KEY_NAMES = frozenset(
    {
        "apikey",
        "apikeyvalue",
        "subscriptionkey",
        "accesstoken",
        "authtoken",
        "authorization",
        "clientsecret",
        "cookie",
        "password",
        "secret",
    }
)
_KNOWN_PROVIDER_NAMESPACES = frozenset(
    {
        "anthropic",
        "openai",
        "gemini",
        "google",
        "cohere",
        "perplexity",
        "watsonx",
        "groq",
        "ollama",
        "xai",
        "sarvam",
        "deepseek",
        "openrouter",
        "mistral",
        "together",
        "fireworks",
        "openai_compatible",
    }
)
_RESERVED_WIRE_KEYS = frozenset({"model", "messages", "prompt", "contents"})


def normalize_reasoning_effort(value: Optional[str]) -> Optional[str]:
    """Validate and normalize a portable reasoning effort level."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("reasoning_effort must be a string")
    normalized = value.strip().lower()
    if not normalized:
        return None
    aliases = {
        "off": "none",
        "disabled": "none",
        "xhigh": "max",
        "ultra": "max",
        "highest": "max",
        "light": "low",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in VALID_REASONING_EFFORTS:
        allowed = ", ".join(sorted(VALID_REASONING_EFFORTS))
        raise ValueError(
            f"Unsupported reasoning_effort '{value}'. Choose one of: {allowed}"
        )
    return normalized


def resolve_env_reasoning_effort(
    environ: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Read and validate LLMSWAP_REASONING_EFFORT when configured."""
    env = os.environ if environ is None else environ
    raw = env.get("LLMSWAP_REASONING_EFFORT")
    if not raw or not raw.strip():
        return None
    return normalize_reasoning_effort(raw)


def _is_sensitive_option_key(key: str) -> bool:
    if _SENSITIVE_OPTION_KEY.search(key):
        return True
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return compact in _SENSITIVE_KEY_NAMES


def _validate_option_tree(value: Any, path: str, depth: int = 0) -> None:
    if depth > 16:
        raise ValueError(f"{path} exceeds maximum nesting depth")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must not contain NaN or Infinity")
        return
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if not isinstance(key, str) or not key.strip():
                raise TypeError(f"{path} keys must be non-empty strings")
            if _is_sensitive_option_key(key):
                raise ValueError(
                    f"provider_options must not contain credentials ({path}.{key}); "
                    "configure credentials via environment variables or keyring."
                )
            _validate_option_tree(nested, f"{path}.{key}", depth + 1)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _validate_option_tree(item, f"{path}[]", depth + 1)
        return
    raise TypeError(f"{path} must contain JSON-compatible values")


def sanitize_provider_options(
    provider_options: Optional[Mapping[str, Any]],
    provider: str,
) -> dict[str, Any]:
    """Validate and resolve provider_options for one target provider.

    Supports both:
    - Namespaced dicts: ``{"openai": {"reasoning": {"effort": "high"}}, "anthropic": {...}}``
    - Flat provider dicts: ``{"reasoning": {"effort": "high"}}``
    """
    if provider_options is None:
        return {}
    if not isinstance(provider_options, Mapping):
        raise TypeError("provider_options must be a mapping")

    _validate_option_tree(provider_options, "provider_options")

    normalized_provider = provider.strip().lower()
    alias_keys = (
        ("gemini", "google")
        if normalized_provider in {"gemini", "google"}
        else (normalized_provider,)
    )

    # Detect whether caller passed a provider-namespaced mapping.
    keys = {str(k).strip().lower() for k in provider_options}
    if keys and keys <= _KNOWN_PROVIDER_NAMESPACES:
        merged: dict[str, Any] = {}
        for key in alias_keys:
            section = provider_options.get(key)
            if section is not None:
                if not isinstance(section, Mapping):
                    raise TypeError(
                        f"provider_options.{key} must be a mapping of parameters"
                    )
                merged.update(_clone_json(section))
        resolved = merged
    else:
        resolved = _clone_json(provider_options)

    for reserved in _RESERVED_WIRE_KEYS:
        if reserved in resolved:
            raise ValueError(
                f"provider_options cannot override core request field '{reserved}'"
            )
    return resolved


def _clone_json(value: Any) -> Any:
    encoded = json.dumps(value, allow_nan=False)
    return json.loads(encoded)


@dataclass(frozen=True)
class RequestOptions:
    """Validated portable + provider-specific request controls."""

    reasoning_effort: Optional[str] = None
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    provider_options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        effort = normalize_reasoning_effort(self.reasoning_effort)
        object.__setattr__(self, "reasoning_effort", effort)
        if self.max_tokens is not None:
            if isinstance(self.max_tokens, bool) or not isinstance(
                self.max_tokens, int
            ):
                raise TypeError("max_tokens must be an integer")
            if self.max_tokens < 1 or self.max_tokens > 1_000_000:
                raise ValueError("max_tokens must be between 1 and 1,000,000")
        if self.temperature is not None:
            if isinstance(self.temperature, bool) or not isinstance(
                self.temperature, (int, float)
            ):
                raise TypeError("temperature must be a number")
            if not math.isfinite(self.temperature) or not (
                0.0 <= float(self.temperature) <= 2.0
            ):
                raise ValueError("temperature must be between 0.0 and 2.0")
            object.__setattr__(self, "temperature", float(self.temperature))
        if self.provider_options:
            if not isinstance(self.provider_options, Mapping):
                raise TypeError("provider_options must be a mapping")
            _validate_option_tree(self.provider_options, "provider_options")
            object.__setattr__(
                self,
                "provider_options",
                MappingProxyType(_clone_json(self.provider_options)),
            )
        else:
            object.__setattr__(self, "provider_options", MappingProxyType({}))


def build_openai_kwargs(
    *,
    model: str,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    reasoning_effort: Optional[str] = None,
    provider_options: Optional[Mapping[str, Any]] = None,
    default_max_tokens: int = 4000,
    max_tokens_field: str = "max_completion_tokens",
    provider_name: str = "openai",
) -> dict[str, Any]:
    """Build wire kwargs for OpenAI and OpenAI-compatible chat APIs."""
    effort = normalize_reasoning_effort(
        reasoning_effort
        if reasoning_effort is not None
        else resolve_env_reasoning_effort()
    )
    extra = sanitize_provider_options(provider_options, provider_name)

    kwargs: dict[str, Any] = {
        max_tokens_field: max_tokens if max_tokens is not None else default_max_tokens,
    }
    if temperature is not None:
        kwargs["temperature"] = float(temperature)
    if (
        effort is not None
        and "reasoning_effort" not in extra
        and "reasoning" not in extra
    ):
        kwargs["reasoning_effort"] = _OPENAI_COMPATIBLE_EFFORT[effort]

    # Merge explicit provider options (e.g., extra_body, reasoning, response_format, service_tier)
    kwargs.update(extra)
    return kwargs


def build_anthropic_kwargs(
    *,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    reasoning_effort: Optional[str] = None,
    provider_options: Optional[Mapping[str, Any]] = None,
    default_max_tokens: int = 4000,
) -> dict[str, Any]:
    """Build wire kwargs for Anthropic Messages API with adaptive thinking support."""
    effort = normalize_reasoning_effort(
        reasoning_effort
        if reasoning_effort is not None
        else resolve_env_reasoning_effort()
    )
    extra = sanitize_provider_options(provider_options, "anthropic")

    kwargs: dict[str, Any] = {
        "max_tokens": max_tokens if max_tokens is not None else default_max_tokens,
    }
    if effort is not None and effort != "none":
        if "thinking" not in extra:
            kwargs["thinking"] = {"type": "adaptive"}
        existing_output_config = extra.get("output_config")
        if isinstance(existing_output_config, Mapping):
            merged_output_config = dict(existing_output_config)
            merged_output_config.setdefault("effort", _ANTHROPIC_EFFORT[effort])
            extra["output_config"] = merged_output_config
        else:
            kwargs["output_config"] = {"effort": _ANTHROPIC_EFFORT[effort]}
        # Anthropic rejects temperature when thinking is enabled; omit unless explicit in extra.
    elif temperature is not None:
        kwargs["temperature"] = float(temperature)

    kwargs.update(extra)
    return kwargs


def adapt_anthropic_sdk_kwargs(
    create_fn: Any,
    kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Route kwargs unsupported by older Anthropic SDK versions via extra_body."""
    out = dict(kwargs)
    try:
        sig = inspect.signature(create_fn)
    except (TypeError, ValueError):
        return out
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return out
    if "extra_body" not in sig.parameters:
        return out

    accepted = set(sig.parameters)
    overflow: dict[str, Any] = {}
    for key in list(out):
        if key not in accepted:
            overflow[key] = out.pop(key)
    if overflow:
        existing = out.get("extra_body")
        merged = dict(existing) if isinstance(existing, Mapping) else {}
        for key, value in overflow.items():
            merged.setdefault(key, value)
        out["extra_body"] = merged
    return out


def build_gemini_config_kwargs(
    *,
    system_instruction: Optional[str] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    reasoning_effort: Optional[str] = None,
    provider_options: Optional[Mapping[str, Any]] = None,
    types_module: Any = None,
) -> dict[str, Any]:
    """Build GenerateContentConfig kwargs for Google Gemini (google-genai SDK)."""
    effort = normalize_reasoning_effort(
        reasoning_effort
        if reasoning_effort is not None
        else resolve_env_reasoning_effort()
    )
    extra = sanitize_provider_options(provider_options, "gemini")

    config_kwargs: dict[str, Any] = {}
    if system_instruction is not None:
        config_kwargs["system_instruction"] = system_instruction
    if max_tokens is not None:
        config_kwargs["max_output_tokens"] = max_tokens
    if temperature is not None:
        config_kwargs["temperature"] = float(temperature)

    if effort is not None and "thinking_config" not in extra:
        thinking_cls = getattr(types_module, "ThinkingConfig", None)
        if effort == "none":
            thinking_payload: Any = {"thinking_budget": 0}
        else:
            thinking_payload = {"thinking_level": _GEMINI_THINKING_LEVEL[effort]}
        if thinking_cls is not None:
            try:
                config_kwargs["thinking_config"] = thinking_cls(**thinking_payload)
            except Exception:
                # Fallback for older google-genai versions that only accept thinking_budget.
                budget = _EFFORT_TO_BUDGET[effort]
                try:
                    config_kwargs["thinking_config"] = thinking_cls(
                        thinking_budget=budget
                    )
                except Exception:
                    config_kwargs["thinking_config"] = thinking_payload
        else:
            config_kwargs["thinking_config"] = thinking_payload

    config_kwargs.update(extra)
    return config_kwargs


def build_ollama_payload_options(
    *,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    reasoning_effort: Optional[str] = None,
    provider_options: Optional[Mapping[str, Any]] = None,
    default_max_tokens: int = 4000,
    default_temperature: float = 0.7,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (top_level_fields, options_dict) for Ollama /api/generate or /api/chat."""
    effort = normalize_reasoning_effort(
        reasoning_effort
        if reasoning_effort is not None
        else resolve_env_reasoning_effort()
    )
    extra = sanitize_provider_options(provider_options, "ollama")
    options: dict[str, Any] = {
        "temperature": (
            default_temperature if temperature is None else float(temperature)
        ),
        "num_predict": default_max_tokens if max_tokens is None else max_tokens,
    }
    if isinstance(extra.get("options"), Mapping):
        options.update(extra.pop("options"))

    top_level: dict[str, Any] = {}
    if effort is not None and "think" not in extra:
        if effort == "none":
            top_level["think"] = False
        elif effort in {"low", "medium", "high"}:
            top_level["think"] = effort
        else:
            top_level["think"] = True
    top_level.update(extra)
    return top_level, options


def build_cohere_kwargs(
    *,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    reasoning_effort: Optional[str] = None,
    provider_options: Optional[Mapping[str, Any]] = None,
    default_max_tokens: int = 4000,
    default_temperature: float = 0.7,
) -> dict[str, Any]:
    """Build wire kwargs for Cohere ClientV2 chat()."""
    effort = normalize_reasoning_effort(
        reasoning_effort
        if reasoning_effort is not None
        else resolve_env_reasoning_effort()
    )
    extra = sanitize_provider_options(provider_options, "cohere")

    kwargs: dict[str, Any] = {
        "max_tokens": max_tokens if max_tokens is not None else default_max_tokens,
        "temperature": (
            default_temperature if temperature is None else float(temperature)
        ),
    }
    if effort is not None and "thinking" not in extra:
        if effort == "none":
            kwargs["thinking"] = {"type": "disabled"}
        else:
            kwargs["thinking"] = {
                "type": "enabled",
                "token_budget": _EFFORT_TO_BUDGET[effort],
            }
    kwargs.update(extra)
    return kwargs


def filter_supported_option_kwargs(
    callable_obj: Any,
    *,
    reasoning_effort: Optional[str] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    provider_options: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Return only non-None request option kwargs accepted by ``callable_obj``."""
    raw = {
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "provider_options": provider_options,
    }
    present = {k: v for k, v in raw.items() if v is not None}
    if not present:
        return {}
    try:
        params = inspect.signature(callable_obj).parameters
    except (TypeError, ValueError):
        return present
    accepts_var_kw = any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_var_kw:
        return present
    return {k: v for k, v in present.items() if k in params}


def build_native_structured_options(
    provider: Optional[str],
    schema: Mapping[str, Any],
    *,
    name: str = "llmswap_response",
) -> dict[str, Any]:
    """Build native JSON Schema wire options for providers that support grammar-constrained JSON.

    Returns a provider-namespaced ``provider_options`` dict (or ``{}`` when the
    provider uses prompt-and-retry structured validation).
    """
    if not provider or not isinstance(provider, str):
        return {}
    canonical = provider.strip().lower()
    if canonical == "google":
        canonical = "gemini"
    schema_copy = _clone_json(dict(schema))

    if canonical in {"openai", "xai", "groq", "perplexity"}:
        return {
            canonical: {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": name,
                        "strict": True,
                        "schema": schema_copy,
                    },
                }
            }
        }
    if canonical == "anthropic":
        return {
            "anthropic": {
                "output_config": {
                    "format": {
                        "type": "json_schema",
                        "schema": schema_copy,
                    }
                }
            }
        }
    if canonical == "gemini":
        return {
            "gemini": {
                "response_mime_type": "application/json",
                "response_json_schema": schema_copy,
            }
        }
    if canonical == "ollama":
        return {"ollama": {"format": schema_copy}}
    if canonical == "cohere":
        return {
            "cohere": {
                "response_format": {
                    "type": "json_object",
                    "schema": schema_copy,
                }
            }
        }
    return {}


def merge_provider_options(
    base: Optional[Mapping[str, Any]],
    override: Optional[Mapping[str, Any]],
    provider: Optional[str],
) -> Optional[dict[str, Any]]:
    """Merge provider_options layers cleanly without mutating caller inputs."""
    if not base and not override:
        return None
    if not base:
        return dict(override or {})
    if not override:
        return dict(base)
    if provider:
        canonical = provider.strip().lower()
        canonical = "gemini" if canonical == "google" else canonical
        merged = sanitize_provider_options(base, canonical)
        merged.update(sanitize_provider_options(override, canonical))
        return {canonical: merged}
    combined = dict(base)
    combined.update(override)
    return combined


__all__ = [
    "RequestOptions",
    "VALID_REASONING_EFFORTS",
    "adapt_anthropic_sdk_kwargs",
    "build_anthropic_kwargs",
    "build_cohere_kwargs",
    "build_gemini_config_kwargs",
    "build_native_structured_options",
    "build_ollama_payload_options",
    "build_openai_kwargs",
    "filter_supported_option_kwargs",
    "merge_provider_options",
    "normalize_reasoning_effort",
    "resolve_env_reasoning_effort",
    "sanitize_provider_options",
]
