"""Explainable, local-first model routing for LLMSwap v6."""

import os
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .environment import load_customer_env
from .exceptions import RoutingError
from .provider_registry import PROVIDER_SPECS, resolve_provider_api_key

PROFILE_ORDER: Dict[str, Tuple[str, ...]] = {
    "balanced": (
        "gemini",
        "openai",
        "anthropic",
        "xai",
        "groq",
        "cohere",
        "sarvam",
        "perplexity",
        "watsonx",
        "ollama",
    ),
    "quality": (
        "openai",
        "anthropic",
        "gemini",
        "xai",
        "cohere",
        "perplexity",
        "watsonx",
        "groq",
        "sarvam",
        "ollama",
    ),
    "speed": (
        "groq",
        "gemini",
        "openai",
        "xai",
        "sarvam",
        "cohere",
        "anthropic",
        "perplexity",
        "watsonx",
        "ollama",
    ),
    "cost": (
        "ollama",
        "groq",
        "sarvam",
        "gemini",
        "cohere",
        "watsonx",
        "perplexity",
        "xai",
        "openai",
        "anthropic",
    ),
    "private": ("ollama",),
    "research": (
        "perplexity",
        "openai",
        "gemini",
        "anthropic",
        "xai",
        "cohere",
        "groq",
        "sarvam",
        "watsonx",
        "ollama",
    ),
}


@dataclass(frozen=True)
class RoutingPolicy:
    """Constraints and preference profile used to select a provider."""

    profile: str = "balanced"
    require_tools: bool = False
    require_reasoning: bool = False
    require_structured: bool = False
    local_only: bool = False
    allowed_providers: Tuple[str, ...] = ()
    excluded_providers: Tuple[str, ...] = ()

    def __post_init__(self):
        if self.profile not in PROFILE_ORDER:
            raise ValueError(
                f"Unknown routing profile '{self.profile}'. Choose: "
                + ", ".join(PROFILE_ORDER)
            )
        unknown = (set(self.allowed_providers) | set(self.excluded_providers)) - set(
            PROVIDER_SPECS
        )
        if unknown:
            raise ValueError(
                f"Unknown providers in routing policy: {', '.join(sorted(unknown))}"
            )


@dataclass(frozen=True)
class RouteDecision:
    """One eligible route, including a customer-readable explanation."""

    provider: str
    model: str
    profile: str
    reasons: Tuple[str, ...]
    capabilities: Tuple[str, ...]
    rank: int = 1

    def to_dict(self) -> Dict[str, object]:
        return {
            "provider": self.provider,
            "model": self.model,
            "profile": self.profile,
            "rank": self.rank,
            "reasons": list(self.reasons),
            "capabilities": list(self.capabilities),
        }


def configured_providers(include_local: bool = True) -> List[str]:
    """Return configured providers without exposing or validating credentials."""
    load_customer_env()
    configured = []
    for name, spec in PROVIDER_SPECS.items():
        if spec.is_local:
            if include_local and _ollama_is_available():
                configured.append(name)
        elif spec.env_key and resolve_provider_api_key(name):
            if name == "watsonx" and not os.getenv("WATSONX_PROJECT_ID"):
                continue
            configured.append(name)
    return configured


def configured_models() -> Dict[str, str]:
    """Return configured model overrides (env > config > built-in), resolving aliases."""
    from .catalog import resolve_env_model, resolve_model_alias

    models = {name: spec.default_model for name, spec in PROVIDER_SPECS.items()}
    try:
        from .config import get_config

        configured = get_config().get("provider.models", {})
        if isinstance(configured, dict):
            for provider, model in configured.items():
                if provider in PROVIDER_SPECS and isinstance(model, str) and model:
                    models[provider] = model
    except Exception:
        # Routing can still operate with the audited built-in catalog if a
        # damaged or inaccessible local configuration cannot be read.
        pass
    for provider in list(models):
        env_override = resolve_env_model(provider)
        if env_override:
            models[provider] = env_override
        models[provider] = resolve_model_alias(provider, models[provider])
    return models


def _ollama_is_available() -> bool:
    from .provider_registry import probe_ollama

    ok, _status = probe_ollama(timeout=0.5)
    return ok


class ModelRouter:
    """Rank eligible configured providers deterministically and explain why."""

    def __init__(
        self,
        available_providers: Optional[Sequence[str]] = None,
        provider_models: Optional[Mapping[str, str]] = None,
    ):
        available = (
            configured_providers()
            if available_providers is None
            else available_providers
        )
        self.available_providers = tuple(dict.fromkeys(available))
        from .catalog import resolve_model_alias

        raw_models = dict(provider_models or configured_models())
        self.provider_models = {
            prov: resolve_model_alias(prov, model) if isinstance(model, str) else model
            for prov, model in raw_models.items()
        }

    def ranked(self, policy: Optional[RoutingPolicy] = None) -> List[RouteDecision]:
        selected = policy or RoutingPolicy()
        order = list(PROFILE_ORDER[selected.profile])
        if selected.local_only or selected.profile == "private":
            order = [name for name in order if PROVIDER_SPECS[name].is_local]

        allowed = (
            set(selected.allowed_providers)
            if selected.allowed_providers
            else set(order)
        )
        excluded = set(selected.excluded_providers)
        available = set(self.available_providers)
        decisions: List[RouteDecision] = []

        for provider in order:
            if (
                provider not in available
                or provider not in allowed
                or provider in excluded
            ):
                continue
            spec = PROVIDER_SPECS[provider]
            if selected.require_tools and not spec.supports_tools:
                continue
            if selected.require_reasoning and not spec.supports_reasoning:
                continue
            if selected.require_structured and not spec.supports_structured:
                continue

            capabilities = ["chat"]
            if spec.supports_tools:
                capabilities.append("tools")
            if spec.supports_reasoning:
                capabilities.append("reasoning")
            if spec.supports_structured:
                capabilities.append("structured")
            if spec.is_local:
                capabilities.append("local")

            reasons = [f"eligible for the {selected.profile} profile"]
            if spec.is_local:
                reasons.append("keeps prompts on the configured local runtime")
            if selected.require_tools:
                reasons.append("supports tool calling")
            if selected.require_reasoning:
                reasons.append("supports reasoning")
            if selected.require_structured:
                reasons.append("supports structured results")

            decisions.append(
                RouteDecision(
                    provider=provider,
                    model=self.provider_models.get(provider, spec.default_model),
                    profile=selected.profile,
                    reasons=tuple(reasons),
                    capabilities=tuple(capabilities),
                    rank=len(decisions) + 1,
                )
            )
        return decisions

    def select(self, policy: Optional[RoutingPolicy] = None) -> RouteDecision:
        decisions = self.ranked(policy)
        if decisions:
            return decisions[0]
        selected = policy or RoutingPolicy()
        configured = ", ".join(self.available_providers) or "none"
        raise RoutingError(
            f"No configured provider satisfies the '{selected.profile}' routing policy "
            f"and its capability constraints. Configured providers: {configured}."
        )
