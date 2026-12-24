"""Central provider metadata for llmswap."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class ProviderSpec:
    """Metadata shared by clients, config, verification, and docs."""

    name: str
    default_model: str
    env_key: Optional[str]
    sync_class: str
    async_class: str
    supports_tools: bool = False
    supports_reasoning: bool = False
    supports_structured: bool = True
    supports_chat: bool = True
    is_local: bool = False
    optional_extra: Optional[str] = None


PROVIDER_SPECS: Dict[str, ProviderSpec] = {
    "anthropic": ProviderSpec(
        name="anthropic",
        default_model="claude-sonnet-5-6",
        env_key="ANTHROPIC_API_KEY",
        sync_class="AnthropicProvider",
        async_class="AsyncAnthropicProvider",
        supports_tools=True,
        supports_reasoning=True,
    ),
    "openai": ProviderSpec(
        name="openai",
        default_model="gpt-6-sol",
        env_key="OPENAI_API_KEY",
        sync_class="OpenAIProvider",
        async_class="AsyncOpenAIProvider",
        supports_tools=True,
        supports_reasoning=True,
    ),
    "gemini": ProviderSpec(
        name="gemini",
        default_model="gemini-3.8-flash",
        env_key="GEMINI_API_KEY",
        sync_class="GeminiProvider",
        async_class="AsyncGeminiProvider",
        supports_tools=True,
        supports_reasoning=True,
    ),
    "cohere": ProviderSpec(
        name="cohere",
        default_model="command-a-plus-05-2026",
        env_key="COHERE_API_KEY",
        sync_class="CoherProvider",
        async_class="AsyncCoherProvider",
        supports_reasoning=True,
    ),
    "perplexity": ProviderSpec(
        name="perplexity",
        default_model="sonar-pro",
        env_key="PERPLEXITY_API_KEY",
        sync_class="PerplexityProvider",
        async_class="AsyncPerplexityProvider",
        supports_reasoning=True,
    ),
    "watsonx": ProviderSpec(
        name="watsonx",
        default_model="ibm/granite-4-h-small",
        env_key="WATSONX_API_KEY",
        sync_class="WatsonxProvider",
        async_class="AsyncWatsonxProvider",
        optional_extra="watsonx",
    ),
    "groq": ProviderSpec(
        name="groq",
        default_model="openai/gpt-oss-120b",
        env_key="GROQ_API_KEY",
        sync_class="GroqProvider",
        async_class="AsyncGroqProvider",
        supports_tools=True,
        supports_reasoning=True,
    ),
    "ollama": ProviderSpec(
        name="ollama",
        default_model="qwen3.5:9b",
        env_key=None,
        sync_class="OllamaProvider",
        async_class="AsyncOllamaProvider",
        supports_reasoning=True,
        is_local=True,
    ),
    "xai": ProviderSpec(
        name="xai",
        default_model="grok-4.7",
        env_key="XAI_API_KEY",
        sync_class="XAIProvider",
        async_class="AsyncXAIProvider",
        supports_tools=True,
        supports_reasoning=True,
    ),
    "sarvam": ProviderSpec(
        name="sarvam",
        default_model="sarvam-105b",
        env_key="SARVAM_API_KEY",
        sync_class="SarvamProvider",
        async_class="AsyncSarvamProvider",
        supports_reasoning=True,
    ),
}

PROVIDER_ORDER: List[str] = list(PROVIDER_SPECS.keys())
DEFAULT_PROVIDER_MODELS: Dict[str, str] = {
    name: spec.default_model for name, spec in PROVIDER_SPECS.items()
}

# The Google Gen AI SDK accepts either variable and gives GOOGLE_API_KEY
# precedence when both are present. Keep the long-standing LLMSwap primary
# name in ProviderSpec for configuration compatibility while matching the SDK
# at runtime.
PROVIDER_CREDENTIAL_ENV_KEYS = {
    "gemini": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
}


def get_provider_spec(provider_name: str) -> ProviderSpec:
    """Return provider metadata or raise KeyError for unknown providers."""
    return PROVIDER_SPECS[provider_name]


def get_provider_names() -> List[str]:
    """Return providers in fallback/auto-detection order."""
    return list(PROVIDER_ORDER)


def get_provider_credential_env_keys(provider_name: str) -> tuple[str, ...]:
    """Return accepted credential variables in runtime precedence order."""
    if provider_name in PROVIDER_CREDENTIAL_ENV_KEYS:
        return PROVIDER_CREDENTIAL_ENV_KEYS[provider_name]
    env_key = get_provider_spec(provider_name).env_key
    return (env_key,) if env_key else ()


def get_provider_credential_env_label(provider_name: str) -> str:
    """Return a human-readable, secret-free credential requirement."""
    return " or ".join(get_provider_credential_env_keys(provider_name))


def resolve_provider_api_key(
    provider_name: str,
    environ: Mapping[str, str] | None = None,
) -> Optional[str]:
    """Resolve one provider credential without logging or transforming it."""
    source = os.environ if environ is None else environ
    for env_key in get_provider_credential_env_keys(provider_name):
        value = source.get(env_key)
        if value:
            return value
    return None


def probe_ollama(
    base_url: Optional[str] = None,
    *,
    timeout: float = 2.0,
    allow_private_network: bool = False,
) -> tuple[bool, Optional[int]]:
    """Probe an Ollama server through the hardened DNS-pinned HTTP transport."""
    from .provider_platform.transport import (
        HTTPTransportConfig,
        SyncHTTPTransport,
        TransportRequestError,
        TransportSecurityError,
    )

    resolved_url = (
        base_url or os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    ).rstrip("/") or "http://127.0.0.1:11434"
    try:
        config = HTTPTransportConfig(
            resolved_url,
            timeout_seconds=float(timeout),
            connect_timeout_seconds=min(float(timeout), 2.0),
            allow_private_network=allow_private_network,
        )
        with SyncHTTPTransport(config) as transport:
            response = transport.request("GET", "/api/tags")
            return response.status_code == 200, response.status_code
    except (TransportSecurityError, TransportRequestError, ValueError):
        return False, None
    except Exception:
        return False, None


def resolve_credential_ref(
    credential_ref: str,
    environ: Mapping[str, str] | None = None,
) -> Optional[str]:
    """Resolve a Deployment.credential_ref (env:VAR or keyring:service/account)."""
    if not isinstance(credential_ref, str) or ":" not in credential_ref:
        raise ValueError("credential_ref must use scheme:identifier syntax")
    scheme, _, identifier = credential_ref.partition(":")
    if scheme == "env":
        source = os.environ if environ is None else environ
        value = source.get(identifier)
        return value if value else None
    if scheme == "keyring":
        service, sep, account = identifier.partition("/")
        if not sep or not service or not account:
            raise ValueError(
                "keyring credential_ref must use keyring:service/account syntax"
            )
        try:
            import keyring
        except ImportError as error:
            raise RuntimeError(
                "OS keyring credential resolution requires pip install llmswap[keyring]"
            ) from error
        secret = keyring.get_password(service, account)
        return secret if secret else None
    raise ValueError(f"Unsupported credential_ref scheme: {scheme!r}")
