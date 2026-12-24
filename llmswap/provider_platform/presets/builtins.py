"""Declarative protocol settings for OpenAI-shaped providers and self-hosted proxies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ..adapters.openai_compatible import OpenAICompatibleConfig
from ..transport import HTTPTransportConfig


@dataclass(frozen=True)
class OpenAICompatiblePreset:
    """Validated, secret-free wire policy for one OpenAI-compatible provider."""

    preset_id: str
    base_url: str
    chat_path: str
    models_path: str | None = None
    auth_header: str = "Authorization"
    auth_scheme: str = "Bearer"
    timeout_seconds: float = 600.0
    connect_timeout_seconds: float = 5.0
    stream_include_usage: bool = False
    response_extra_fields: tuple[str, ...] = ()
    allow_private_network: bool = False

    def __post_init__(self) -> None:
        HTTPTransportConfig(
            self.base_url,
            timeout_seconds=self.timeout_seconds,
            connect_timeout_seconds=self.connect_timeout_seconds,
            allow_private_network=self.allow_private_network,
        )
        OpenAICompatibleConfig(
            deployment_alias=self.preset_id,
            auth_header=self.auth_header,
            auth_scheme=self.auth_scheme,
            chat_path=self.chat_path,
            models_path=self.models_path,
            provider_namespace=self.preset_id,
            stream_include_usage=self.stream_include_usage,
            response_extra_fields=self.response_extra_fields,
        )

    def transport_config(
        self, *, timeout_seconds: float | None = None
    ) -> HTTPTransportConfig:
        timeout = self.timeout_seconds if timeout_seconds is None else timeout_seconds
        connect_timeout = min(self.connect_timeout_seconds, timeout)
        return HTTPTransportConfig(
            self.base_url,
            timeout_seconds=timeout,
            connect_timeout_seconds=connect_timeout,
            allow_private_network=self.allow_private_network,
        )

    def adapter_config(self, api_key: str) -> OpenAICompatibleConfig:
        return OpenAICompatibleConfig(
            deployment_alias=self.preset_id,
            api_key=api_key,
            auth_header=self.auth_header,
            auth_scheme=self.auth_scheme,
            chat_path=self.chat_path,
            models_path=self.models_path,
            provider_namespace=self.preset_id,
            stream_include_usage=self.stream_include_usage,
            response_extra_fields=self.response_extra_fields,
        )


BUILTIN_OPENAI_COMPATIBLE_PRESETS: Mapping[str, OpenAICompatiblePreset] = (
    MappingProxyType(
        {
            "openai": OpenAICompatiblePreset(
                preset_id="openai",
                base_url="https://api.openai.com",
                chat_path="/v1/chat/completions",
                models_path="/v1/models",
                stream_include_usage=True,
            ),
            "perplexity": OpenAICompatiblePreset(
                preset_id="perplexity",
                base_url="https://api.perplexity.ai",
                chat_path="/chat/completions",
                models_path=None,
                response_extra_fields=("citations", "search_results"),
            ),
            "xai": OpenAICompatiblePreset(
                preset_id="xai",
                base_url="https://api.x.ai",
                chat_path="/v1/chat/completions",
                models_path="/v1/models",
            ),
            "groq": OpenAICompatiblePreset(
                preset_id="groq",
                base_url="https://api.groq.com",
                chat_path="/openai/v1/chat/completions",
                models_path="/openai/v1/models",
            ),
            "deepseek": OpenAICompatiblePreset(
                preset_id="deepseek",
                base_url="https://api.deepseek.com",
                chat_path="/v1/chat/completions",
                models_path="/v1/models",
            ),
            "openrouter": OpenAICompatiblePreset(
                preset_id="openrouter",
                base_url="https://openrouter.ai",
                chat_path="/api/v1/chat/completions",
                models_path="/api/v1/models",
            ),
            "mistral": OpenAICompatiblePreset(
                preset_id="mistral",
                base_url="https://api.mistral.ai",
                chat_path="/v1/chat/completions",
                models_path="/v1/models",
            ),
            "together": OpenAICompatiblePreset(
                preset_id="together",
                base_url="https://api.together.xyz",
                chat_path="/v1/chat/completions",
                models_path="/v1/models",
            ),
            "fireworks": OpenAICompatiblePreset(
                preset_id="fireworks",
                base_url="https://api.fireworks.ai",
                chat_path="/inference/v1/chat/completions",
                models_path="/inference/v1/models",
            ),
            "sarvam": OpenAICompatiblePreset(
                preset_id="sarvam",
                base_url="https://api.sarvam.ai",
                chat_path="/v1/chat/completions",
                models_path=None,
                auth_header="api-subscription-key",
                auth_scheme="",
            ),
        }
    )
)


def get_openai_compatible_preset(name: str) -> OpenAICompatiblePreset:
    """Return one immutable built-in preset without accepting URL overrides."""

    return BUILTIN_OPENAI_COMPATIBLE_PRESETS[name]


def custom_openai_compatible_preset(
    preset_id: str,
    base_url: str,
    *,
    chat_path: str = "/v1/chat/completions",
    models_path: str | None = "/v1/models",
    allow_private_network: bool = False,
    timeout_seconds: float = 120.0,
) -> OpenAICompatiblePreset:
    """Build a validated preset for vLLM, LiteLLM Proxy, or self-hosted endpoints."""

    return OpenAICompatiblePreset(
        preset_id=preset_id,
        base_url=base_url,
        chat_path=chat_path,
        models_path=models_path,
        allow_private_network=allow_private_network,
        timeout_seconds=timeout_seconds,
    )


__all__ = [
    "BUILTIN_OPENAI_COMPATIBLE_PRESETS",
    "OpenAICompatiblePreset",
    "custom_openai_compatible_preset",
    "get_openai_compatible_preset",
]
