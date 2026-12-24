"""Single construction path for synchronous and asynchronous providers."""

from __future__ import annotations

import importlib
import inspect
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import ModuleType
from typing import Any

from ..exceptions import ConfigurationError
from ..provider_registry import (
    PROVIDER_SPECS,
    ProviderSpec,
    get_provider_credential_env_keys,
)
from ..security import safe_error_string


@dataclass(frozen=True)
class ConstructorEnvironment:
    """Map one constructor keyword to an environment variable."""

    keyword: str
    variable: str
    required: bool = False
    default: str | None = None


# Constructor differences are data, not branches in each client. This is kept
# separate from public provider metadata until the new definitions become the
# source of truth in the later migration phase.
CONSTRUCTOR_ENVIRONMENT: dict[str, tuple[ConstructorEnvironment, ...]] = {
    "ollama": (
        ConstructorEnvironment(
            keyword="url",
            variable="OLLAMA_HOST",
            default="http://localhost:11434",
        ),
    ),
    "watsonx": (
        ConstructorEnvironment(
            keyword="project_id", variable="WATSONX_PROJECT_ID", required=True
        ),
        ConstructorEnvironment(
            keyword="url",
            variable="WATSONX_URL",
            default="https://eu-de.ml.cloud.ibm.com",
        ),
    ),
}
REQUIRE_CREDENTIAL_BEFORE_CONSTRUCTION = frozenset({"watsonx"})


class ProviderFactory:
    """Build current providers from registry metadata without client branches."""

    def __init__(
        self,
        *,
        specs: Mapping[str, ProviderSpec] = PROVIDER_SPECS,
        importer: Callable[[str], ModuleType] = importlib.import_module,
        environ: Mapping[str, str] | None = None,
        config_getter: Callable[[], object] | None = None,
    ):
        self._specs = specs
        self._importer = importer
        self._environ = os.environ if environ is None else environ
        self._config_getter = config_getter

    def _model_for(self, provider_name: str, requested: str | None) -> str:
        from ..catalog import (
            resolve_env_model,
            resolve_model_alias,
            warn_if_deprecated,
        )

        chosen: str | None = None
        if isinstance(requested, str) and requested.strip():
            chosen = requested.strip()
        else:
            env_model = resolve_env_model(provider_name, environ=self._environ)
            if env_model:
                chosen = env_model

        if chosen is None:
            configured = None
            config: Any
            try:
                if self._config_getter is None:
                    from ..config import get_config

                    config = get_config()
                else:
                    config = self._config_getter()
                configured = config.get(f"provider.models.{provider_name}")
            except (ImportError, AttributeError, OSError):
                configured = None

            if isinstance(configured, str) and configured.strip():
                chosen = configured.strip()
            else:
                chosen = self._specs[provider_name].default_model

        resolved = resolve_model_alias(provider_name, chosen, environ=self._environ)
        warn_if_deprecated(provider_name, resolved, environ=self._environ)
        return resolved

    def create(
        self,
        provider_name: str,
        *,
        model: str | None = None,
        api_key: str | None = None,
        asynchronous: bool = False,
    ):
        """Construct one registered provider using only declarative metadata."""

        normalized = str(provider_name).strip().lower()
        try:
            spec = self._specs[normalized]
        except KeyError as error:
            raise ConfigurationError(f"Unknown provider: {provider_name}") from error

        class_name = spec.async_class if asynchronous else spec.sync_class
        module_name = "llmswap.async_providers" if asynchronous else "llmswap.providers"
        try:
            module = self._importer(module_name)
            provider_class = getattr(module, class_name)
        except (ImportError, AttributeError) as error:
            raise ConfigurationError(
                f"Provider implementation for {normalized} is unavailable: "
                f"{safe_error_string(error, api_key)}"
            ) from None

        resolved_key = api_key
        if resolved_key is None and spec.env_key:
            env_keys = (
                get_provider_credential_env_keys(normalized)
                if normalized in PROVIDER_SPECS
                else (spec.env_key,)
            )
            for env_key in env_keys:
                resolved_key = self._environ.get(env_key)
                if resolved_key:
                    break
        if normalized in REQUIRE_CREDENTIAL_BEFORE_CONSTRUCTION and not resolved_key:
            raise ConfigurationError(f"{spec.env_key} environment variable required")

        kwargs = {
            "api_key": resolved_key,
            "model": self._model_for(normalized, model),
        }
        for setting in CONSTRUCTOR_ENVIRONMENT.get(normalized, ()):
            value = self._environ.get(setting.variable) or setting.default
            if setting.required and not value:
                raise ConfigurationError(
                    f"{setting.variable} environment variable required"
                )
            kwargs[setting.keyword] = value

        # Existing classes have minor constructor differences (for example,
        # Ollama has no api_key). Filter against their public signatures while
        # keeping all construction policy in this one location.
        parameters = inspect.signature(provider_class).parameters
        accepts_extra = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        accepted = {
            key: value
            for key, value in kwargs.items()
            if accepts_extra or key in parameters
        }
        return provider_class(**accepted)


_DEFAULT_FACTORY = ProviderFactory()


def create_provider(
    provider_name: str,
    *,
    model: str | None = None,
    api_key: str | None = None,
    asynchronous: bool = False,
):
    """Construct a current provider through the shared default factory."""

    return _DEFAULT_FACTORY.create(
        provider_name,
        model=model,
        api_key=api_key,
        asynchronous=asynchronous,
    )
