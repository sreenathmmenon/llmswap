"""Conservative environment-file loading for LLMSwap.

Project directories are not automatically trusted.  Only the small set of
provider credentials and project identifiers that LLMSwap consumes directly
may be read from a project ``.env`` file.  A user's home ``.env`` may also set
the explicitly supported provider URLs below.  Existing process variables
always take precedence.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, MutableMapping
from pathlib import Path

from dotenv import dotenv_values

from .provider_registry import PROVIDER_CREDENTIAL_ENV_KEYS, PROVIDER_SPECS


def _provider_credential_keys() -> set[str]:
    keys = {
        spec.env_key for spec in PROVIDER_SPECS.values() if spec.env_key is not None
    }
    for aliases in PROVIDER_CREDENTIAL_ENV_KEYS.values():
        keys.update(aliases)
    # Retain the documented legacy xAI spelling while it remains supported by
    # the provider implementation.
    keys.add("GROK_X_AI_API_KEY")
    return keys


PROJECT_ENV_KEYS = frozenset(_provider_credential_keys() | {"WATSONX_PROJECT_ID"})
HOME_ENV_KEYS = frozenset(PROJECT_ENV_KEYS | {"WATSONX_URL", "OLLAMA_HOST"})


def _load_selected_values(
    env_file: Path,
    allowed_keys: Iterable[str],
    environ: MutableMapping[str, str],
) -> bool:
    """Load allowlisted, non-empty values without replacing the process env."""
    if not env_file.is_file():
        return False

    try:
        values = dotenv_values(env_file, interpolate=False)
    except (OSError, UnicodeError):
        return False

    allowed = set(allowed_keys)
    for name, value in values.items():
        if name in allowed and isinstance(value, str) and value.strip():
            environ.setdefault(name, value)
    return True


def load_customer_env(
    *,
    project_dir: Path | None = None,
    home_dir: Path | None = None,
    environ: MutableMapping[str, str] | None = None,
) -> list[str]:
    """Load LLMSwap's allowlisted project and home configuration.

    The returned paths identify files that were found and parsed.  Callers may
    ignore the return value; it exists for secret-safe diagnostics.
    """
    target = os.environ if environ is None else environ
    try:
        project = Path.cwd() if project_dir is None else Path(project_dir)
    except OSError:
        project = None
    home = Path.home() if home_dir is None else Path(home_dir)

    candidates = []
    if project is not None:
        project_env = project / ".env"
        home_env = home / ".env"
        try:
            project_keys = (
                HOME_ENV_KEYS
                if project_env.resolve() == home_env.resolve()
                else PROJECT_ENV_KEYS
            )
        except OSError:
            project_keys = PROJECT_ENV_KEYS
        candidates.append((project_env, project_keys))
    candidates.append((home / ".env", HOME_ENV_KEYS))

    loaded = []
    seen = set()
    for env_file, allowed_keys in candidates:
        try:
            identity = env_file.resolve()
        except OSError:
            identity = env_file.absolute()
        if identity in seen:
            continue
        seen.add(identity)
        if _load_selected_values(env_file, allowed_keys, target):
            loaded.append(str(env_file))
    return loaded
