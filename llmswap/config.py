"""
Configuration management for llmswap.

Provides git-like configuration commands and user preference management.
"""

import os
import re
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .exceptions import ConfigurationError
from .private_storage import atomic_write_text, ensure_private_dir
from .provider_platform.definitions import Deployment, RoutingOwner, TrustMode
from .provider_registry import (
    DEFAULT_PROVIDER_MODELS,
    PROVIDER_SPECS,
    get_provider_names,
)


def _atomic_export_text(path: str, content: str) -> None:
    """Atomically export a private file without chmod'ing an existing parent."""

    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as temporary:
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, destination)
        try:
            os.chmod(destination, 0o600)
        except OSError:
            pass
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


class LLMSwapConfig:
    """Configuration manager for llmswap settings."""

    CONFIG_VERSION = 4

    _CREDENTIAL_ENV_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    _FORBIDDEN_DEPLOYMENT_SECRET_NAMES = frozenset(
        {
            "apikey",
            "apikeyvalue",
            "accesstoken",
            "authorization",
            "clientsecret",
            "credential",
            "credentials",
            "password",
            "secret",
            "token",
        }
    )

    def __init__(self, config_path: Optional[str] = None):
        """Initialize configuration manager.

        Args:
            config_path: Custom config file path (optional)
        """
        self.config_path = config_path or self._get_default_config_path()
        self.config_dir = Path(self.config_path).parent
        self._config_data: Dict[str, Any] = {}
        self._load_config()

    def _get_default_config_path(self) -> str:
        """Get default configuration file path."""
        config_home = os.getenv("LLMSWAP_CONFIG_HOME", os.path.expanduser("~/.llmswap"))
        return os.path.join(config_home, "config.yaml")

    def _ensure_config_dir(self):
        """Ensure configuration directory exists."""
        ensure_private_dir(self.config_dir)

        # Set secure permissions (user read/write only)
        try:
            os.chmod(self.config_dir, 0o700)
        except OSError:
            pass  # Windows doesn't support chmod

    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration values."""
        return {
            "config_version": self.CONFIG_VERSION,
            "provider": {
                "default": "auto",
                "fallback_order": [
                    *get_provider_names(),
                ],
                "models": dict(DEFAULT_PROVIDER_MODELS),
            },
            # Built-in deployment aliases deliberately match existing provider
            # names so current ``provider:model`` targets remain valid. Fixed
            # vendor URLs stay in provider definitions rather than becoming
            # user-overridable configuration.
            "deployments": self._get_default_deployments(),
            # Catalog and endpoint discovery are opt-in. Merely loading config
            # must never make a network request.
            "catalog": {
                "discovery_enabled": False,
                "remote_enabled": False,
            },
            "output": {
                "default_dir": "~/Documents/llmswap-generated",
                "auto_save": True,
                "file_naming": "timestamp",
                "permissions": "600",
                "formats": {"code": ".md", "docs": ".md", "scripts": ".sh"},
            },
            "chat": {
                "auto_clear": False,
                "context_limit": 50,
                "provider_switch_warning": True,
                "show_token_count": True,
                "show_cost": True,
            },
            "performance": {
                "cache": {
                    "enabled": False,  # Security-first default
                    "ttl": 3600,
                    "max_size_mb": 100,
                },
                "analytics": {
                    "enabled": False,  # Privacy-first default
                    "retention_days": 30,
                },
                "network": {"timeout": 30, "retry_attempts": 3, "concurrent_limit": 5},
            },
            "security": {
                "api_key_validation": True,
                "secure_storage": True,
                "data_policy": "balanced",
                "mcp": {
                    "approve_tools": True,
                    "inherit_environment": False,
                    "allow_private_network": False,
                },
                "logging": {
                    "level": "INFO",
                    "file": "~/.llmswap/logs/llmswap.log",
                    "max_size_mb": 10,
                },
            },
            "cli": {
                "quiet_mode": False,
                "color_output": True,
                "progress_bars": True,
                "confirmation_prompts": True,
            },
            "integrations": {
                "editor": "auto",
                "browser": "auto",
                "git_integration": True,
            },
            "aliases": {},
            "advanced": {
                "experimental_features": False,
                "debug_mode": False,
                "telemetry": False,
                "auto_update_check": True,
            },
        }

    def _get_default_deployments(self) -> Dict[str, Dict[str, Any]]:
        """Return safe built-in deployment records for compatibility aliases."""
        deployments = {}
        for name in get_provider_names():
            spec = PROVIDER_SPECS[name]
            deployment = Deployment(
                alias=name,
                provider_id=name,
                credential_ref=f"env:{spec.env_key}" if spec.env_key else None,
                trust_mode=(TrustMode.LOOPBACK if spec.is_local else TrustMode.PUBLIC),
                routing_owner=RoutingOwner.LLMSWAP,
            )
            deployments[name] = deployment.to_config_dict()
        return deployments

    def _load_config(self):
        """Load configuration from file, creating with defaults if not exists."""
        migrated = False
        try:
            if os.path.exists(self.config_path):
                with open(self.config_path, "r") as f:
                    self._config_data = yaml.safe_load(f) or {}
                self._config_data, migrated = self._migrate_config(self._config_data)
            else:
                # First run - create config file with defaults
                print(f"🔧 Creating config file at {self.config_path}")
                self._config_data = self._get_default_config()
                self._save_config()
                print("✅ Default configuration created")
        except Exception as e:
            raise ConfigurationError(f"Failed to load config: {e}")

        # Always merge with defaults to handle new settings
        self._config_data = self._merge_with_defaults(self._config_data)
        self._validate_deployment_credentials(self._config_data)
        if migrated:
            self._save_config()

    def _migrate_config(self, config: Dict[str, Any]):
        """Upgrade old configuration schemas without losing user choices."""
        try:
            version = int(config.get("config_version", 0))
        except (TypeError, ValueError):
            version = 0

        if version >= self.CONFIG_VERSION:
            return config, False

        if version < 3:
            self._migrate_legacy_to_v3(config)

        # Schema v4 introduces deployments and catalog policy without moving or
        # deleting the provider section. This keeps provider.default,
        # provider.fallback_order, and every explicit model choice byte-for-byte
        # equivalent as YAML scalar/list values.
        deployments = config.setdefault("deployments", {})
        for alias, deployment in self._get_default_deployments().items():
            deployments.setdefault(alias, deployment)

        catalog = config.setdefault("catalog", {})
        catalog.setdefault("discovery_enabled", False)
        catalog.setdefault("remote_enabled", False)

        config["config_version"] = self.CONFIG_VERSION

        # Preserve the exact pre-migration file once for recovery using atomic private write.
        if os.path.exists(self.config_path):
            backup_path = f"{self.config_path}.pre-v{self.CONFIG_VERSION}.bak"
            if not os.path.lexists(backup_path):
                with open(self.config_path, "r", encoding="utf-8") as original_file:
                    atomic_write_text(backup_path, original_file.read(), mode=0o600)

        return config, True

    def _migrate_legacy_to_v3(self, config: Dict[str, Any]):
        """Apply the historical v3 migration before adding v4 sections."""
        # These values were shipped as LLMSwap defaults and are now retired,
        # withdrawn, or superseded. Unknown values are user choices and remain.
        legacy_models = {
            "anthropic": {
                "claude-sonnet-4-5",
                "claude-sonnet-4-20250514",
                "claude-opus-4-20250514",
                "claude-3-7-sonnet-20250219",
                "claude-sonnet-5",
            },
            "openai": {
                "gpt-4o",
                "gpt-4o-mini",
                "gpt-4.1",
                "gpt-4.1-mini",
                "gpt-5",
                "gpt-5-mini",
                "gpt-5.2",
                "o3",
                "o3-pro",
            },
            "gemini": {
                "gemini-2.0-flash-exp",
                "gemini-2.5-flash",
                "gemini-2.5-pro",
                "gemini-3-pro-preview",
                "gemini-4-argon",
            },
            "cohere": {"command-r", "command-r-08-2024"},
            "watsonx": {
                "ibm/granite-3-8b-instruct",
                "ibm/granite-3-3-8b-instruct",
            },
            "groq": {
                "llama-3.1-8b-instant",
                "llama-3.3-70b-versatile",
                "mixtral-8x7b-32768",
            },
            "xai": {"grok-4-0709", "grok-4.3", "grok-4.3-latest"},
            "sarvam": {"sarvam-m"},
        }

        provider_config = config.setdefault("provider", {})
        models = provider_config.setdefault("models", {})
        for provider, retired_defaults in legacy_models.items():
            if models.get(provider) in retired_defaults:
                models[provider] = DEFAULT_PROVIDER_MODELS[provider]

        # Older generated configs predate xAI and Sarvam in fallback_order.
        fallback_order = provider_config.setdefault("fallback_order", [])
        for provider in get_provider_names():
            if provider not in fallback_order:
                fallback_order.append(provider)

        # Generated LLM output and workspace content can contain confidential
        # data. Tighten the old package default while preserving explicit custom
        # permission choices.
        output_config = config.setdefault("output", {})
        if output_config.get("permissions") in {None, "644"}:
            output_config["permissions"] = "600"

        security_config = config.setdefault("security", {})
        security_config.setdefault("data_policy", "balanced")
        mcp_config = security_config.setdefault("mcp", {})
        mcp_config.setdefault("approve_tools", True)
        mcp_config.setdefault("inherit_environment", False)
        mcp_config.setdefault("allow_private_network", False)

    _SAFE_CONFIG_META_KEYS = frozenset(
        {
            "credential_env",
            "credential_ref",
            "api_key_validation",
            "show_token_count",
        }
    )

    def _validate_deployment_credentials(self, config: Dict[str, Any]):
        """Reject serialized secrets anywhere in config.yaml and invalid deployments."""
        from .security import _CREDENTIAL_CATEGORIES, find_sensitive_data

        def reject_any_tree_secret(value: Any, path: tuple[str, ...] = ()) -> None:
            if isinstance(value, dict):
                for key, nested in value.items():
                    key_str = str(key)
                    normalized_key = re.sub(r"[^a-z0-9]", "", key_str.lower())
                    if key_str not in self._SAFE_CONFIG_META_KEYS and (
                        normalized_key in self._FORBIDDEN_DEPLOYMENT_SECRET_NAMES
                        or any(
                            marker in normalized_key
                            for marker in (
                                "apikey",
                                "password",
                                "secret",
                                "token",
                                "authorization",
                            )
                        )
                    ):
                        location = ".".join((*path, key_str))
                        raise ConfigurationError(
                            f"config key {location!r} cannot store serialized credentials; "
                            "use credential_env or keyring credential_ref"
                        )
                    reject_any_tree_secret(nested, (*path, key_str))
            elif isinstance(value, list):
                for index, nested in enumerate(value):
                    reject_any_tree_secret(nested, (*path, str(index)))
            elif isinstance(value, str) and value.strip():
                findings = find_sensitive_data(value)
                cred_cats = {
                    f.category for f in findings if f.category in _CREDENTIAL_CATEGORIES
                }
                if cred_cats:
                    location = ".".join(path) or "<root>"
                    raise ConfigurationError(
                        f"config value at {location!r} appears to contain a serialized secret "
                        f"({', '.join(sorted(cred_cats))}); use environment variables or keyring"
                    )

        reject_any_tree_secret(config)

        deployments = config.get("deployments", {})
        if not isinstance(deployments, dict):
            raise ConfigurationError("deployments must be a mapping")

        for alias, deployment in deployments.items():
            if not isinstance(deployment, dict):
                raise ConfigurationError(f"deployment {alias!r} must be a mapping")

            credential_env = deployment.get("credential_env")
            if credential_env is not None and (
                not isinstance(credential_env, str)
                or not self._CREDENTIAL_ENV_PATTERN.fullmatch(credential_env)
            ):
                raise ConfigurationError(
                    f"deployment {alias!r} credential_env must be an environment "
                    "variable name"
                )
            try:
                Deployment.from_config(str(alias), deployment)
            except (TypeError, ValueError) as error:
                raise ConfigurationError(
                    f"deployment {alias!r} is invalid: {error}"
                ) from error

    def _merge_with_defaults(self, user_config: Dict[str, Any]) -> Dict[str, Any]:
        """Merge user configuration with defaults."""
        defaults = self._get_default_config()

        def deep_merge(default: Dict, user: Dict) -> Dict:
            result = default.copy()
            for key, value in user.items():
                if (
                    key in result
                    and isinstance(result[key], dict)
                    and isinstance(value, dict)
                ):
                    result[key] = deep_merge(result[key], value)
                else:
                    result[key] = value
            return result

        merged = deep_merge(defaults, user_config)

        # Deployment records are atomic user-owned records. Add absent built-in
        # aliases, but never fill fields inside an explicitly configured alias
        # from a same-named built-in deployment.
        user_deployments = user_config.get("deployments")
        if isinstance(user_deployments, dict):
            deployments = self._get_default_deployments()
            deployments.update(deepcopy(user_deployments))
            merged["deployments"] = deployments

        return merged

    def _merge_user_config(
        self, current: Dict[str, Any], imported: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Merge an imported fragment over current user configuration.

        Deployment records are atomic: importing one alias replaces that alias
        but does not erase unrelated deployments or inherit stale fields.
        """

        result = deepcopy(current)
        for key, value in imported.items():
            if key == "deployments" and isinstance(value, dict):
                deployments = result.get("deployments")
                if not isinstance(deployments, dict):
                    deployments = {}
                else:
                    deployments = deepcopy(deployments)
                deployments.update(deepcopy(value))
                result[key] = deployments
            elif (
                key in result
                and isinstance(result[key], dict)
                and isinstance(value, dict)
            ):
                result[key] = self._merge_user_config(result[key], value)
            else:
                result[key] = deepcopy(value)
        return result

    def _save_config(self):
        """Save configuration to file."""
        self._ensure_config_dir()

        try:
            self._validate_deployment_credentials(self._config_data)
            content = yaml.safe_dump(
                self._config_data, default_flow_style=False, indent=2, sort_keys=False
            )
            atomic_write_text(self.config_path, content)

        except Exception as e:
            raise ConfigurationError(f"Failed to save config: {e}")

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by dot-notation key.

        Args:
            key: Configuration key (e.g., 'provider.default')
            default: Default value if key not found

        Returns:
            Configuration value
        """
        keys = key.split(".")
        value = self._config_data

        try:
            for k in keys:
                value = value[k]
            return deepcopy(value)
        except (KeyError, TypeError):
            return deepcopy(default)

    def set(self, key: str, value: Any):
        """Set configuration value by dot-notation key.

        Args:
            key: Configuration key (e.g., 'provider.default')
            value: Value to set
        """
        keys = key.split(".")
        candidate = deepcopy(self._config_data)
        config = candidate

        # Navigate to parent of target key
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        # Set the value
        config[keys[-1]] = value
        self._validate_deployment_credentials(candidate)
        self._config_data = candidate
        self._save_config()

    def unset(self, key: str):
        """Remove configuration value by dot-notation key.

        Args:
            key: Configuration key to remove
        """
        keys = key.split(".")
        candidate = deepcopy(self._config_data)
        config = candidate

        try:
            # Navigate to parent of target key
            for k in keys[:-1]:
                config = config[k]

            # Remove the key
            if keys[-1] in config:
                del config[keys[-1]]
                self._validate_deployment_credentials(candidate)
                self._config_data = candidate
                self._save_config()
        except (KeyError, TypeError):
            pass  # Key doesn't exist, no need to remove

    def get_section(self, section: str) -> Dict[str, Any]:
        """Get entire configuration section.

        Args:
            section: Section name (e.g., 'provider')

        Returns:
            Configuration section as dictionary
        """
        return self.get(section, {})

    def reset(self, section: Optional[str] = None):
        """Reset configuration to defaults.

        Args:
            section: Optional section to reset (resets all if None)
        """
        if section:
            defaults = self._get_default_config()
            if section in defaults:
                self._config_data[section] = defaults[section]
        else:
            self._config_data = self._get_default_config()

        self._save_config()

    def export_config(self, file_path: str):
        """Export configuration to file.

        Args:
            file_path: Path to export file
        """
        try:
            self._validate_deployment_credentials(self._config_data)
            content = yaml.safe_dump(
                self._config_data, default_flow_style=False, indent=2, sort_keys=False
            )
            _atomic_export_text(file_path, content)
        except Exception as e:
            raise ConfigurationError(f"Failed to export config: {e}")

    def import_config(self, file_path: str, merge: bool = False):
        """Import configuration from file.

        Args:
            file_path: Path to import file
            merge: If True, merge with existing config; if False, replace
        """
        try:
            with open(file_path, "r") as f:
                imported_config = yaml.safe_load(f) or {}

            if merge:
                if not isinstance(imported_config, dict):
                    raise ConfigurationError("imported config must be a mapping")
                candidate = self._merge_user_config(self._config_data, imported_config)
            else:
                candidate = imported_config

            # Ensure defaults are applied and validate before replacing the
            # currently usable in-memory configuration.
            candidate = self._merge_with_defaults(candidate)
            self._validate_deployment_credentials(candidate)
            self._config_data = candidate
            self._save_config()

        except Exception as e:
            raise ConfigurationError(f"Failed to import config: {e}")

    def validate(self) -> List[str]:
        """Validate configuration and return list of issues.

        Returns:
            List of validation error messages
        """
        issues = []

        # Validate provider settings
        provider_default = self.get("provider.default")
        if provider_default not in ["auto"] + self.get("provider.fallback_order", []):
            issues.append(f"Invalid default provider: {provider_default}")

        # Validate output directory
        output_dir = self.get("output.default_dir")
        if output_dir:
            expanded_dir = os.path.expanduser(output_dir)
            if not os.path.exists(os.path.dirname(expanded_dir)):
                issues.append(f"Output directory parent does not exist: {output_dir}")

        # Validate numeric settings
        numeric_settings = [
            ("performance.cache.ttl", int),
            ("performance.cache.max_size_mb", int),
            ("performance.network.timeout", int),
            ("performance.network.retry_attempts", int),
            ("performance.network.concurrent_limit", int),
            ("chat.context_limit", int),
        ]

        for setting, expected_type in numeric_settings:
            value = self.get(setting)
            if value is not None and not isinstance(value, expected_type):
                issues.append(
                    f"Invalid type for {setting}: expected {expected_type.__name__}"
                )

        return issues

    def doctor(self) -> Dict[str, Any]:
        """Check configuration health and suggest fixes.

        Returns:
            Dictionary with diagnosis and suggested fixes
        """
        issues = self.validate()
        suggestions = []

        # Check for common misconfigurations
        if not self.get("performance.cache.enabled") and self.get(
            "performance.analytics.enabled"
        ):
            suggestions.append("Consider enabling cache for better analytics data")

        if self.get("provider.default") == "auto" and not os.getenv(
            "ANTHROPIC_API_KEY"
        ):
            suggestions.append("Set a specific default provider or configure API keys")

        return {
            "issues": issues,
            "suggestions": suggestions,
            "config_path": self.config_path,
            "config_exists": os.path.exists(self.config_path),
        }

    def list_all(self) -> Dict[str, Any]:
        """Get complete configuration."""
        return deepcopy(self._config_data)


# Global config instance
_global_config = None


def get_config() -> LLMSwapConfig:
    """Get global configuration instance."""
    global _global_config
    if _global_config is None:
        _global_config = LLMSwapConfig()
    return _global_config
