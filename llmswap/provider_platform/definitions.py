"""Immutable definitions for providers, deployments, models, and evidence.

These types intentionally contain configuration and catalog metadata only. They
do not construct clients, resolve credentials, perform discovery, or make
network requests.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from enum import Enum
from urllib.parse import urlsplit


class Capability(str, Enum):
    """Capabilities which routing may require for a deployed model."""

    CHAT = "chat"
    STREAMING = "streaming"
    TOOLS = "tools"
    STRUCTURED_OUTPUT = "structured_output"
    VISION_INPUT = "vision_input"
    AUDIO_INPUT = "audio_input"
    AUDIO_OUTPUT = "audio_output"
    EMBEDDINGS = "embeddings"
    RERANKING = "reranking"
    IMAGE_GENERATION = "image_generation"
    REASONING_CONTROLS = "reasoning_controls"
    SPECIALIZED_ENDPOINTS = "specialized_endpoints"


class CapabilityStatus(str, Enum):
    """Tri-state support, where unknown must not be treated as supported."""

    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


class EvidenceSource(str, Enum):
    """Provenance for a capability assertion."""

    BUILT_IN = "built_in"
    REMOTE_CATALOG = "remote_catalog"
    RUNTIME_DISCOVERY = "runtime_discovery"
    CONFORMANCE = "conformance"
    USER_OVERRIDE = "user_override"


class EndpointPolicy(str, Enum):
    """Whether a provider's endpoint is fixed or selected by a customer."""

    FIXED = "fixed"
    CUSTOMER_SUPPLIED = "customer_supplied"


class TrustMode(str, Enum):
    """The declared network locality of a deployment."""

    PUBLIC = "public"
    LOOPBACK = "loopback"
    PRIVATE = "private"


class RoutingOwner(str, Enum):
    """The single layer responsible for downstream routing and retries."""

    LLMSWAP = "llmswap"
    UPSTREAM = "upstream"


class ModelLifecycle(str, Enum):
    """Operational lifecycle of a deployed model."""

    ACTIVE = "active"
    PREVIEW = "preview"
    DEPRECATED = "deprecated"
    RETIRED = "retired"


class PriceUnit(str, Enum):
    """Unit to which a price amount applies."""

    MILLION_INPUT_TOKENS = "million_input_tokens"
    MILLION_OUTPUT_TOKENS = "million_output_tokens"
    MILLION_CACHED_INPUT_TOKENS = "million_cached_input_tokens"
    THOUSAND_IMAGES = "thousand_images"
    AUDIO_MINUTE = "audio_minute"
    REQUEST = "request"


_IDENTIFIER = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_ENV_NAME = re.compile(r"^[A-Z_][A-Z0-9_]*$")
_CREDENTIAL_SCHEMES = frozenset({"env", "keyring", "external", "adc", "iam"})
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f]")


def _require_string(value: object, field: str, *, max_length: int = 512) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if not value or value != value.strip():
        raise ValueError(f"{field} must be non-empty without surrounding whitespace")
    if len(value) > max_length:
        raise ValueError(f"{field} must not exceed {max_length} characters")
    if _CONTROL_CHARACTERS.search(value):
        raise ValueError(f"{field} must not contain control characters")
    return value


def _require_identifier(value: object, field: str) -> str:
    text = _require_string(value, field, max_length=128)
    if not _IDENTIFIER.fullmatch(text):
        raise ValueError(
            f"{field} must start with a lowercase letter or digit and contain "
            "only lowercase letters, digits, '.', '_' or '-'"
        )
    return text


def _optional_string(value: object, field: str, *, max_length: int = 512) -> None:
    if value is not None:
        _require_string(value, field, max_length=max_length)


def _require_enum(value: object, expected: type, field: str) -> None:
    if not isinstance(value, expected):
        raise TypeError(f"{field} must be a {expected.__name__}")


def _validate_url(value: object, field: str, *, allow_http: bool = True) -> None:
    url = _require_string(value, field, max_length=2048)
    parsed = urlsplit(url)
    allowed_schemes = {"https", "http"} if allow_http else {"https"}
    if parsed.scheme not in allowed_schemes or not parsed.hostname:
        scheme_text = "HTTP(S)" if allow_http else "HTTPS"
        raise ValueError(f"{field} must be an absolute {scheme_text} URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{field} must not contain credentials")
    if parsed.query or parsed.fragment:
        raise ValueError(f"{field} must not contain a query or fragment")


def _validate_credential_reference(value: object, field: str) -> None:
    reference = _require_string(value, field, max_length=256)
    scheme, separator, identifier = reference.partition(":")
    if not separator or scheme not in _CREDENTIAL_SCHEMES or not identifier:
        raise ValueError(
            f"{field} must be a supported credential reference, not a secret value"
        )
    if scheme == "env" and not _ENV_NAME.fullmatch(identifier):
        raise ValueError(f"{field} contains an invalid environment variable name")
    if identifier != identifier.strip() or _CONTROL_CHARACTERS.search(identifier):
        raise ValueError(f"{field} contains an invalid credential identifier")


def _validate_timestamp(value: object, field: str) -> None:
    if value is None:
        return
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must include timezone information")


def _timestamp(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


@dataclass(frozen=True)
class ProviderDefinition:
    """Stable provider metadata, separate from customer destinations."""

    provider_id: str
    display_name: str
    protocol: str
    endpoint_policy: EndpointPolicy
    default_base_url: str | None = None
    credential_refs: tuple[str, ...] = ()
    documentation_url: str | None = None
    optional_dependency: str | None = None

    def __post_init__(self) -> None:
        _require_identifier(self.provider_id, "provider_id")
        _require_string(self.display_name, "display_name", max_length=160)
        _require_identifier(self.protocol, "protocol")
        _require_enum(self.endpoint_policy, EndpointPolicy, "endpoint_policy")
        if not isinstance(self.credential_refs, tuple):
            raise TypeError("credential_refs must be a tuple")
        for index, reference in enumerate(self.credential_refs):
            _validate_credential_reference(reference, f"credential_refs[{index}]")
        if len(set(self.credential_refs)) != len(self.credential_refs):
            raise ValueError("credential_refs must not contain duplicates")
        if self.default_base_url is not None:
            _validate_url(self.default_base_url, "default_base_url")
        if self.endpoint_policy is EndpointPolicy.FIXED and not self.default_base_url:
            raise ValueError("fixed providers require default_base_url")
        if self.documentation_url is not None:
            _validate_url(self.documentation_url, "documentation_url", allow_http=False)
        _optional_string(
            self.optional_dependency, "optional_dependency", max_length=128
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "provider_id": self.provider_id,
            "display_name": self.display_name,
            "protocol": self.protocol,
            "endpoint_policy": self.endpoint_policy.value,
            "default_base_url": self.default_base_url,
            "credential_refs": list(self.credential_refs),
            "documentation_url": self.documentation_url,
            "optional_dependency": self.optional_dependency,
        }


@dataclass(frozen=True)
class Deployment:
    """A configured destination that uses a provider definition."""

    alias: str
    provider_id: str
    base_url: str | None = None
    credential_ref: str | None = None
    trust_mode: TrustMode = TrustMode.PUBLIC
    routing_owner: RoutingOwner = RoutingOwner.LLMSWAP
    region: str | None = None
    organization: str | None = None
    project: str | None = None
    enabled: bool = True
    routing_weight: float = 1.0

    def __post_init__(self) -> None:
        _require_identifier(self.alias, "alias")
        _require_identifier(self.provider_id, "provider_id")
        if self.base_url is not None:
            _validate_url(self.base_url, "base_url")
        if self.credential_ref is not None:
            _validate_credential_reference(self.credential_ref, "credential_ref")
        _require_enum(self.trust_mode, TrustMode, "trust_mode")
        _require_enum(self.routing_owner, RoutingOwner, "routing_owner")
        for field, value in (
            ("region", self.region),
            ("organization", self.organization),
            ("project", self.project),
        ):
            _optional_string(value, field, max_length=256)
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be a bool")
        if isinstance(self.routing_weight, bool) or not isinstance(
            self.routing_weight, (int, float)
        ):
            raise TypeError("routing_weight must be a number")
        if not math.isfinite(float(self.routing_weight)) or self.routing_weight <= 0:
            raise ValueError("routing_weight must be finite and greater than zero")

    def to_dict(self) -> dict[str, object]:
        return {
            "alias": self.alias,
            "provider_id": self.provider_id,
            "base_url": self.base_url,
            "credential_ref": self.credential_ref,
            "trust_mode": self.trust_mode.value,
            "routing_owner": self.routing_owner.value,
            "region": self.region,
            "organization": self.organization,
            "project": self.project,
            "enabled": self.enabled,
            "routing_weight": float(self.routing_weight),
        }

    @classmethod
    def from_config(cls, alias: str, value: Mapping[str, object]) -> Deployment:
        """Build a typed deployment from the compact schema-v4 YAML shape."""

        if not isinstance(value, Mapping):
            raise TypeError("deployment config must be a mapping")
        allowed = {
            "provider",
            "base_url",
            "credential_env",
            "trust_mode",
            "routing_owner",
            "region",
            "organization",
            "project",
            "enabled",
            "routing_weight",
        }
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(
                "deployment config contains unknown fields: "
                + ", ".join(sorted(str(item) for item in unknown))
            )
        provider_id = value.get("provider")
        if not isinstance(provider_id, str):
            raise TypeError("deployment provider must be a string")
        credential_env = value.get("credential_env")
        if credential_env is not None and not isinstance(credential_env, str):
            raise TypeError("deployment credential_env must be a string")
        optional_strings: dict[str, str | None] = {}
        for field in ("base_url", "region", "organization", "project"):
            field_value = value.get(field)
            if field_value is not None and not isinstance(field_value, str):
                raise TypeError(f"deployment {field} must be a string")
            optional_strings[field] = field_value
        enabled = value.get("enabled", True)
        if not isinstance(enabled, bool):
            raise TypeError("deployment enabled must be a bool")
        routing_weight_value = value.get("routing_weight", 1.0)
        if isinstance(routing_weight_value, bool) or not isinstance(
            routing_weight_value, (int, float)
        ):
            raise TypeError("deployment routing_weight must be a number")
        routing_weight = float(routing_weight_value)
        try:
            trust_mode = TrustMode(value.get("trust_mode", TrustMode.PUBLIC.value))
        except ValueError as error:
            raise ValueError("deployment trust_mode is invalid") from error
        try:
            routing_owner = RoutingOwner(
                value.get("routing_owner", RoutingOwner.LLMSWAP.value)
            )
        except ValueError as error:
            raise ValueError("deployment routing_owner is invalid") from error
        return cls(
            alias=alias,
            provider_id=provider_id,
            base_url=optional_strings["base_url"],
            credential_ref=(
                f"env:{credential_env}" if credential_env is not None else None
            ),
            trust_mode=trust_mode,
            routing_owner=routing_owner,
            region=optional_strings["region"],
            organization=optional_strings["organization"],
            project=optional_strings["project"],
            enabled=enabled,
            routing_weight=routing_weight,
        )

    def to_config_dict(self) -> dict[str, object]:
        """Serialize schema-v4 config without ever serializing a secret value."""

        result: dict[str, object] = {
            "provider": self.provider_id,
            "routing_owner": self.routing_owner.value,
            "trust_mode": self.trust_mode.value,
        }
        if self.base_url is not None:
            result["base_url"] = self.base_url
        if self.credential_ref is not None:
            scheme, _, identifier = self.credential_ref.partition(":")
            if scheme != "env":
                raise ValueError(
                    "schema-v4 YAML currently persists only env credential references"
                )
            result["credential_env"] = identifier
        for field in ("region", "organization", "project"):
            value = getattr(self, field)
            if value is not None:
                result[field] = value
        if not self.enabled:
            result["enabled"] = False
        if self.routing_weight != 1.0:
            result["routing_weight"] = float(self.routing_weight)
        return result


@dataclass(frozen=True)
class ModelFamily:
    """Vendor-independent identity and licensing metadata for a model family."""

    family_id: str
    display_name: str
    publisher: str
    open_weight: bool = False
    license_id: str | None = None
    license_url: str | None = None
    source_url: str | None = None

    def __post_init__(self) -> None:
        _require_string(self.family_id, "family_id", max_length=256)
        if ":" in self.family_id:
            raise ValueError("family_id must not contain ':'")
        _require_string(self.display_name, "display_name", max_length=160)
        _require_string(self.publisher, "publisher", max_length=160)
        if not isinstance(self.open_weight, bool):
            raise TypeError("open_weight must be a bool")
        _optional_string(self.license_id, "license_id", max_length=256)
        for field, value in (
            ("license_url", self.license_url),
            ("source_url", self.source_url),
        ):
            if value is not None:
                _validate_url(value, field, allow_http=False)
        if self.open_weight and (not self.license_id or not self.source_url):
            raise ValueError(
                "open-weight model families require license_id and source_url"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "family_id": self.family_id,
            "display_name": self.display_name,
            "publisher": self.publisher,
            "open_weight": self.open_weight,
            "license_id": self.license_id,
            "license_url": self.license_url,
            "source_url": self.source_url,
        }


@dataclass(frozen=True)
class CapabilityEvidence:
    """A tri-state capability assertion and its explicit provenance."""

    capability: Capability
    status: CapabilityStatus
    source: EvidenceSource
    observed_at: datetime | None = None
    source_url: str | None = None

    def __post_init__(self) -> None:
        _require_enum(self.capability, Capability, "capability")
        _require_enum(self.status, CapabilityStatus, "status")
        _require_enum(self.source, EvidenceSource, "source")
        _validate_timestamp(self.observed_at, "observed_at")
        if self.source_url is not None:
            _validate_url(self.source_url, "source_url", allow_http=False)

    def to_dict(self) -> dict[str, object]:
        return {
            "capability": self.capability.value,
            "status": self.status.value,
            "source": self.source.value,
            "observed_at": _timestamp(self.observed_at),
            "source_url": self.source_url,
        }


@dataclass(frozen=True)
class PriceRecord:
    """A sourced, point-in-time price. Missing records mean unknown price."""

    amount: Decimal
    unit: PriceUnit
    currency: str = "USD"
    source_url: str | None = None
    observed_at: datetime | None = None

    def __post_init__(self) -> None:
        if isinstance(self.amount, bool):
            raise TypeError("amount must be a Decimal or finite number")
        try:
            amount = Decimal(str(self.amount))
        except (InvalidOperation, ValueError):
            raise TypeError("amount must be a Decimal or finite number")
        if not amount.is_finite() or amount < 0:
            raise ValueError("amount must be finite and non-negative")
        object.__setattr__(self, "amount", amount)
        _require_enum(self.unit, PriceUnit, "unit")
        if not isinstance(self.currency, str) or not re.fullmatch(
            r"[A-Z]{3}", self.currency
        ):
            raise ValueError("currency must be a three-letter uppercase code")
        if self.source_url is not None:
            _validate_url(self.source_url, "source_url", allow_http=False)
        _validate_timestamp(self.observed_at, "observed_at")

    def to_dict(self) -> dict[str, object]:
        return {
            "amount": str(self.amount),
            "unit": self.unit.value,
            "currency": self.currency,
            "source_url": self.source_url,
            "observed_at": _timestamp(self.observed_at),
        }


@dataclass(frozen=True)
class DeployedModel:
    """A provider model ID served by one deployment."""

    deployment_alias: str
    provider_model_id: str
    family_id: str
    display_name: str | None = None
    lifecycle: ModelLifecycle = ModelLifecycle.ACTIVE
    context_window: int | None = None
    max_output_tokens: int | None = None
    capabilities: tuple[CapabilityEvidence, ...] = ()
    prices: tuple[PriceRecord, ...] = ()
    catalog_source: str = "built_in"
    verified_at: datetime | None = None

    def __post_init__(self) -> None:
        _require_identifier(self.deployment_alias, "deployment_alias")
        _require_string(self.provider_model_id, "provider_model_id", max_length=512)
        _require_string(self.family_id, "family_id", max_length=256)
        if ":" in self.family_id:
            raise ValueError("family_id must not contain ':'")
        _optional_string(self.display_name, "display_name", max_length=256)
        _require_enum(self.lifecycle, ModelLifecycle, "lifecycle")
        for field, value in (
            ("context_window", self.context_window),
            ("max_output_tokens", self.max_output_tokens),
        ):
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise TypeError(f"{field} must be an integer")
                if value <= 0:
                    raise ValueError(f"{field} must be greater than zero")
        if (
            self.context_window is not None
            and self.max_output_tokens is not None
            and self.max_output_tokens > self.context_window
        ):
            raise ValueError("max_output_tokens must not exceed context_window")
        if not isinstance(self.capabilities, tuple):
            raise TypeError("capabilities must be a tuple")
        if not all(isinstance(item, CapabilityEvidence) for item in self.capabilities):
            raise TypeError("capabilities must contain CapabilityEvidence values")
        names = [item.capability for item in self.capabilities]
        if len(set(names)) != len(names):
            raise ValueError("capabilities must contain one record per capability")
        if not isinstance(self.prices, tuple):
            raise TypeError("prices must be a tuple")
        if not all(isinstance(item, PriceRecord) for item in self.prices):
            raise TypeError("prices must contain PriceRecord values")
        units = [(item.currency, item.unit) for item in self.prices]
        if len(set(units)) != len(units):
            raise ValueError("prices must contain one record per currency and unit")
        _require_string(self.catalog_source, "catalog_source", max_length=256)
        _validate_timestamp(self.verified_at, "verified_at")

    @property
    def target(self) -> str:
        return format_model_target(self.deployment_alias, self.provider_model_id)

    def capability_status(self, capability: Capability) -> CapabilityStatus:
        _require_enum(capability, Capability, "capability")
        for item in self.capabilities:
            if item.capability is capability:
                return item.status
        return CapabilityStatus.UNKNOWN

    def to_dict(self) -> dict[str, object]:
        return {
            "deployment_alias": self.deployment_alias,
            "provider_model_id": self.provider_model_id,
            "target": self.target,
            "family_id": self.family_id,
            "display_name": self.display_name,
            "lifecycle": self.lifecycle.value,
            "context_window": self.context_window,
            "max_output_tokens": self.max_output_tokens,
            "capabilities": [item.to_dict() for item in self.capabilities],
            "prices": [item.to_dict() for item in self.prices],
            "catalog_source": self.catalog_source,
            "verified_at": _timestamp(self.verified_at),
        }


def parse_model_target(target: str) -> tuple[str, str]:
    """Split ``deployment:model-id`` at its first colon only.

    Provider model IDs are opaque: slashes and all subsequent colons are
    retained exactly.
    """

    value = _require_string(target, "target", max_length=1024)
    deployment_alias, separator, provider_model_id = value.partition(":")
    if not separator or not provider_model_id:
        raise ValueError("target must use deployment:model-id syntax")
    _require_identifier(deployment_alias, "deployment alias")
    _require_string(provider_model_id, "provider model ID", max_length=512)
    return deployment_alias, provider_model_id


def format_model_target(deployment_alias: str, provider_model_id: str) -> str:
    """Build a canonical target without interpreting the provider model ID."""

    _require_identifier(deployment_alias, "deployment alias")
    _require_string(provider_model_id, "provider model ID", max_length=512)
    return f"{deployment_alias}:{provider_model_id}"
