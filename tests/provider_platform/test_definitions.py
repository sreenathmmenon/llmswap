from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from llmswap.provider_platform.definitions import (
    Capability,
    CapabilityEvidence,
    CapabilityStatus,
    DeployedModel,
    Deployment,
    EndpointPolicy,
    EvidenceSource,
    ModelFamily,
    PriceRecord,
    PriceUnit,
    ProviderDefinition,
    RoutingOwner,
    TrustMode,
    format_model_target,
    parse_model_target,
)

NOW = datetime(2026, 8, 5, tzinfo=timezone.utc)


def test_provider_definition_is_immutable_and_serializable():
    definition = ProviderDefinition(
        provider_id="openai",
        display_name="OpenAI",
        protocol="openai-compatible",
        endpoint_policy=EndpointPolicy.FIXED,
        default_base_url="https://api.openai.com/v1",
        credential_refs=("env:OPENAI_API_KEY",),
        documentation_url="https://platform.openai.com/docs",
    )

    assert definition.to_dict() == {
        "provider_id": "openai",
        "display_name": "OpenAI",
        "protocol": "openai-compatible",
        "endpoint_policy": "fixed",
        "default_base_url": "https://api.openai.com/v1",
        "credential_refs": ["env:OPENAI_API_KEY"],
        "documentation_url": "https://platform.openai.com/docs",
        "optional_dependency": None,
    }
    with pytest.raises(FrozenInstanceError):
        definition.provider_id = "other"


@pytest.mark.parametrize(
    "changes, error",
    [
        ({"provider_id": "OpenAI"}, ValueError),
        ({"endpoint_policy": "fixed"}, TypeError),
        ({"default_base_url": "https://user:key@example.com"}, ValueError),
        ({"credential_refs": ["env:OPENAI_API_KEY"]}, TypeError),
        ({"credential_refs": ("sk-this-is-a-secret-value",)}, ValueError),
    ],
)
def test_provider_definition_strict_validation(changes, error):
    values = {
        "provider_id": "openai",
        "display_name": "OpenAI",
        "protocol": "openai-compatible",
        "endpoint_policy": EndpointPolicy.FIXED,
        "default_base_url": "https://api.openai.com/v1",
    }
    values.update(changes)
    with pytest.raises(error):
        ProviderDefinition(**values)


def test_fixed_provider_requires_an_endpoint():
    with pytest.raises(ValueError, match="require default_base_url"):
        ProviderDefinition(
            provider_id="fixed",
            display_name="Fixed",
            protocol="openai-compatible",
            endpoint_policy=EndpointPolicy.FIXED,
        )


def test_deployment_contains_a_reference_not_a_secret():
    deployment = Deployment(
        alias="company-litellm",
        provider_id="litellm",
        base_url="https://llm.example.com/v1",
        credential_ref="env:COMPANY_LITELLM_KEY",
        trust_mode=TrustMode.PUBLIC,
        routing_owner=RoutingOwner.UPSTREAM,
        region="eu-west",
    )

    data = deployment.to_dict()
    assert data["credential_ref"] == "env:COMPANY_LITELLM_KEY"
    assert data["routing_owner"] == "upstream"
    assert "secret" not in repr(data).lower()

    with pytest.raises(ValueError, match="credential reference"):
        Deployment(
            alias="unsafe",
            provider_id="openai",
            credential_ref="sk-a-real-secret-is-not-a-reference",
        )


def test_deployment_schema_v4_config_round_trip_uses_environment_reference_only():
    config_record = {
        "provider": "openai",
        "credential_env": "COMPANY_OPENAI_KEY",
        "trust_mode": "public",
        "routing_owner": "upstream",
        "region": "ap-south",
    }
    deployment = Deployment.from_config("company-openai", config_record)

    assert deployment.credential_ref == "env:COMPANY_OPENAI_KEY"
    assert deployment.to_config_dict() == config_record

    with pytest.raises(ValueError, match="unknown fields"):
        Deployment.from_config("unsafe", {"provider": "openai", "api_key": "secret"})


def test_open_weight_family_requires_license_and_source():
    with pytest.raises(ValueError, match="license_id and source_url"):
        ModelFamily(
            family_id="meta/llama-4",
            display_name="Llama 4",
            publisher="Meta",
            open_weight=True,
        )

    family = ModelFamily(
        family_id="meta/llama-4",
        display_name="Llama 4",
        publisher="Meta",
        open_weight=True,
        license_id="llama-4-community",
        source_url="https://www.llama.com/models/llama-4/",
    )
    assert family.to_dict()["open_weight"] is True


def test_capability_evidence_is_tri_state_and_sourced():
    evidence = CapabilityEvidence(
        capability=Capability.TOOLS,
        status=CapabilityStatus.SUPPORTED,
        source=EvidenceSource.CONFORMANCE,
        observed_at=NOW,
        source_url="https://example.com/conformance/tools",
    )
    assert evidence.to_dict()["status"] == "supported"
    assert evidence.to_dict()["source"] == "conformance"

    with pytest.raises(TypeError):
        CapabilityEvidence(
            capability=Capability.TOOLS,
            status="supported",
            source=EvidenceSource.CONFORMANCE,
        )
    with pytest.raises(ValueError, match="timezone"):
        CapabilityEvidence(
            capability=Capability.TOOLS,
            status=CapabilityStatus.UNKNOWN,
            source=EvidenceSource.RUNTIME_DISCOVERY,
            observed_at=datetime(2026, 8, 5),  # noqa: DTZ001 - intentionally naive
        )


def test_price_is_exact_sourced_and_non_negative():
    price = PriceRecord(
        amount=Decimal("0.1250"),
        unit=PriceUnit.MILLION_INPUT_TOKENS,
        source_url="https://example.com/pricing",
        observed_at=NOW,
    )
    assert price.amount == Decimal("0.1250")
    assert price.to_dict()["amount"] == "0.1250"

    with pytest.raises(ValueError, match="non-negative"):
        PriceRecord(amount=Decimal("-0.01"), unit=PriceUnit.REQUEST)
    with pytest.raises(ValueError, match="three-letter"):
        PriceRecord(amount=Decimal(1), unit=PriceUnit.REQUEST, currency="usd")


def test_deployed_model_keeps_model_id_opaque_and_fails_unknown_capability_closed():
    evidence = CapabilityEvidence(
        capability=Capability.CHAT,
        status=CapabilityStatus.SUPPORTED,
        source=EvidenceSource.BUILT_IN,
    )
    model = DeployedModel(
        deployment_alias="ollama",
        provider_model_id="team/models/qwen3.5:9b:Q4_K_M",
        family_id="qwen/qwen3.5",
        context_window=32768,
        max_output_tokens=8192,
        capabilities=(evidence,),
    )

    assert model.target == "ollama:team/models/qwen3.5:9b:Q4_K_M"
    assert model.capability_status(Capability.CHAT) is CapabilityStatus.SUPPORTED
    assert model.capability_status(Capability.TOOLS) is CapabilityStatus.UNKNOWN
    assert model.to_dict()["provider_model_id"] == "team/models/qwen3.5:9b:Q4_K_M"


def test_deployed_model_rejects_duplicate_evidence_and_impossible_limits():
    evidence = CapabilityEvidence(
        capability=Capability.CHAT,
        status=CapabilityStatus.UNKNOWN,
        source=EvidenceSource.BUILT_IN,
    )
    with pytest.raises(ValueError, match="one record"):
        DeployedModel(
            deployment_alias="openai",
            provider_model_id="gpt-x",
            family_id="openai/gpt-x",
            capabilities=(evidence, evidence),
        )
    with pytest.raises(ValueError, match="must not exceed"):
        DeployedModel(
            deployment_alias="openai",
            provider_model_id="gpt-x",
            family_id="openai/gpt-x",
            context_window=10,
            max_output_tokens=11,
        )


@pytest.mark.parametrize(
    "target, expected",
    [
        ("groq:openai/gpt-oss-120b", ("groq", "openai/gpt-oss-120b")),
        ("ollama:qwen3.5:9b", ("ollama", "qwen3.5:9b")),
        ("local:org/model:version:quant", ("local", "org/model:version:quant")),
    ],
)
def test_target_parser_splits_only_the_first_colon(target, expected):
    assert parse_model_target(target) == expected
    assert format_model_target(*expected) == target


@pytest.mark.parametrize("target", ["openai", ":model", "openai:", " OpenAI:x"])
def test_target_parser_rejects_invalid_canonical_targets(target):
    with pytest.raises(ValueError):
        parse_model_target(target)
