"""Golden target parsing and deterministic routing behavior."""

import pytest

from llmswap.best_answer import ModelTarget, parse_target
from llmswap.exceptions import BestAnswerError, RoutingError
from llmswap.provider_registry import DEFAULT_PROVIDER_MODELS, get_provider_names
from llmswap.routing import PROFILE_ORDER, ModelRouter, RoutingPolicy

EXPECTED_PROFILE_ORDER = {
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


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("openai:gpt-5.6", ModelTarget("openai", "gpt-5.6")),
        (" GROQ : openai/gpt-oss-120b ", ModelTarget("groq", "openai/gpt-oss-120b")),
        ("ollama:qwen3.5:9b", ModelTarget("ollama", "qwen3.5:9b")),
        (("xai", "grok-4.5"), ModelTarget("xai", "grok-4.5")),
    ],
)
def test_best_answer_target_syntax_and_first_colon_split(raw, expected):
    parsed = parse_target(raw)

    assert parsed == expected
    assert parsed.identifier == f"{expected.provider}:{expected.model}"


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("gpt-5.6", "Use provider:model"),
        ("unknown:model", "Unknown provider"),
        ("openai:  ", "Model name cannot be empty"),
    ],
)
def test_invalid_best_answer_targets_keep_customer_facing_errors(raw, message):
    with pytest.raises(BestAnswerError, match=message):
        parse_target(raw)


def test_all_routing_profile_orders_and_default_models_are_frozen():
    assert PROFILE_ORDER == EXPECTED_PROFILE_ORDER
    router = ModelRouter(get_provider_names(), provider_models=DEFAULT_PROVIDER_MODELS)

    for profile, expected in EXPECTED_PROFILE_ORDER.items():
        decisions = router.ranked(RoutingPolicy(profile=profile))
        assert tuple(decision.provider for decision in decisions) == expected
        assert [decision.rank for decision in decisions] == list(
            range(1, len(decisions) + 1)
        )
        assert all(
            decision.model == DEFAULT_PROVIDER_MODELS[decision.provider]
            for decision in decisions
        )


def test_route_decision_public_shape_and_explanation_are_stable():
    decision = ModelRouter(
        ["openai"], provider_models={"openai": "customer-approved-model"}
    ).select(RoutingPolicy(profile="quality", require_tools=True))

    assert decision.to_dict() == {
        "provider": "openai",
        "model": "customer-approved-model",
        "profile": "quality",
        "rank": 1,
        "reasons": [
            "eligible for the quality profile",
            "supports tool calling",
        ],
        "capabilities": ["chat", "tools", "reasoning", "structured"],
    }


def test_routing_capability_and_private_constraints_fail_closed():
    router = ModelRouter(
        ["perplexity", "openai"], provider_models=DEFAULT_PROVIDER_MODELS
    )
    assert router.select(RoutingPolicy(require_tools=True)).provider == "openai"

    with pytest.raises(RoutingError, match="No configured provider"):
        router.select(RoutingPolicy(profile="private"))
