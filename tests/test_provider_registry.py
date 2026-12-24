from llmswap.provider_registry import (
    DEFAULT_PROVIDER_MODELS,
    PROVIDER_SPECS,
    get_provider_credential_env_keys,
    get_provider_names,
    resolve_provider_api_key,
)


def test_registry_contains_all_supported_providers():
    assert get_provider_names() == [
        "anthropic",
        "openai",
        "gemini",
        "cohere",
        "perplexity",
        "watsonx",
        "groq",
        "ollama",
        "xai",
        "sarvam",
    ]


def test_default_models_are_defined_for_every_provider():
    assert set(DEFAULT_PROVIDER_MODELS) == set(PROVIDER_SPECS)
    assert DEFAULT_PROVIDER_MODELS["anthropic"] == "claude-sonnet-5-6"
    assert DEFAULT_PROVIDER_MODELS["openai"] == "gpt-6-sol"
    assert DEFAULT_PROVIDER_MODELS["gemini"] == "gemini-3.8-flash"
    assert DEFAULT_PROVIDER_MODELS["watsonx"] == "ibm/granite-4-h-small"
    assert DEFAULT_PROVIDER_MODELS["ollama"] == "qwen3.5:9b"
    assert DEFAULT_PROVIDER_MODELS["xai"] == "grok-4.7"
    assert DEFAULT_PROVIDER_MODELS["sarvam"] == "sarvam-105b"


def test_gemini_credential_aliases_match_google_sdk_precedence():
    assert get_provider_credential_env_keys("gemini") == (
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
    )
    assert (
        resolve_provider_api_key(
            "gemini",
            {
                "GEMINI_API_KEY": "gemini-key",
                "GOOGLE_API_KEY": "google-key",
            },
        )
        == "google-key"
    )


def test_other_provider_credential_resolution_stays_compatible():
    assert get_provider_credential_env_keys("openai") == ("OPENAI_API_KEY",)
    assert resolve_provider_api_key("openai", {"OPENAI_API_KEY": "key"}) == "key"
