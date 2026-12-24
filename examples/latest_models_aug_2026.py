"""Provider defaults audited for the llmswap v6 release candidate."""

from llmswap import LLMClient
from llmswap.provider_registry import DEFAULT_PROVIDER_MODELS


def show_defaults():
    """Print the exact defaults shipped by the installed llmswap version."""
    for provider, model in DEFAULT_PROVIDER_MODELS.items():
        print(f"{provider:12} {model}")


def ask(provider: str, prompt: str):
    """Use the current default for a configured provider."""
    with LLMClient(provider=provider, fallback=False) as client:
        response = client.chat(prompt)
        print(f"[{provider} / {response.model}]\n{response.content}")


if __name__ == "__main__":
    show_defaults()
    # Uncomment after configuring the provider's API key:
    # ask("openai", "Explain why provider abstraction is useful in three bullets.")
