"""Print and optionally exercise the installed LLMSwap model defaults.

The historical filename is retained for existing links. Runtime model IDs come
from the installed package so this example does not teach retired snapshots.
"""

from llmswap import LLMClient
from llmswap.provider_registry import DEFAULT_PROVIDER_MODELS


def show_defaults():
    for provider, model in DEFAULT_PROVIDER_MODELS.items():
        print(f"{provider:12} {model}")


def ask(provider, prompt):
    with LLMClient(provider=provider, fallback=False) as client:
        response = client.chat(prompt)
        print(f"{provider}:{response.model}\n{response.content}")


if __name__ == "__main__":
    show_defaults()
    # Uncomment after configuring this provider:
    # ask("openai", "Explain provider abstraction in three bullets.")
