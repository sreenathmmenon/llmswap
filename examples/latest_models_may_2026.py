"""Compare current Anthropic models in the LLMSwap v6 catalog.

The filename is retained for existing links; model IDs are intentionally kept
current rather than preserving a runnable example with retired IDs.
"""

from llmswap import LLMClient


def main():
    prompt = "Explain the CAP theorem in two sentences."
    for model in ("claude-sonnet-5", "claude-opus-5"):
        try:
            with LLMClient(provider="anthropic", model=model, fallback=False) as client:
                response = client.chat(prompt)
                print(f"\n{model}\n{response.content}")
        except Exception as error:
            print(f"{model}: {error}")


if __name__ == "__main__":
    main()
