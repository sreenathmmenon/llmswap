"""Send one query using the first configured LLMSwap provider."""

from llmswap import LLMClient


def main():
    prompt = "Explain what LLMSwap is in one sentence."
    with LLMClient(provider="auto") as client:
        response = client.query(prompt)
        print(f"Provider: {response.provider}")
        print(f"Model: {response.model}")
        print(f"Response: {response.content}")


if __name__ == "__main__":
    main()
