"""Switch only between providers configured in the current environment."""

from llmswap import LLMClient


def main():
    prompt = "Write a haiku about coding."
    with LLMClient(provider="auto") as client:
        providers = client.get_available_providers()
        if not providers:
            raise RuntimeError("Configure at least one provider API key")
        for provider in providers[:3]:
            client.set_provider(provider)
            response = client.query(prompt)
            print(f"\n{provider}:{response.model}\n{response.content}")


if __name__ == "__main__":
    main()
