"""Compare the same prompt across providers configured by this customer."""

from llmswap import LLMClient


def compare_providers(question):
    with LLMClient(provider="auto") as discovery:
        providers = discovery.get_available_providers()
    if not providers:
        raise RuntimeError("Configure at least one provider API key")

    results = {}
    for provider in providers:
        try:
            with LLMClient(provider=provider, fallback=False) as client:
                response = client.query(question)
                results[provider] = response
        except Exception as error:
            results[provider] = error

    for provider, result in results.items():
        if isinstance(result, Exception):
            print(f"{provider}: failed ({result})")
        else:
            print(f"\n{provider}:{result.model}\n{result.content}")


if __name__ == "__main__":
    compare_providers("Explain eventual consistency in two sentences.")
