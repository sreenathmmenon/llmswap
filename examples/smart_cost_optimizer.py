"""Measure cache reuse with one LLMSwap client.

This example reports observed cache hits. It does not claim provider routing or
invent a dollar saving because actual savings depend on the configured model's
price and the returned token usage.
"""

from llmswap import LLMClient


def main():
    questions = [
        "What is Python?",
        "What are Python data types?",
        "What is Python?",
        "What are Python data types?",
    ]
    api_calls = 0
    cache_hits = 0

    with LLMClient(cache_enabled=True) as client:
        for question in questions:
            response = client.query(question)
            if response.from_cache:
                cache_hits += 1
                source = "cache"
            else:
                api_calls += 1
                source = "provider"
            print(f"[{source}] {question}\n{response.content[:160]}\n")

    print(f"Observed provider calls: {api_calls}")
    print(f"Observed cache hits: {cache_hits}")
    print("Use LLMSwap usage/cost records to calculate savings for your model.")


if __name__ == "__main__":
    main()
