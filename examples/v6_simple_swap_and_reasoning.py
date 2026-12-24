"""Simple v6 Example: Multi-Provider Swap, Logical Aliases, and Portable Reasoning.

Shows how to call one unified interface across providers, swap at runtime with
logical tier aliases (@fast, @flagship), pass portable reasoning_effort, and
read normalized token usage.

Run:
    python3 examples/v6_simple_swap_and_reasoning.py
"""

from __future__ import annotations

from llmswap import LLMClient, LLMSwapError
from llmswap.environment import load_customer_env
from llmswap.provider_registry import resolve_provider_api_key


def main() -> int:
    load_customer_env()

    candidates = [
        ("openai", "@fast", "low"),
        ("anthropic", "@fast", None),
        ("gemini", "@fast", "low"),
        ("sarvam", None, None),
    ]
    configured = [
        (prov, model, effort)
        for prov, model, effort in candidates
        if resolve_provider_api_key(prov)
    ]
    if not configured:
        print("Set at least one provider API key (e.g. OPENAI_API_KEY) to run live.")
        return 1

    first_provider, first_model, first_effort = configured[0]
    succeeded = 0
    with LLMClient(
        provider=first_provider, model=first_model, fallback=False
    ) as client:
        for index, (provider, model, effort) in enumerate(configured):
            try:
                if index > 0:
                    client.set_provider(provider, model=model)
                response = client.query(
                    "Explain eventual consistency in one crisp sentence.",
                    reasoning_effort=effort,
                )
                succeeded += 1
                print(
                    f"[{response.provider}:{response.model}] "
                    f"({response.latency:.2f}s, usage={response.usage})"
                )
                print(f"  {response.content.strip()}\n")
            except LLMSwapError as exc:
                print(f"[{provider}] skipped ({type(exc).__name__})\n")
    return 0 if succeeded > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
