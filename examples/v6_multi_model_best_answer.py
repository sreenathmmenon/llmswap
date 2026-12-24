"""Intermediate v6 Example: Multi-Model Best Answer Synthesis (Consensus + Judge).

Queries multiple independent models in parallel, anonymizes candidate answers,
and synthesizes one cross-checked Best Answer with explicit agreement,
disagreements, and cautions.

Run:
    python3 examples/v6_multi_model_best_answer.py
"""

from __future__ import annotations

from llmswap import LLMClient, ModelTarget
from llmswap.environment import load_customer_env
from llmswap.provider_registry import resolve_provider_api_key


def main() -> int:
    load_customer_env()

    targets: list[ModelTarget] = []
    if resolve_provider_api_key("openai"):
        targets.append(ModelTarget(provider="openai", model="@fast"))
    if resolve_provider_api_key("anthropic"):
        targets.append(ModelTarget(provider="anthropic", model="@fast"))
    if resolve_provider_api_key("sarvam"):
        targets.append(ModelTarget(provider="sarvam", model="sarvam-105b"))

    if not targets:
        print("Configure at least one provider API key to run Best Answer synthesis.")
        return 1

    cross_provider = len({t.provider for t in targets}) > 1
    question = (
        "When should a startup choose Postgres over DynamoDB for a multi-tenant "
        "SaaS backend? Keep it concise."
    )

    with LLMClient(
        provider=targets[0].provider,
        model=targets[0].model,
        fallback=False,
        data_policy="balanced",
    ) as client:
        if len(targets) >= 2:
            result = client.best_answer(
                question,
                models=targets[:3],
                judge=targets[0],
                allow_cross_provider_sharing=cross_provider,
            )
        else:
            # Same-provider multi-draft synthesis when only one provider key is set
            result = client.best_answer(question, candidate_count=2)

    print("=== BEST ANSWER ===")
    print(result.best_answer)
    print("\n=== AGREEMENT ===")
    for item in result.agreement:
        print(f"- {item}")
    print("\n=== DISAGREEMENTS ===")
    for item in result.disagreements or ["None"]:
        print(f"- {item}")
    print("\n=== CAUTIONS ===")
    for item in result.cautions or ["None"]:
        print(f"- {item}")
    print(
        f"\nAgreement level: {result.agreement_level} | "
        f"Candidates: {len(result.candidates)} | "
        f"Total time: {result.latency:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
