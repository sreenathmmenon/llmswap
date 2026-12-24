"""Complex v6 Example: Eval-Verified Model Migration Gate (Shadow Replay).

Before swapping a production workload from an expensive flagship model to a
faster or local candidate, replay representative samples through both models
under DataPolicy enforcement and gate deployment on schema and semantic parity.

Run:
    python3 examples/v6_shadow_eval_migration.py
"""

from __future__ import annotations

import json

from llmswap import ShadowSample
from llmswap import run_shadow_eval as run_shadow_replay
from llmswap.environment import load_customer_env
from llmswap.provider_registry import resolve_provider_api_key


def build_migration_samples() -> list[ShadowSample]:
    triage_schema = {
        "type": "object",
        "properties": {
            "category": {"type": "string", "enum": ["billing", "outage", "security"]},
            "urgent": {"type": "boolean"},
        },
        "required": ["category", "urgent"],
        "additionalProperties": False,
    }
    return [
        ShadowSample(
            sample_id="triage-outage",
            prompt=(
                "Classify this ticket as JSON with keys category (billing|outage|security) "
                "and urgent (boolean): 'Production API returning 503 for all EU users.'"
            ),
            schema=triage_schema,
            required_keywords=("outage",),
        ),
        ShadowSample(
            sample_id="triage-billing",
            prompt=(
                "Classify this ticket as JSON with keys category (billing|outage|security) "
                "and urgent (boolean): 'Please resend our January invoice PDF.'"
            ),
            schema=triage_schema,
            required_keywords=("billing",),
        ),
    ]


def main() -> int:
    load_customer_env()

    has_openai = bool(resolve_provider_api_key("openai"))
    has_anthropic = bool(resolve_provider_api_key("anthropic"))
    if has_openai and has_anthropic:
        baseline = "openai:@flagship"
        candidate = "anthropic:@fast"
    elif has_openai:
        baseline = "openai:@flagship"
        candidate = "openai:@fast"
    elif has_anthropic:
        baseline = "anthropic:@flagship"
        candidate = "anthropic:@fast"
    else:
        print("Configure OPENAI_API_KEY and/or ANTHROPIC_API_KEY to run shadow replay.")
        return 1

    report = run_shadow_replay(
        baseline=baseline,
        candidate=candidate,
        samples=build_migration_samples(),
        min_parity=0.85,
        data_policy="balanced",
    )
    print(json.dumps(report.to_dict(), indent=2))
    print(f"\nDeployment gate recommendation: {report.recommendation}")
    return 0 if report.recommendation == "swap_safe" else 1


if __name__ == "__main__":
    raise SystemExit(main())
