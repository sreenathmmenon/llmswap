"""Simple-to-Intermediate v6 Example: Pydantic Structured Outputs + Outbound DLP.

Demonstrates native provider JSON Schema validation (returning a typed Pydantic
BaseModel) combined with in-process outbound PII redaction before any bytes
leave your application.

Run:
    python3 examples/v6_pydantic_dlp_extraction.py
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from llmswap import LLMSwap
from llmswap.environment import load_customer_env


class SupportTicket(BaseModel):
    severity: str = Field(pattern="^(sev1|sev2|sev3)$")
    affected_services: int = Field(ge=0)
    customer_impact: str
    next_action: str


def main() -> int:
    load_customer_env()

    raw_ticket = (
        "URGENT: EU checkout latency spiked across 3 payment services after deploy "
        "v4.12. Customer escalation from alice.chen@example.com; roll back canary "
        "and notify on-call."
    )

    with LLMSwap(
        profile="balanced",
        data_policy="redact",
        reuse_clients=True,
    ) as swap:
        result = swap.run(
            f"Extract structured triage fields from this ticket:\n\n{raw_ticket}",
            output_type=SupportTicket,
        )
        ticket: SupportTicket = result.data
        print(f"Provider: {result.provider}:{result.model}")
        print(f"DLP Policy Action: {result.policy['action']}")
        print(f"Typed Output: {ticket.model_dump_json(indent=2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
