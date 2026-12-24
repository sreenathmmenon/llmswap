"""Run a real routed, protected, schema-validated LLMSwap v6 request."""

from llmswap import LLMSwap

TICKET_SCHEMA = {
    "type": "object",
    "required": ["priority", "summary", "next_actions"],
    "additionalProperties": False,
    "properties": {
        "priority": {
            "type": "string",
            "enum": ["low", "medium", "high", "urgent"],
        },
        "summary": {"type": "string", "minLength": 1},
        "next_actions": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "string"},
        },
    },
}


def main() -> None:
    swap = LLMSwap(profile="balanced", data_policy="balanced")
    result = swap.run(
        """Triage this support ticket:
        Checkout requests fail with HTTP 500 for every customer in the EU region.
        The incident began after today's payment-service rollout.
        """,
        schema=TICKET_SCHEMA,
    )

    print(result.data)
    print(f"Route: {result.provider}:{result.model}")
    print(f"Policy: {result.policy}")


if __name__ == "__main__":
    main()
