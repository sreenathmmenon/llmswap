"""Demo 2: Zero-Proxy Data Residency Routing and Outbound DLP Firewall.

Run locally without API keys:
    python3 examples/zero_proxy_dlp_routing_demo.py
"""

from __future__ import annotations

from llmswap import DataPolicy, DataPolicyViolation, ModelRouter, RoutingPolicy


def run_demo() -> dict:
    """Demonstrate local-first routing and zero-proxy outbound DLP."""
    router = ModelRouter(available_providers=["openai", "anthropic", "ollama"])
    private_route = router.select(RoutingPolicy(profile="private"))
    cloud_route = router.select(RoutingPolicy(profile="quality"))

    balanced = DataPolicy("balanced")
    blocked_credential = False
    try:
        balanced.protect(
            '{"api_key":"custom-secret-value-99999","note":"ship to cloud"}'
        )
    except DataPolicyViolation:
        blocked_credential = True

    redactor = DataPolicy("redact")
    redacted = redactor.protect_structured(
        {
            "customer_email": "alice@example.com",
            "credentials": {"password": "supersecret123456"},
            "task": "Summarize invoice",
        }
    )

    return {
        "private_route": f"{private_route.provider}:{private_route.model}",
        "cloud_route": f"{cloud_route.provider}:{cloud_route.model}",
        "blocked_credential": blocked_credential,
        "redacted_password": redacted.value["credentials"]["password"],
        "redacted_email": redacted.value["customer_email"],
    }


def main() -> int:
    summary = run_demo()
    print("LLMSwap Zero-Proxy Data Residency & DLP Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    return (
        0
        if (
            summary["private_route"].startswith("ollama:")
            and summary["blocked_credential"]
            and summary["redacted_password"] == "[REDACTED]"
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
