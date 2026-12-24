"""Opt-in live provider smoke evaluation for LLMSwap.

This utility performs billable network requests and is intentionally inert on
import. It is a diagnostic aid, not a certification or production-approval
process.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

DEFAULT_PROMPT = "Reply with exactly: LLMSwap evaluation OK"


def _evaluate_provider(provider: str, prompt: str) -> dict[str, Any]:
    """Run one live smoke request without exposing provider exception text."""
    from llmswap import LLMClient

    started = time.monotonic()
    try:
        client = LLMClient(
            provider=provider,
            cache_enabled=False,
            workspace_enabled=False,
        )
        response = client.query(prompt, cache_bypass=True)
        content = response.content if isinstance(response.content, str) else ""
        if not content.strip():
            raise ValueError("provider returned an empty response")
        return {
            "provider": provider,
            "status": "passed",
            "model": response.model,
            "latency_seconds": round(time.monotonic() - started, 3),
        }
    except Exception as exc:  # noqa: BLE001 - provider SDK exceptions are open-ended
        # Provider exceptions may contain request details or credentials. Keep
        # this report useful without serializing the original message.
        return {
            "provider": provider,
            "status": "failed",
            "error_type": type(exc).__name__,
            "latency_seconds": round(time.monotonic() - started, 3),
        }


def run_live_evaluation(
    providers: Iterable[str], prompt: str = DEFAULT_PROMPT
) -> dict[str, Any]:
    """Run explicitly selected provider checks and return an informational report."""
    from llmswap import __version__

    checks = [_evaluate_provider(provider, prompt) for provider in providers]
    return {
        "schema_version": 1,
        "llmswap_version": __version__,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "live provider smoke checks",
        "disclaimer": "Informational diagnostics only; not a production certification.",
        "checks": checks,
        "summary": {
            "passed": sum(item["status"] == "passed" for item in checks),
            "failed": sum(item["status"] == "failed" for item in checks),
        },
    }


def _write_report(report: dict[str, Any], output: Path) -> None:
    """Write a report only when the caller explicitly requests an output path."""
    destination = output.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="confirm that billable provider network requests may be made",
    )
    parser.add_argument(
        "--provider",
        action="append",
        dest="providers",
        help="provider to evaluate; repeat to test more than one",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument(
        "--output",
        type=Path,
        help="optional JSON report path; no file is written by default",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.live:
        print(
            "No checks run. Pass --live and at least one --provider to confirm "
            "billable network access.",
            file=sys.stderr,
        )
        return 2
    if not args.providers:
        print("At least one --provider is required.", file=sys.stderr)
        return 2

    # Credential discovery is intentionally delayed until after explicit live
    # confirmation. The shared loader imports only allowlisted variables.
    from llmswap.environment import load_customer_env
    from llmswap.provider_registry import get_provider_names

    supported = set(get_provider_names())
    unknown = sorted(set(args.providers) - supported)
    if unknown:
        print(f"Unsupported provider(s): {', '.join(unknown)}", file=sys.stderr)
        return 2

    load_customer_env()
    report = run_live_evaluation(args.providers, args.prompt)
    print(json.dumps(report, indent=2))
    if args.output is not None:
        _write_report(report, args.output)
        print(f"Report written to: {args.output.expanduser().resolve()}")
    return 1 if report["summary"]["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
