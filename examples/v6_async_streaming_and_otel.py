"""Intermediate v6 Example: Async Streaming, Pooled AsyncLLMSwap, OTel, and Audit Logs.

Demonstrates async token streaming, pooled AsyncLLMSwap structured execution,
OpenTelemetry GenAI semantic spans, and private 0600 JSONL audit logging.

Run:
    python3 examples/v6_async_streaming_and_otel.py
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from pydantic import BaseModel, Field

from llmswap import AsyncLLMClient, AsyncLLMSwap, AuditLogger, genai_span
from llmswap.environment import load_customer_env
from llmswap.provider_registry import resolve_provider_api_key


class ArchitectureNote(BaseModel):
    pattern: str
    pros: list[str] = Field(min_length=1, max_length=3)
    tradeoff: str


async def run_async_pipeline(audit_path: Path) -> None:
    audit = AuditLogger(audit_path)

    # 1. Live async streaming on the first available streaming provider
    stream_provider = next(
        (p for p in ("openai", "anthropic", "gemini") if resolve_provider_api_key(p)),
        None,
    )
    if stream_provider is None:
        raise RuntimeError("Set OPENAI_API_KEY, ANTHROPIC_API_KEY, or GEMINI_API_KEY.")

    print(f"--- Streaming from {stream_provider}:@fast ---")
    with genai_span("stream", provider=stream_provider, model="@fast"):
        async with AsyncLLMClient(
            provider=stream_provider, model="@fast", fallback=False
        ) as client:
            async for chunk in client.stream(
                "Give 3 short words describing reliable distributed systems."
            ):
                print(chunk, end="", flush=True)
            print("\n")
            audit.emit(
                "stream",
                provider=stream_provider,
                model=getattr(client.current_provider, "model", "@fast"),
                data_policy={"action": "allow", "finding_count": 0},
            )

    # 2. Pooled AsyncLLMSwap structured call with OTel span and audit log
    print("--- Pooled AsyncLLMSwap Structured Output ---")
    async with AsyncLLMSwap(
        profile="balanced",
        data_policy="redact",
        reuse_clients=True,
    ) as swap:
        with genai_span("structured_run", provider="auto", model="balanced"):
            result = await swap.run(
                "Summarize the circuit breaker pattern for microservices.",
                output_type=ArchitectureNote,
            )
            note: ArchitectureNote = result.data
            audit.emit(
                "structured_run",
                provider=result.provider,
                model=result.model,
                data_policy=result.policy,
                usage=getattr(result.response, "usage", None),
            )
            print(f"Route: {result.provider}:{result.model}")
            print(note.model_dump_json(indent=2))

    print(f"\nPrivate 0600 JSONL audit log written to: {audit_path}")


def main() -> int:
    load_customer_env()
    audit_path = Path(tempfile.mkdtemp(prefix="llmswap-audit-")) / "events.jsonl"
    asyncio.run(run_async_pipeline(audit_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
