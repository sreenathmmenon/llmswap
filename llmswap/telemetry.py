"""Secret-free JSONL audit logging and OpenTelemetry GenAI semantic spans."""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional

from .private_storage import open_private_append

try:
    from opentelemetry import trace as _otel_trace
except ImportError:  # pragma: no cover - optional extra llmswap[otel]
    _otel_trace = None


def _get_tracer():
    if _otel_trace is None:
        return None
    return _otel_trace.get_tracer("llmswap")


@contextmanager
def genai_span(
    operation: str,
    *,
    provider: str,
    model: str,
    profile: Optional[str] = None,
    data_policy: Optional[str] = None,
) -> Iterator[Any]:
    """Create an OpenTelemetry GenAI span when opentelemetry-api is installed.

    Never records prompts, completions, API keys, or tool arguments.
    """
    tracer = _get_tracer()
    if tracer is None:
        yield None
        return

    with tracer.start_as_current_span(f"gen_ai.{operation}") as span:
        span.set_attribute("gen_ai.operation.name", operation)
        span.set_attribute("gen_ai.system", provider)
        span.set_attribute("gen_ai.request.model", model)
        if profile:
            span.set_attribute("llmswap.route.profile", profile)
        if data_policy:
            span.set_attribute("llmswap.data_policy.mode", data_policy)
        yield span


def record_span_usage(span: Any, usage: Optional[Mapping[str, Any]]) -> None:
    """Attach normalized token counts to an active OpenTelemetry span."""
    if span is None or not isinstance(usage, Mapping):
        return
    mapping = (
        ("input_tokens", "gen_ai.usage.input_tokens"),
        ("output_tokens", "gen_ai.usage.output_tokens"),
        ("reasoning_tokens", "gen_ai.usage.reasoning_tokens"),
        ("cached_tokens", "gen_ai.usage.cached_tokens"),
    )
    for key, attr in mapping:
        val = usage.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            span.set_attribute(attr, val)


class AuditLogger:
    """Thread-safe, private (0600, O_NOFOLLOW) secret-free JSONL audit emitter."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        self._lock = threading.Lock()

    def emit(
        self,
        event_type: str,
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        profile: Optional[str] = None,
        data_policy: Optional[Mapping[str, Any]] = None,
        usage: Optional[Mapping[str, Any]] = None,
        latency_ms: Optional[int] = None,
        status: str = "ok",
        error_type: Optional[str] = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Append one secret-free JSONL audit event."""
        record: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "status": status,
        }
        if provider is not None:
            record["provider"] = provider
        if model is not None:
            record["model"] = model
        if profile is not None:
            record["profile"] = profile
        if data_policy is not None:
            record["data_policy"] = {
                "action": data_policy.get("action"),
                "finding_count": data_policy.get("finding_count", 0),
                "categories": list(data_policy.get("categories", ())),
                "changed": bool(data_policy.get("changed", False)),
            }
        if isinstance(usage, Mapping):
            safe_usage = {
                k: v
                for k, v in usage.items()
                if k
                in {
                    "input_tokens",
                    "output_tokens",
                    "total_tokens",
                    "reasoning_tokens",
                    "cached_tokens",
                }
                and isinstance(v, int)
                and not isinstance(v, bool)
            }
            if safe_usage:
                record["usage"] = safe_usage
        if latency_ms is not None:
            record["latency_ms"] = int(latency_ms)
        if error_type is not None:
            record["error_type"] = error_type
        if isinstance(extra, Mapping):
            record["metadata"] = {
                str(k): v
                for k, v in extra.items()
                if isinstance(v, (str, int, float, bool, type(None)))
            }

        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._lock:
            with open_private_append(self.path, mode=0o600) as handle:
                handle.write(line)
        return record
