"""Response object for LLM queries."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional


def normalize_usage(usage: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Return usage with consistent input/output/total/reasoning/cached keys."""
    if usage is None or not isinstance(usage, dict):
        return usage
    normalized = dict(usage)
    input_tokens = (
        normalized.get("input_tokens")
        if normalized.get("input_tokens") is not None
        else (
            normalized.get("prompt_tokens")
            if normalized.get("prompt_tokens") is not None
            else normalized.get("prompt_token_count")
        )
    )
    output_tokens = (
        normalized.get("output_tokens")
        if normalized.get("output_tokens") is not None
        else (
            normalized.get("completion_tokens")
            if normalized.get("completion_tokens") is not None
            else normalized.get("candidates_token_count")
        )
    )
    if input_tokens is not None and "input_tokens" not in normalized:
        normalized["input_tokens"] = input_tokens
    if output_tokens is not None and "output_tokens" not in normalized:
        normalized["output_tokens"] = output_tokens
    if "total_tokens" not in normalized:
        if normalized.get("total_token_count") is not None:
            normalized["total_tokens"] = normalized["total_token_count"]
        elif isinstance(input_tokens, int) and isinstance(output_tokens, int):
            normalized["total_tokens"] = input_tokens + output_tokens
    return normalized


@dataclass
class LLMResponse:
    """Response from LLM query."""

    content: str
    provider: Optional[str] = None
    model: Optional[str] = None
    latency: float = 0.0
    timestamp: Optional[datetime] = None
    metadata: Optional[Dict[str, Any]] = None
    usage: Optional[Dict[str, Any]] = None
    raw_response: Optional[Any] = None
    from_cache: bool = False
    reasoning_content: Optional[str] = None

    def __post_init__(self):
        # Some provider APIs legitimately return null assistant content when a
        # tool call is selected. Keep LLMSwap's public response contract stable
        # for logging, caching and callers that use string operations.
        if self.content is None:
            self.content = ""
        elif not isinstance(self.content, str):
            raise TypeError("content must be a string or None")
        if self.timestamp is None:
            self.timestamp = datetime.now()
        if self.metadata is None:
            self.metadata = {}
        if isinstance(self.usage, dict) and self.usage:
            self.usage = normalize_usage(self.usage)

    def __str__(self):
        return f"LLMResponse(provider={self.provider}, model={self.model})"
