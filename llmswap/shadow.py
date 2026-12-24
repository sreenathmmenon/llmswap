"""Eval-verified model swapping (shadow replay and quality-parity verification).

Replays a sample dataset against a baseline model and a cheaper/local candidate
model under mandatory DataPolicy enforcement, proving structural and semantic
parity before swapping production traffic.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .best_answer import ModelTarget, parse_target
from .client import LLMClient
from .exceptions import LLMSwapError
from .security import DataPolicy
from .structured import extract_json, validate_json


@dataclass(frozen=True)
class ShadowSample:
    """One deterministic replay prompt for baseline vs candidate verification."""

    prompt: str
    sample_id: str = ""
    expected: Optional[str] = None
    schema: Optional[Mapping[str, Any]] = None
    required_keywords: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ShadowCaseResult:
    """Comparison outcome for a single replayed prompt."""

    sample_id: str
    passed: bool
    parity_score: float
    schema_valid: bool
    baseline_latency_ms: int
    candidate_latency_ms: int
    latency_ratio: float
    reasons: Tuple[str, ...]
    baseline_error: Optional[str] = None
    candidate_error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "passed": self.passed,
            "parity_score": round(self.parity_score, 4),
            "schema_valid": self.schema_valid,
            "baseline_latency_ms": self.baseline_latency_ms,
            "candidate_latency_ms": self.candidate_latency_ms,
            "latency_ratio": round(self.latency_ratio, 3),
            "reasons": list(self.reasons),
            "baseline_error": self.baseline_error,
            "candidate_error": self.candidate_error,
        }


@dataclass(frozen=True)
class ShadowEvalReport:
    """Aggregate quality-parity report deciding whether a model swap is safe."""

    baseline: str
    candidate: str
    sample_count: int
    passed_count: int
    parity_rate: float
    mean_parity_score: float
    schema_pass_rate: float
    median_latency_ratio: float
    min_parity_threshold: float
    recommendation: str
    cases: Tuple[ShadowCaseResult, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "baseline": self.baseline,
            "candidate": self.candidate,
            "sample_count": self.sample_count,
            "passed_count": self.passed_count,
            "parity_rate": round(self.parity_rate, 4),
            "mean_parity_score": round(self.mean_parity_score, 4),
            "schema_pass_rate": round(self.schema_pass_rate, 4),
            "median_latency_ratio": round(self.median_latency_ratio, 3),
            "min_parity_threshold": self.min_parity_threshold,
            "recommendation": self.recommendation,
            "cases": [case.to_dict() for case in self.cases],
        }


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _token_f1_similarity(left: str, right: str) -> float:
    left_tokens = _TOKEN_RE.findall(left.lower())
    right_tokens = _TOKEN_RE.findall(right.lower())
    if not left_tokens and not right_tokens:
        return 1.0
    if not left_tokens or not right_tokens:
        return 0.0
    left_set = set(left_tokens)
    right_set = set(right_tokens)
    overlap = len(left_set & right_set)
    if overlap == 0:
        return 0.0
    precision = overlap / len(right_set)
    recall = overlap / len(left_set)
    return 2 * precision * recall / (precision + recall)


def _json_field_agreement(left: Any, right: Any) -> float:
    if type(left) is not type(right):
        return 0.0
    if isinstance(left, dict):
        keys = set(left) | set(right)
        if not keys:
            return 1.0
        matches = sum(
            _json_field_agreement(left[k], right[k])
            for k in keys
            if k in left and k in right
        )
        return matches / len(keys)
    if isinstance(left, list):
        if not left and not right:
            return 1.0
        max_len = max(len(left), len(right))
        matches = sum(_json_field_agreement(a, b) for a, b in zip(left, right))
        return matches / max_len
    return (
        1.0
        if left == right
        else (
            _token_f1_similarity(str(left), str(right))
            if isinstance(left, str)
            else 0.0
        )
    )


def load_shadow_dataset(path: str | Path) -> List[ShadowSample]:
    """Load replay samples from a JSONL or JSON array file (max 5 MiB)."""
    dataset_path = Path(path).expanduser()
    if not dataset_path.is_file():
        raise ValueError(f"Shadow dataset file not found: {dataset_path}")
    if dataset_path.stat().st_size > 5 * 1024 * 1024:
        raise ValueError("Shadow dataset exceeds 5 MiB limit")

    raw_text = dataset_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise ValueError("Shadow dataset is empty")

    if raw_text.startswith("["):
        records = json.loads(raw_text)
    else:
        records = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    if not isinstance(records, list) or not records:
        raise ValueError("Shadow dataset must contain at least one sample object")

    samples: List[ShadowSample] = []
    for index, item in enumerate(records, start=1):
        if not isinstance(item, Mapping) or not isinstance(item.get("prompt"), str):
            raise ValueError(f"Dataset sample #{index} must be an object with 'prompt'")
        keywords = item.get("required_keywords") or ()
        samples.append(
            ShadowSample(
                prompt=item["prompt"],
                sample_id=str(
                    item.get("id") or item.get("sample_id") or f"sample-{index}"
                ),
                expected=item.get("expected"),
                schema=item.get("schema"),
                required_keywords=tuple(str(k) for k in keywords),
            )
        )
    return samples


def run_shadow_eval(
    samples: Sequence[ShadowSample],
    *,
    baseline: str | ModelTarget,
    candidate: str | ModelTarget,
    data_policy: Optional[str | DataPolicy] = None,
    min_parity: float = 0.85,
    case_threshold: float = 0.70,
    client_factory: Optional[Callable[..., Any]] = None,
    evaluator: Optional[Callable[[ShadowSample, str, str], float]] = None,
) -> ShadowEvalReport:
    """Replay prompts on baseline and candidate models to prove swap parity."""
    if not samples:
        raise ValueError("samples must contain at least one ShadowSample")
    if not 0.0 < min_parity <= 1.0:
        raise ValueError("min_parity must be in (0.0, 1.0]")
    if not 0.0 < case_threshold <= 1.0:
        raise ValueError("case_threshold must be in (0.0, 1.0]")

    baseline_target = parse_target(baseline) if isinstance(baseline, str) else baseline
    candidate_target = (
        parse_target(candidate) if isinstance(candidate, str) else candidate
    )
    policy = (
        data_policy if isinstance(data_policy, DataPolicy) else DataPolicy(data_policy)
    )
    factory = client_factory or LLMClient

    baseline_client = factory(
        provider=baseline_target.provider,
        model=baseline_target.model,
        fallback=False,
        cache_enabled=False,
        data_policy=policy.mode,
    )
    candidate_client = factory(
        provider=candidate_target.provider,
        model=candidate_target.model,
        fallback=False,
        cache_enabled=False,
        data_policy=policy.mode,
    )

    cases: List[ShadowCaseResult] = []
    try:
        for index, sample in enumerate(samples, start=1):
            sample_id = sample.sample_id or f"sample-{index}"
            protected_prompt = policy.protect(
                sample.prompt, destination="shadow_eval"
            ).text

            b_start = time.monotonic()
            b_error = None
            b_text = ""
            try:
                b_resp = baseline_client.query(protected_prompt, cache_bypass=True)
                b_text = str(getattr(b_resp, "content", "") or "")
            except Exception as err:
                b_error = type(err).__name__
            b_ms = max(1, int((time.monotonic() - b_start) * 1000))

            c_start = time.monotonic()
            c_error = None
            c_text = ""
            try:
                c_resp = candidate_client.query(protected_prompt, cache_bypass=True)
                c_text = str(getattr(c_resp, "content", "") or "")
            except Exception as err:
                c_error = type(err).__name__
            c_ms = max(1, int((time.monotonic() - c_start) * 1000))

            reasons: List[str] = []
            schema_valid = True
            score = 0.0

            if b_error or c_error:
                if b_error:
                    reasons.append(f"baseline failed ({b_error})")
                if c_error:
                    reasons.append(f"candidate failed ({c_error})")
                schema_valid = sample.schema is None
                passed = False
            else:
                if sample.schema is not None:
                    try:
                        c_parsed = extract_json(c_text)
                        schema_errors = validate_json(c_parsed, sample.schema)
                        if schema_errors:
                            schema_valid = False
                            reasons.append(f"schema errors: {schema_errors[0]}")
                    except LLMSwapError as err:
                        schema_valid = False
                        reasons.append(f"invalid candidate JSON: {err}")
                        c_parsed = None
                    try:
                        b_parsed = extract_json(b_text)
                    except LLMSwapError:
                        b_parsed = None

                    if schema_valid and b_parsed is not None and c_parsed is not None:
                        score = _json_field_agreement(b_parsed, c_parsed)
                    elif schema_valid:
                        score = _token_f1_similarity(b_text, c_text)
                elif evaluator is not None:
                    score = max(0.0, min(1.0, float(evaluator(sample, b_text, c_text))))
                elif sample.expected is not None:
                    score = _token_f1_similarity(sample.expected, c_text)
                else:
                    score = _token_f1_similarity(b_text, c_text)

                missing_kw = [
                    kw
                    for kw in sample.required_keywords
                    if kw.lower() not in c_text.lower()
                ]
                if missing_kw:
                    reasons.append(f"missing keywords: {', '.join(missing_kw)}")

                passed = schema_valid and not missing_kw and score >= case_threshold
                if passed:
                    reasons.append("parity verified")
                elif score < case_threshold:
                    reasons.append(
                        f"parity score {score:.2f} below case threshold {case_threshold:.2f}"
                    )

            cases.append(
                ShadowCaseResult(
                    sample_id=sample_id,
                    passed=passed,
                    parity_score=score,
                    schema_valid=schema_valid,
                    baseline_latency_ms=b_ms,
                    candidate_latency_ms=c_ms,
                    latency_ratio=c_ms / b_ms,
                    reasons=tuple(reasons),
                    baseline_error=b_error,
                    candidate_error=c_error,
                )
            )
    finally:
        for client in (baseline_client, candidate_client):
            close = getattr(client, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    total = len(cases)
    passed_count = sum(1 for c in cases if c.passed)
    parity_rate = passed_count / total
    mean_score = sum(c.parity_score for c in cases) / total
    schema_pass_rate = sum(1 for c in cases if c.schema_valid) / total
    median_ratio = statistics.median(c.latency_ratio for c in cases)

    if parity_rate >= min_parity and schema_pass_rate == 1.0:
        recommendation = "swap_safe"
    elif parity_rate >= max(0.5, min_parity - 0.15):
        recommendation = "review_required"
    else:
        recommendation = "do_not_swap"

    return ShadowEvalReport(
        baseline=f"{baseline_target.provider}:{baseline_target.model}",
        candidate=f"{candidate_target.provider}:{candidate_target.model}",
        sample_count=total,
        passed_count=passed_count,
        parity_rate=parity_rate,
        mean_parity_score=mean_score,
        schema_pass_rate=schema_pass_rate,
        median_latency_ratio=median_ratio,
        min_parity_threshold=min_parity,
        recommendation=recommendation,
        cases=tuple(cases),
    )
