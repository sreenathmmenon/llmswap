"""Bounded, concurrency-safe comparison helpers for the local Arena."""

from __future__ import annotations

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from concurrent.futures import as_completed
from typing import Any, Callable, Dict, Iterable, List, Optional

from llmswap.security import safe_error_string

MAX_ARENA_MODELS = 8
MAX_ARENA_PROMPT_CHARS = 64 * 1024
MAX_MODEL_TARGET_CHARS = 512
MAX_CONCURRENT_ARENA_REQUESTS = 2
DEFAULT_ARENA_TIMEOUT_SECONDS = 120.0
MAX_ARENA_TIMEOUT_SECONDS = 600.0
_ARENA_CAPACITY = threading.BoundedSemaphore(MAX_CONCURRENT_ARENA_REQUESTS)
_ARENA_WORK_CAPACITY = threading.BoundedSemaphore(
    MAX_CONCURRENT_ARENA_REQUESTS * MAX_ARENA_MODELS
)


class ArenaCapacityError(RuntimeError):
    """Raised before provider calls when the local Arena is at capacity."""


def _validated_timeout(value: float) -> float:
    try:
        timeout = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Arena timeout must be a positive number") from error
    if not math.isfinite(timeout) or not 0 < timeout <= MAX_ARENA_TIMEOUT_SECONDS:
        raise ValueError(
            f"Arena timeout must be between 0 and {MAX_ARENA_TIMEOUT_SECONDS:g} seconds"
        )
    return timeout


def _reserve_work(count: int) -> None:
    acquired = 0
    for _ in range(count):
        if not _ARENA_WORK_CAPACITY.acquire(blocking=False):
            for _ in range(acquired):
                _ARENA_WORK_CAPACITY.release()
            raise ArenaCapacityError(
                "Arena worker capacity is exhausted; retry after provider calls finish"
            )
        acquired += 1


def _release_work(count: int) -> None:
    for _ in range(count):
        _ARENA_WORK_CAPACITY.release()


def _submit_reserved_work(
    executor,
    targets: List[str],
    prompt: str,
    *,
    client,
    factory: Callable[..., Any],
):
    """Submit reserved slots and transfer each slot to its Future callback."""

    futures = {}
    unsubmitted = len(targets)
    try:
        for target in targets:
            future = executor.submit(
                _query_model,
                target,
                prompt,
                injected_client=client,
                client_factory=factory,
            )
            unsubmitted -= 1
            future.add_done_callback(lambda _future: _ARENA_WORK_CAPACITY.release())
            futures[future] = target
        return futures
    except BaseException:
        # Submitted Futures own their reservations through the callback. Slots
        # that never reached submit still belong to this request.
        _release_work(unsubmitted)
        for future in futures:
            future.cancel()
        raise


def _timeout_result(target: str) -> Dict[str, Any]:
    return {
        "target": target,
        "model": _model_id_for_target(target),
        "response": None,
        "error": "Arena deadline exceeded before this model completed",
        "time": 0,
        "tokens": 0,
        "cost": None,
        "cost_known": False,
    }


def _validate_comparison(prompt: str, models: Iterable[str]) -> List[str]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt cannot be empty")
    if len(prompt) > MAX_ARENA_PROMPT_CHARS:
        raise ValueError(
            f"Prompt exceeds the {MAX_ARENA_PROMPT_CHARS}-character Arena limit"
        )
    if not isinstance(models, (list, tuple)):
        raise ValueError("Models must be a list")
    targets = list(models)
    if not targets:
        raise ValueError("Models list cannot be empty")
    if len(targets) > MAX_ARENA_MODELS:
        raise ValueError(f"Select at most {MAX_ARENA_MODELS} models")
    if any(
        not isinstance(target, str)
        or not target.strip()
        or len(target) > MAX_MODEL_TARGET_CHARS
        for target in targets
    ):
        raise ValueError("Every model target must be a non-empty bounded string")
    if len(set(targets)) != len(targets):
        raise ValueError("Model targets must be unique")
    return targets


def _default_client_factory(*, provider: str, model: str):
    from llmswap import LLMClient

    return LLMClient(
        provider=provider,
        model=model,
        fallback=False,
        cache_enabled=False,
        workspace_enabled=False,
    )


def compare_models(
    prompt: str,
    models: List[str],
    client=None,
    *,
    client_factory: Optional[Callable[..., Any]] = None,
    timeout_seconds: float = DEFAULT_ARENA_TIMEOUT_SECONDS,
) -> List[Dict[str, Any]]:
    """Query each immutable provider/model target with an isolated client.

    ``client`` remains a compatibility seam for a single-model call. Multi-model
    callers must use ``client_factory`` so mutable provider state is never shared
    across worker threads.
    """

    targets = _validate_comparison(prompt, models)
    if client is not None and len(targets) != 1:
        raise ValueError(
            "An injected client is only safe for one model; use client_factory "
            "for multi-model comparisons"
        )
    factory = client_factory or _default_client_factory
    timeout = _validated_timeout(timeout_seconds)

    results: List[Dict[str, Any]] = []
    if not _ARENA_CAPACITY.acquire(blocking=False):
        raise ArenaCapacityError(
            "Arena is busy; retry after current comparisons finish"
        )
    try:
        _reserve_work(len(targets))
        try:
            executor = ThreadPoolExecutor(
                max_workers=min(len(targets), MAX_ARENA_MODELS)
            )
        except BaseException:
            _release_work(len(targets))
            raise
        try:
            future_to_target = _submit_reserved_work(
                executor,
                targets,
                prompt,
                client=client,
                factory=factory,
            )
            try:
                for future in as_completed(future_to_target, timeout=timeout):
                    target = future_to_target[future]
                    try:
                        results.append(future.result())
                    except Exception as error:
                        results.append(_error_result(target, error))
            except FuturesTimeoutError:
                completed_targets = {item["target"] for item in results}
                for future, target in future_to_target.items():
                    if target not in completed_targets:
                        future.cancel()
                        results.append(_timeout_result(target))
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
    finally:
        _ARENA_CAPACITY.release()

    target_order = {target: index for index, target in enumerate(targets)}
    results.sort(key=lambda item: target_order.get(item["target"], len(targets)))
    return results


def _query_model(
    target: str,
    prompt: str,
    *,
    injected_client=None,
    client_factory: Callable[..., Any] = _default_client_factory,
) -> Dict[str, Any]:
    """Query one target and close every client created by this function."""

    from .models import resolve_model_target

    provider, model = resolve_model_target(target)
    started = time.monotonic()
    owned = injected_client is None
    active_client = injected_client or client_factory(provider=provider, model=model)
    try:
        if injected_client is not None:
            active_client.set_provider(provider, model=model)
        response = active_client.query(prompt)
        response_text = (
            response.content if hasattr(response, "content") else str(response)
        )
        if not isinstance(response_text, str):
            response_text = str(response_text or "")
        elapsed = max(0.0, time.monotonic() - started)

        usage = getattr(response, "usage", None) or {}
        prompt_tokens = _non_negative_int(
            usage.get("prompt_tokens", usage.get("input_tokens", len(prompt) // 4))
        )
        response_tokens = _non_negative_int(
            usage.get(
                "completion_tokens",
                usage.get("output_tokens", len(response_text) // 4),
            )
        )
        total_tokens = _non_negative_int(
            usage.get("total_tokens", prompt_tokens + response_tokens)
        )
        cost, cost_known = _estimate_cost_info(target, prompt_tokens, response_tokens)
        return {
            "target": f"{provider}:{model}",
            "model": model,
            "provider": provider,
            "response": response_text,
            "time": round(elapsed, 2),
            "tokens": total_tokens,
            "cost": round(cost, 4) if cost is not None else None,
            "cost_known": cost_known,
        }
    finally:
        if owned:
            close = getattr(active_client, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    # A completed/failed provider request remains the primary result.
                    pass


def compare_models_streaming(
    prompt: str,
    models: List[str],
    client=None,
    *,
    client_factory: Optional[Callable[..., Any]] = None,
    timeout_seconds: float = DEFAULT_ARENA_TIMEOUT_SECONDS,
):
    """Yield one completed result event per model as workers finish.

    This is deliberately result-level SSE, not token streaming. The synchronous
    public client has no universal streaming contract, so the Arena must not
    pretend all providers can stream tokens.
    """

    targets = _validate_comparison(prompt, models)
    if client is not None and len(targets) != 1:
        raise ValueError(
            "An injected client is only safe for one model; use client_factory "
            "for multi-model comparisons"
        )
    factory = client_factory or _default_client_factory
    timeout = _validated_timeout(timeout_seconds)
    if not _ARENA_CAPACITY.acquire(blocking=False):
        raise ArenaCapacityError(
            "Arena is busy; retry after current comparisons finish"
        )
    try:
        _reserve_work(len(targets))
        try:
            executor = ThreadPoolExecutor(
                max_workers=min(len(targets), MAX_ARENA_MODELS)
            )
        except BaseException:
            _release_work(len(targets))
            raise
        try:
            futures = _submit_reserved_work(
                executor,
                targets,
                prompt,
                client=client,
                factory=factory,
            )
            completed = set()
            try:
                for future in as_completed(futures, timeout=timeout):
                    target = futures[future]
                    completed.add(target)
                    try:
                        result = future.result()
                    except Exception as error:
                        result = _error_result(target, error)
                    yield {"event": "result", "done": True, **result}
            except FuturesTimeoutError:
                for future, target in futures.items():
                    if target not in completed:
                        future.cancel()
                        yield {
                            "event": "result",
                            "done": True,
                            **_timeout_result(target),
                        }
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
    finally:
        _ARENA_CAPACITY.release()


def _model_id_for_target(target: str) -> str:
    from .models import resolve_model_target

    try:
        return resolve_model_target(target)[1]
    except ValueError:
        return target


def _error_result(target: str, error: Exception) -> Dict[str, Any]:
    return {
        "target": target,
        "model": _model_id_for_target(target),
        "response": None,
        "error": _format_error_message(target, safe_error_string(error)),
        "time": 0,
        "tokens": 0,
        "cost": None,
        "cost_known": False,
    }


def _format_error_message(target: str, error: str) -> str:
    try:
        provider = _get_provider_for_model(target)
    except ValueError:
        provider = "custom"
    model = _model_id_for_target(target)
    setup_instructions = {
        "openai": 'export OPENAI_API_KEY="your-key-here"',
        "anthropic": 'export ANTHROPIC_API_KEY="your-key-here"',
        "gemini": 'export GOOGLE_API_KEY="your-key-here"  # or GEMINI_API_KEY',
        "xai": 'export XAI_API_KEY="your-key-here"',
        "cohere": 'export COHERE_API_KEY="your-key-here"',
        "perplexity": 'export PERPLEXITY_API_KEY="your-key-here"',
        "watsonx": 'export WATSONX_API_KEY="your-key-here"',
        "groq": 'export GROQ_API_KEY="your-key-here"',
        "sarvam": 'export SARVAM_API_KEY="your-key-here"',
        "ollama": "Make sure Ollama is running: ollama serve",
    }
    lowered = error.lower()
    if "api_key" in error or "not found" in lowered or "missing" in lowered:
        name = provider.upper() if provider != "xai" else "xAI"
        setup = setup_instructions.get(
            provider, f'export {provider.upper()}_API_KEY="your-key-here"'
        )
        return f"{name} is not configured for {model}. {setup}"
    if "rate limit" in lowered:
        return f"Rate limit exceeded for {model}. Try again later."
    if "connection" in lowered or "timeout" in lowered:
        return f"Connection error for {model}. Check connectivity and retry."
    return f"Error with {model}: {error}"


def _get_provider_for_model(target: str) -> str:
    from .models import resolve_model_target

    return resolve_model_target(target)[0]


def _non_negative_int(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def _estimate_cost(
    model_target: str, prompt_tokens: int, response_tokens: int
) -> float:
    """Estimate non-negative cost from the local catalog snapshot."""

    cost, _known = _estimate_cost_info(model_target, prompt_tokens, response_tokens)
    return cost or 0.0


def _estimate_cost_info(
    model_target: str, prompt_tokens: int, response_tokens: int
) -> tuple[float | None, bool]:
    from .models import get_model_pricing_info

    pricing = get_model_pricing_info(model_target)
    if not pricing["known"]:
        return None, False
    input_rate = max(0.0, float(pricing.get("input", 0) or 0))
    output_rate = max(0.0, float(pricing.get("output", 0) or 0))
    input_tokens = _non_negative_int(prompt_tokens)
    output_tokens = _non_negative_int(response_tokens)
    cost = (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000
    return (cost, True) if math.isfinite(cost) and cost >= 0 else (None, False)


def detect_winner(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Rank successful results by latency and estimated cost only.

    The result is an operational rank, not an answer-quality judgment. Response
    length and token count never increase the score.
    """

    valid = [item for item in results if not item.get("error")]
    if not valid:
        return {"winner": None, "reasoning": "No successful results to rank"}

    def operational_key(item: Dict[str, Any]):
        try:
            latency = float(item.get("time") or 0)
            cost_value = item.get("cost")
            cost = float(cost_value) if cost_value is not None else float("inf")
        except (TypeError, ValueError, OverflowError):
            return (float("inf"), float("inf"))
        if not math.isfinite(latency) or latency < 0:
            latency = float("inf")
        if not math.isfinite(cost) or cost < 0:
            cost = float("inf")
        return (latency, cost)

    ranked = sorted(valid, key=operational_key)
    first = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else None
    return {
        "winner": first.get("target", first.get("model")),
        "runner_up": (
            runner_up.get("target", runner_up.get("model")) if runner_up else None
        ),
        "reasoning": "Lowest observed latency, with estimated cost as tie-breaker; not a quality score",
        "metric": "latency_then_estimated_cost",
    }
