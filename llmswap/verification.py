"""
Provider verification module for llmswap v5.1.8

Adds real health check functionality to verify API keys and provider availability.
"""

import os
import queue
import threading
import time
from concurrent import futures
from typing import Any, Dict, Optional

from .client import LLMClient
from .exceptions import (
    AuthenticationError,
    ConfigurationError,
    ProviderError,
)
from .exceptions import TimeoutError as ProviderTimeoutError
from .provider_registry import (
    get_provider_credential_env_keys,
    get_provider_names,
    resolve_provider_api_key,
)
from .security import safe_error_string

_VERIFICATION_CAPACITY = threading.BoundedSemaphore(value=4)


def verify_provider(provider_name: str, timeout: int = 10) -> Dict[str, Any]:
    """
    Verify a single provider with real API call.

    Args:
        provider_name: Name of provider to verify
        timeout: Timeout in seconds for verification

    Returns:
        Dictionary with verification results:
        {
            'name': str,
            'status': str,  # 'verified', 'invalid_key', 'not_configured', 'error', 'slow'
            'api_key_configured': bool,
            'api_key_valid': bool,
            'latency_ms': int or None,
            'model': str or None,
            'error': dict or None
        }
    """
    if timeout <= 0:
        raise ValueError("timeout must be greater than zero")

    result = {
        "name": provider_name,
        "status": "unknown",
        "api_key_configured": False,
        "api_key_valid": False,
        "latency_ms": None,
        "model": None,
        "error": None,
    }

    # Check API key configuration first
    # Special case for Ollama (local, no API key)
    if provider_name == "ollama":
        return verify_ollama(timeout)

    # Check if API key is configured
    env_keys = get_provider_credential_env_keys(provider_name)
    if not env_keys or not resolve_provider_api_key(provider_name):
        env_label = " or ".join(env_keys) or "provider credential"
        result["status"] = "not_configured"
        result["error"] = {
            "type": "ConfigurationError",
            "message": f"{env_label} not set",
        }
        return result

    result["api_key_configured"] = True

    # WatsonX needs both API key and project ID
    if provider_name == "watsonx":
        if not os.getenv("WATSONX_PROJECT_ID"):
            result["status"] = "not_configured"
            result["error"] = {
                "type": "ConfigurationError",
                "message": "WATSONX_PROJECT_ID not set",
            }
            return result

    # Verify with a real API call. The worker is a daemon so a provider SDK that
    # ignores cancellation cannot keep the CLI process alive past the deadline.
    # Cleanup still runs in the worker as soon as that SDK call returns. Capacity
    # remains leased until then, bounding uncancellable SDK calls process-wide.
    try:
        deadline = time.monotonic() + float(timeout)
        if not _VERIFICATION_CAPACITY.acquire(timeout=float(timeout)):
            raise ProviderTimeoutError(
                provider_name,
                "Provider verification capacity is busy with unfinished requests",
            )
        start_time = time.time()
        outcome: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

        def run_check() -> None:
            client = None
            outcome_type = "error"
            value: Any = ProviderError(provider_name, "Verification did not run")
            try:
                # A health check must exercise only the requested provider;
                # fallback would create a dangerous false-positive.
                client = LLMClient(
                    provider=provider_name,
                    fallback=False,
                    cache_enabled=False,
                    workspace_enabled=False,
                )
                value = client.query("Say 'OK'")
                outcome_type = "response"
            except Exception as error:
                value = error
            finally:
                if client is not None:
                    try:
                        client.close()
                    except Exception:
                        pass
                _VERIFICATION_CAPACITY.release()
                outcome.put((outcome_type, value))

        worker = threading.Thread(
            target=run_check,
            name=f"llmswap-verify-{provider_name}",
            daemon=True,
        )
        try:
            worker.start()
        except Exception:
            _VERIFICATION_CAPACITY.release()
            raise
        try:
            remaining = max(0.0, deadline - time.monotonic())
            outcome_type, value = outcome.get(timeout=remaining)
        except queue.Empty as error:
            raise ProviderTimeoutError(
                provider_name,
                f"Provider verification exceeded the {timeout}s deadline",
            ) from error
        if outcome_type == "error":
            raise value
        response = value
        latency = int((time.time() - start_time) * 1000)  # Convert to ms

        if not isinstance(response.content, str) or not response.content.strip():
            raise ProviderError(provider_name, "Provider returned an empty response")

        result["latency_ms"] = latency
        result["api_key_valid"] = True
        result["model"] = getattr(response, "model", None)

        # Check if response is slow
        if latency > 1000:
            result["status"] = "slow"
            result["error"] = {
                "type": "PerformanceWarning",
                "message": f"Response time {latency}ms exceeds 1000ms threshold",
            }
        else:
            result["status"] = "verified"

    except ConfigurationError as e:
        msg = str(e)
        lowered = msg.lower()
        if "not installed" in lowered or "pip install" in lowered:
            result["status"] = "sdk_missing"
            result["error"] = {
                "type": "ConfigurationError",
                "message": safe_error_string(e),
            }
        else:
            result["status"] = "invalid_key"
            result["error"] = {
                "type": "AuthenticationError",
                "code": 401,
                "message": safe_error_string(e),
            }
    except ProviderError as e:
        error_str = str(e).lower()

        # Detect specific error types
        if (
            isinstance(e, AuthenticationError)
            or "401" in error_str
            or "unauthorized" in error_str
            or "invalid" in error_str
        ):
            result["status"] = "invalid_key"
            result["error"] = {
                "type": "AuthenticationError",
                "code": e.status_code or 401,
                "message": "Invalid API key",
            }
        elif "429" in error_str or "rate limit" in error_str:
            result["status"] = "rate_limited"
            result["error"] = {
                "type": "RateLimitError",
                "code": 429,
                "message": "Rate limit exceeded",
            }
        elif "timeout" in error_str:
            result["status"] = "error"
            result["error"] = {"type": "TimeoutError", "message": "Request timeout"}
        else:
            result["status"] = "error"
            result["error"] = {
                "type": "ProviderError",
                "message": safe_error_string(e),
            }
    except Exception as e:
        result["status"] = "error"
        result["error"] = {
            "type": "UnknownError",
            "message": safe_error_string(e),
        }

    return result


def verify_ollama(timeout: int = 5) -> Dict[str, Any]:
    """Verify Ollama local server using hardened DNS-pinned transport."""
    from .provider_registry import probe_ollama

    result = {
        "name": "ollama",
        "status": "unknown",
        "api_key_configured": True,
        "api_key_valid": True,
        "latency_ms": None,
        "model": "local",
        "error": None,
    }

    start_time = time.time()
    ok, status_code = probe_ollama(timeout=float(timeout))
    latency = int((time.time() - start_time) * 1000)

    if ok:
        result["status"] = "verified"
        result["latency_ms"] = latency
    elif status_code is not None:
        result["status"] = "not_running"
        result["error"] = {
            "type": "ServiceError",
            "message": f"Server returned {status_code}",
        }
    else:
        result["status"] = "not_running"
        result["error"] = {
            "type": "ServiceError",
            "message": "Local Ollama server is not reachable",
        }

    return result


def verify_all_providers(
    provider_filter: Optional[str] = None, timeout: int = 10, concurrent: bool = True
) -> Dict[str, Any]:
    """
    Verify all providers or filtered subset.

    Args:
        provider_filter: Optional provider name to verify only one
        timeout: Timeout per provider in seconds
        concurrent: Whether to verify concurrently (faster)

    Returns:
        Dictionary with verification results and summary
    """
    all_providers = get_provider_names()

    # Filter to specific provider if requested
    if provider_filter:
        if provider_filter.lower() in all_providers:
            providers_to_check = [provider_filter.lower()]
        else:
            return {
                "error": f"Provider '{provider_filter}' not found",
                "available_providers": all_providers,
            }
    else:
        providers_to_check = all_providers

    # Verify providers
    if concurrent and len(providers_to_check) > 1:
        # Parallel verification for speed
        with futures.ThreadPoolExecutor(max_workers=5) as executor:
            future_to_provider = {
                executor.submit(verify_provider, provider, timeout): provider
                for provider in providers_to_check
            }

            results = []
            for future in futures.as_completed(future_to_provider):
                results.append(future.result())
    else:
        # Sequential verification
        results = [
            verify_provider(provider, timeout) for provider in providers_to_check
        ]

    # Calculate summary
    summary = {
        "total": len(results),
        "verified": sum(1 for r in results if r["status"] == "verified"),
        "invalid": sum(1 for r in results if r["status"] == "invalid_key"),
        "not_configured": sum(1 for r in results if r["status"] == "not_configured"),
        "slow": sum(1 for r in results if r["status"] == "slow"),
        "errors": sum(1 for r in results if r["status"] == "error"),
        "not_running": sum(1 for r in results if r["status"] == "not_running"),
    }

    # Generate recommendations
    recommendations = []

    for r in results:
        if r["status"] == "invalid_key":
            recommendations.append(
                {
                    "provider": r["name"],
                    "issue": "invalid_key",
                    "action": f"Check {r['name'].upper()}_API_KEY environment variable",
                }
            )
        elif r["status"] == "not_configured":
            env_key = r["error"]["message"].split()[0]
            recommendations.append(
                {
                    "provider": r["name"],
                    "issue": "not_configured",
                    "action": f"Set {env_key} environment variable",
                }
            )
        elif r["status"] == "slow":
            recommendations.append(
                {
                    "provider": r["name"],
                    "issue": "slow_response",
                    "action": f"Consider using faster provider ({r['latency_ms']}ms is slow)",
                }
            )
        elif r["status"] == "not_running":
            if r["name"] == "ollama":
                recommendations.append(
                    {
                        "provider": r["name"],
                        "issue": "not_running",
                        "action": "Run 'ollama serve' to start local server",
                    }
                )

    # Find fastest and cheapest verified providers
    verified = [
        r for r in results if r["status"] in ["verified", "slow"] and r["latency_ms"]
    ]
    if verified:
        fastest = min(verified, key=lambda x: x["latency_ms"])
        # Cheap providers (rough estimate based on typical costs)
        cheap_providers = ["groq", "gemini", "ollama"]
        cheapest = [r for r in verified if r["name"] in cheap_providers]
    else:
        fastest = None
        cheapest = []

    return {
        "providers": results,
        "summary": summary,
        "recommendations": recommendations,
        "fastest": fastest,
        "cheapest": cheapest if cheapest else None,
    }
