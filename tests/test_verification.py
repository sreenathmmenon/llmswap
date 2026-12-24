"""Provider verification regressions."""

import threading
import time
from unittest.mock import Mock, patch

from llmswap.exceptions import AuthenticationError
from llmswap.response import LLMResponse
from llmswap.verification import verify_all_providers, verify_ollama, verify_provider


def test_provider_verification_disables_fallback(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g" * 32)
    client = Mock()
    client.query.return_value = LLMResponse(
        content="OK", provider="gemini", model="gemini-3.6-flash"
    )

    with patch("llmswap.verification.LLMClient", return_value=client) as client_class:
        result = verify_provider("gemini")

    client_class.assert_called_once_with(
        provider="gemini",
        fallback=False,
        cache_enabled=False,
        workspace_enabled=False,
    )
    assert result["api_key_valid"] is True
    assert result["model"] == "gemini-3.6-flash"
    client.close.assert_called_once_with()


def test_gemini_verification_accepts_google_api_key_alias(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "g" * 32)
    client = Mock()
    client.query.return_value = LLMResponse(
        content="OK", provider="gemini", model="gemini-3.6-flash"
    )

    with patch("llmswap.verification.LLMClient", return_value=client):
        result = verify_provider("gemini")

    assert result["api_key_configured"] is True
    assert result["api_key_valid"] is True


def test_verification_preserves_provider_authentication_status(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g" * 32)
    client = Mock()
    client.query.side_effect = AuthenticationError(
        "gemini", "Authentication failed", status_code=400
    )

    with patch("llmswap.verification.LLMClient", return_value=client):
        result = verify_provider("gemini")

    assert result["status"] == "invalid_key"
    assert result["error"]["code"] == 400


def test_provider_verification_rejects_empty_response(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g" * 32)
    client = Mock()
    client.query.return_value = LLMResponse(
        content=None, provider="gemini", model="gemini-3.6-flash"
    )

    with patch("llmswap.verification.LLMClient", return_value=client):
        result = verify_provider("gemini")

    assert result["api_key_valid"] is False
    assert result["status"] == "error"
    assert "empty response" in result["error"]["message"]


def test_concurrent_provider_verification_does_not_shadow_futures_module():
    def verified(name, timeout):
        return {
            "name": name,
            "status": "verified",
            "api_key_configured": True,
            "api_key_valid": True,
            "latency_ms": 1,
            "model": "test",
            "error": None,
        }

    with (
        patch("llmswap.verification.get_provider_names", return_value=["a", "b"]),
        patch("llmswap.verification.verify_provider", side_effect=verified),
    ):
        result = verify_all_providers(concurrent=True)

    assert result["summary"]["verified"] == 2


def test_provider_verification_enforces_deadline_and_eventually_closes(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g" * 32)
    closed = threading.Event()
    client = Mock()

    def slow_query(_prompt):
        time.sleep(0.15)
        return LLMResponse(content="OK", provider="gemini", model="test")

    client.query.side_effect = slow_query
    client.close.side_effect = closed.set

    started = time.monotonic()
    with patch("llmswap.verification.LLMClient", return_value=client):
        result = verify_provider("gemini", timeout=0.02)

    assert time.monotonic() - started < 0.12
    assert result["status"] == "error"
    assert result["error"]["type"] == "TimeoutError"
    assert closed.wait(timeout=0.5)


def test_provider_verification_rejects_non_positive_timeout():
    for timeout in (0, -1):
        try:
            verify_provider("gemini", timeout=timeout)
        except ValueError as error:
            assert str(error) == "timeout must be greater than zero"
        else:
            raise AssertionError("expected ValueError")


def test_verification_bounds_unfinished_sdk_requests(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g" * 32)
    monkeypatch.setattr(
        "llmswap.verification._VERIFICATION_CAPACITY",
        threading.BoundedSemaphore(value=1),
    )
    unblock = threading.Event()
    closed = threading.Event()
    client = Mock()

    def blocked_query(_prompt):
        unblock.wait(timeout=1)
        return LLMResponse(content="OK", provider="gemini", model="test")

    client.query.side_effect = blocked_query
    client.close.side_effect = closed.set

    with patch("llmswap.verification.LLMClient", return_value=client) as client_class:
        first = verify_provider("gemini", timeout=0.02)
        second = verify_provider("gemini", timeout=0.02)

    assert first["error"]["type"] == "TimeoutError"
    assert second["error"]["type"] == "TimeoutError"
    client_class.assert_called_once()
    unblock.set()
    assert closed.wait(timeout=0.5)


def test_ollama_verification_uses_configured_host(monkeypatch):
    import os

    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:19999/")
    seen_urls = []

    def fake_probe(base_url=None, *, timeout=2.0, allow_private_network=False):
        seen_urls.append((base_url or os.getenv("OLLAMA_HOST"), timeout))
        return True, 200

    with patch("llmswap.provider_registry.probe_ollama", side_effect=fake_probe):
        result = verify_ollama(timeout=2)

    assert seen_urls == [("http://127.0.0.1:19999/", 2.0)]
    assert result["status"] == "verified"
