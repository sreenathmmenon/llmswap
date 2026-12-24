from llmswap.async_client import AsyncLLMClient
from llmswap.client import LLMClient


def test_sync_client_delegates_provider_construction(monkeypatch):
    observed = {}
    sentinel = object()

    def create_provider(provider_name, **kwargs):
        observed["provider_name"] = provider_name
        observed.update(kwargs)
        return sentinel

    monkeypatch.setattr("llmswap.client.create_provider", create_provider)
    client = object.__new__(LLMClient)

    result = client._initialize_provider("openai", "customer-model", "customer-key")

    assert result is sentinel
    assert observed == {
        "provider_name": "openai",
        "model": "customer-model",
        "api_key": "customer-key",
        "asynchronous": False,
    }


def test_async_client_delegates_to_same_provider_factory(monkeypatch):
    observed = {}
    sentinel = object()

    def create_provider(provider_name, **kwargs):
        observed["provider_name"] = provider_name
        observed.update(kwargs)
        return sentinel

    monkeypatch.setattr("llmswap.async_client.create_provider", create_provider)
    client = object.__new__(AsyncLLMClient)

    result = client._initialize_provider("openai", "customer-model", "customer-key")

    assert result is sentinel
    assert observed == {
        "provider_name": "openai",
        "model": "customer-model",
        "api_key": "customer-key",
        "asynchronous": True,
    }
