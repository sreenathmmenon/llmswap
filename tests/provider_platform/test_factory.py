from types import SimpleNamespace

import pytest

from llmswap.exceptions import ConfigurationError
from llmswap.provider_platform.factory import ProviderFactory
from llmswap.provider_registry import PROVIDER_SPECS


class ConfigStub:
    def __init__(self, values):
        self.values = values

    def get(self, path):
        return self.values.get(path)


def fake_importer(calls, created):
    def load(module_name):
        calls.append(module_name)
        attributes = {}
        for name, spec in PROVIDER_SPECS.items():
            class_name = (
                spec.async_class
                if module_name == "llmswap.async_providers"
                else spec.sync_class
            )

            def constructor(api_key=None, model=None, _name=name, **kwargs):
                result = SimpleNamespace(
                    provider=_name, api_key=api_key, model=model, kwargs=kwargs
                )
                created.append(result)
                return result

            constructor.__name__ = class_name
            attributes[class_name] = constructor
        return SimpleNamespace(**attributes)

    return load


@pytest.mark.parametrize("provider_name", list(PROVIDER_SPECS))
@pytest.mark.parametrize(
    ("asynchronous", "module_name"),
    [
        (False, "llmswap.providers"),
        (True, "llmswap.async_providers"),
    ],
)
def test_factory_constructs_every_provider_from_registry(
    provider_name, asynchronous, module_name
):
    calls = []
    created = []
    environ = {
        "OLLAMA_HOST": "http://127.0.0.1:19999",
        "WATSONX_PROJECT_ID": "project",
        "WATSONX_URL": "https://watson.example",
    }
    factory = ProviderFactory(
        importer=fake_importer(calls, created),
        environ=environ,
        config_getter=lambda: ConfigStub({}),
    )

    provider = factory.create(
        provider_name,
        model="customer-model",
        api_key="customer-key",
        asynchronous=asynchronous,
    )

    assert calls == [module_name]
    assert provider.provider == provider_name
    assert provider.model == "customer-model"
    assert provider.api_key == "customer-key"
    if provider_name == "watsonx":
        assert provider.kwargs == {
            "project_id": "project",
            "url": "https://watson.example",
        }
    elif provider_name == "ollama":
        assert provider.kwargs == {"url": "http://127.0.0.1:19999"}


@pytest.mark.parametrize("asynchronous", [False, True])
def test_factory_routes_ollama_to_the_configured_host(asynchronous):
    factory = ProviderFactory(
        importer=fake_importer([], []),
        environ={"OLLAMA_HOST": "http://127.0.0.1:19999"},
        config_getter=lambda: ConfigStub({}),
    )

    provider = factory.create("ollama", asynchronous=asynchronous)

    assert provider.kwargs["url"] == "http://127.0.0.1:19999"


def test_factory_resolves_configured_then_registry_default_model():
    calls = []
    created = []
    factory = ProviderFactory(
        importer=fake_importer(calls, created),
        environ={"OPENAI_API_KEY": "environment-key"},
        config_getter=lambda: ConfigStub(
            {"provider.models.openai": "configured-model"}
        ),
    )
    configured = factory.create("openai")
    assert configured.model == "configured-model"
    assert configured.api_key == "environment-key"

    factory = ProviderFactory(
        importer=fake_importer([], []),
        environ={},
        config_getter=lambda: ConfigStub({}),
    )
    defaulted = factory.create("openai")
    assert defaulted.model == PROVIDER_SPECS["openai"].default_model


def test_factory_accepts_google_api_key_for_gemini_with_sdk_precedence():
    factory = ProviderFactory(
        importer=fake_importer([], []),
        environ={
            "GOOGLE_API_KEY": "google-key",
            "GEMINI_API_KEY": "gemini-key",
        },
        config_getter=lambda: ConfigStub({}),
    )

    provider = factory.create("gemini")

    assert provider.api_key == "google-key"


def test_factory_validates_name_and_required_constructor_environment():
    factory = ProviderFactory(
        importer=fake_importer([], []),
        environ={},
        config_getter=lambda: ConfigStub({}),
    )
    with pytest.raises(ConfigurationError, match="Unknown provider"):
        factory.create("not-real")
    with pytest.raises(ConfigurationError, match="WATSONX_PROJECT_ID"):
        factory.create("watsonx", api_key="key")
    factory_with_project = ProviderFactory(
        importer=fake_importer([], []),
        environ={"WATSONX_PROJECT_ID": "project"},
        config_getter=lambda: ConfigStub({}),
    )
    with pytest.raises(ConfigurationError, match="WATSONX_API_KEY"):
        factory_with_project.create("watsonx")


def test_factory_filters_kwargs_for_legacy_constructor_shapes():
    class Ollama:
        def __init__(self, model=None):
            self.model = model

    def importer(module_name):
        return SimpleNamespace(OllamaProvider=Ollama)

    factory = ProviderFactory(
        specs={"ollama": PROVIDER_SPECS["ollama"]},
        importer=importer,
        environ={},
        config_getter=lambda: ConfigStub({}),
    )
    provider = factory.create("ollama", model="local-model", api_key="ignored")
    assert provider.model == "local-model"


def test_import_error_is_secret_safe():
    secret = "customer-provider-secret-value"

    def importer(module_name):
        raise ImportError(f"could not import using {secret}")

    factory = ProviderFactory(
        importer=importer,
        environ={},
        config_getter=lambda: ConfigStub({}),
    )
    with pytest.raises(ConfigurationError) as caught:
        factory.create("openai", api_key=secret)
    assert secret not in str(caught.value)
    assert caught.value.__cause__ is None
