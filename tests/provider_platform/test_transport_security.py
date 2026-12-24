import asyncio
import threading
import time

import httpx
import pytest

import llmswap.provider_platform.transport as transport_module
from llmswap.provider_platform.transport import (
    AsyncHTTPTransport,
    HTTPTransportConfig,
    ResponseTooLargeError,
    SyncHTTPTransport,
    TransportRequestError,
    TransportSecurityError,
    TransportTimeoutError,
    _PinnedAsyncTransport,
    _PinnedSyncTransport,
    join_endpoint_path,
    validate_endpoint_url,
)


@pytest.mark.parametrize(
    "url",
    [
        "ftp://api.example.com/v1",
        "https://user:secret@api.example.com/v1",
        "https://api.example.com/v1?key=value",
        "https://api.example.com/v1#fragment",
        "https://api.example.com/\nheader",
        "https://api.example.com:not-a-port/v1",
        "http://api.example.com/v1",
        "https://169.254.169.254/v1",
        "https://0.0.0.0/v1",
    ],
)
def test_endpoint_validation_rejects_unsafe_urls(url):
    with pytest.raises(TransportSecurityError):
        validate_endpoint_url(url)


def test_http_is_loopback_only_and_private_https_needs_opt_in():
    assert validate_endpoint_url("http://127.0.0.1:8000/v1") == (
        "http://127.0.0.1:8000/v1"
    )
    with pytest.raises(TransportSecurityError, match="explicit opt-in"):
        validate_endpoint_url("https://10.0.0.8/v1")
    assert (
        validate_endpoint_url("https://10.0.0.8/v1", allow_private_network=True)
        == "https://10.0.0.8/v1"
    )
    with pytest.raises(TransportSecurityError, match="loopback"):
        validate_endpoint_url("http://10.0.0.8/v1", allow_private_network=True)


def test_hostname_resolution_cannot_silently_cross_to_loopback_or_private():
    with pytest.raises(TransportSecurityError, match="loopback"):
        validate_endpoint_url(
            "https://public.example/v1",
            resolve_host=True,
            resolver=lambda host, port: ["127.0.0.1"],
        )
    with pytest.raises(TransportSecurityError, match="explicit opt-in"):
        validate_endpoint_url(
            "https://internal.example/v1",
            resolve_host=True,
            resolver=lambda host, port: ["10.0.0.9"],
        )
    assert (
        validate_endpoint_url(
            "https://internal.example/v1",
            allow_private_network=True,
            resolve_host=True,
            resolver=lambda host, port: ["10.0.0.9"],
        )
        == "https://internal.example/v1"
    )


@pytest.mark.parametrize(
    "address",
    [
        "169.254.169.254",
        "224.0.0.1",
        "0.0.0.0",
        "fe80::1",
        "ff02::1",
        "::",
        "::1",
    ],
)
def test_hostname_resolution_rejects_unsafe_ipv4_and_ipv6_classes(address):
    with pytest.raises(TransportSecurityError):
        validate_endpoint_url(
            "https://public.example/v1",
            resolve_host=True,
            resolver=lambda host, port: [address],
        )


class _CaptureSyncTransport(httpx.BaseTransport):
    def __init__(self):
        self.requests = []

    def handle_request(self, request):
        self.requests.append(request)
        return httpx.Response(200, content=b"ok")


class _CaptureAsyncTransport(httpx.AsyncBaseTransport):
    def __init__(self):
        self.requests = []

    async def handle_async_request(self, request):
        self.requests.append(request)
        return httpx.Response(200, content=b"ok")


class TrackingAsyncSecurityStream(httpx.AsyncByteStream):
    def __init__(self, content):
        self.content = content

    async def __aiter__(self):
        yield self.content


def test_pinned_transport_connects_to_validated_ip_with_original_host_and_sni():
    inner = _CaptureSyncTransport()
    pinned = _PinnedSyncTransport(
        inner,
        allow_private_network=False,
        resolver=lambda host, port: ["2606:4700:4700::1111"],
    )
    with httpx.Client(transport=pinned) as client:
        response = client.get("https://public.example:8443/v1")

    assert response.status_code == 200
    connected = inner.requests[0]
    assert connected.url.host == "2606:4700:4700::1111"
    assert connected.headers["host"] == "public.example:8443"
    assert connected.extensions["sni_hostname"] == "public.example"


def test_dns_change_to_private_fails_before_second_connection():
    answers = iter(
        [
            ["93.184.216.34"],
            ["127.0.0.1"],
        ]
    )
    inner = _CaptureSyncTransport()
    pinned = _PinnedSyncTransport(
        inner,
        allow_private_network=False,
        resolver=lambda host, port: next(answers),
    )
    with httpx.Client(transport=pinned) as client:
        assert client.get("https://public.example/v1").status_code == 200
        with pytest.raises(TransportSecurityError, match="loopback"):
            client.get("https://public.example/v1")

    assert len(inner.requests) == 1
    assert inner.requests[0].url.host == "93.184.216.34"


def test_async_pinned_transport_uses_literal_destination_and_blocks_dns_change():
    async def scenario():
        answers = iter([["2001:4860:4860::8888"], ["fe80::1"]])
        inner = _CaptureAsyncTransport()
        pinned = _PinnedAsyncTransport(
            inner,
            allow_private_network=False,
            resolver=lambda host, port: next(answers),
        )
        async with httpx.AsyncClient(transport=pinned) as client:
            assert (await client.get("https://public.example/v1")).status_code == 200
            with pytest.raises(TransportSecurityError, match="unsafe"):
                await client.get("https://public.example/v1")
        return inner.requests

    requests = asyncio.run(scenario())
    assert len(requests) == 1
    assert requests[0].url.host == "2001:4860:4860::8888"
    assert requests[0].headers["host"] == "public.example"
    assert requests[0].extensions["sni_hostname"] == "public.example"


def test_async_pinned_resolution_is_offloaded_and_honors_connect_timeout():
    async def offload_scenario():
        resolver_threads = []
        inner = _CaptureAsyncTransport()

        def resolver(host, port):
            resolver_threads.append(threading.get_ident())
            return ["93.184.216.34"]

        pinned = _PinnedAsyncTransport(
            inner,
            allow_private_network=False,
            resolver=resolver,
        )
        async with httpx.AsyncClient(transport=pinned) as client:
            await client.get("https://public.example/v1")
        return resolver_threads

    main_thread = threading.get_ident()
    resolver_threads = asyncio.run(offload_scenario())
    assert len(resolver_threads) == 1
    assert resolver_threads[0] != main_thread

    async def timeout_scenario():
        def slow_resolver(host, port):
            time.sleep(0.05)
            return ["93.184.216.34"]

        pinned = _PinnedAsyncTransport(
            _CaptureAsyncTransport(),
            allow_private_network=False,
            resolver=slow_resolver,
        )
        async with httpx.AsyncClient(transport=pinned, timeout=0.001) as client:
            with pytest.raises(TransportSecurityError, match="timed out"):
                await client.get("https://public.example/v1")

    asyncio.run(timeout_scenario())


def test_async_resolution_cancellation_never_reaches_connection_transport():
    async def scenario():
        started = threading.Event()
        release = threading.Event()
        inner = _CaptureAsyncTransport()

        def waiting_resolver(host, port):
            started.set()
            release.wait(timeout=1)
            return ["93.184.216.34"]

        pinned = _PinnedAsyncTransport(
            inner,
            allow_private_network=False,
            resolver=waiting_resolver,
        )
        async with httpx.AsyncClient(transport=pinned) as client:
            task = asyncio.create_task(client.get("https://public.example/v1"))
            while not started.is_set():
                await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()
            await asyncio.sleep(0)
        return inner.requests

    assert asyncio.run(scenario()) == []


def test_resolver_failure_has_no_secret_bearing_exception_chain():
    secret = "secret-in-resolver-failure"

    def failing_resolver(host, port):
        raise OSError(f"resolution failed with {secret}")

    with pytest.raises(TransportSecurityError) as caught:
        validate_endpoint_url(
            "https://public.example/v1",
            resolve_host=True,
            resolver=failing_resolver,
        )

    assert secret not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


@pytest.mark.parametrize(
    "path",
    [
        "https://attacker.example/v1",
        "//attacker.example/v1",
        "../secrets",
        "%2e%2e/secrets",
        "chat/completions?redirect=https://attacker.example",
    ],
)
def test_path_join_cannot_change_trust_boundary(path):
    with pytest.raises(TransportSecurityError):
        join_endpoint_path("https://api.example.com/v1", path)


def test_path_join_preserves_approved_base_path():
    assert (
        join_endpoint_path("https://api.example.com/gateway/v1", "/chat/completions")
        == "https://api.example.com/gateway/v1/chat/completions"
    )


def test_transport_config_has_bounded_defaults_and_no_proxy_inheritance():
    config = HTTPTransportConfig("http://127.0.0.1:8000/v1")
    assert config.trust_env is False
    assert config.resolve_host is True
    assert config.max_response_bytes == 10 * 1024 * 1024
    with pytest.raises(ValueError):
        HTTPTransportConfig(
            "https://api.example.com",
            max_response_bytes=0,
            resolve_host=False,
        )


def test_transport_config_loading_never_performs_dns(monkeypatch):
    def forbidden_lookup(*args, **kwargs):
        raise AssertionError("configuration loading must not resolve DNS")

    monkeypatch.setattr(transport_module.socket, "getaddrinfo", forbidden_lookup)
    config = HTTPTransportConfig("https://public.example/v1")
    assert config.resolve_host is True


def test_sync_pinned_resolution_has_a_hard_wait_bound():
    def slow_resolver(host, port):
        time.sleep(0.2)
        return ["93.184.216.34"]

    pinned = _PinnedSyncTransport(
        _CaptureSyncTransport(),
        allow_private_network=False,
        resolver=slow_resolver,
        resolution_timeout=0.005,
    )
    started = time.monotonic()
    with (
        httpx.Client(transport=pinned) as client,
        pytest.raises(TransportSecurityError, match="timed out"),
    ):
        client.get("https://public.example/v1")
    assert time.monotonic() - started < 0.1


def test_sync_transport_blocks_redirect_and_oversized_response():
    redirect = httpx.MockTransport(
        lambda request: httpx.Response(
            302, headers={"location": "http://127.0.0.1/private"}
        )
    )
    client = SyncHTTPTransport(
        HTTPTransportConfig("https://api.example.com", resolve_host=False),
        transport=redirect,
    )
    with pytest.raises(TransportSecurityError, match="redirects"):
        client.request("POST", "/v1/chat", json={"prompt": "hello"})
    client.close()

    oversized = httpx.MockTransport(
        lambda request: httpx.Response(200, content=b"12345")
    )
    client = SyncHTTPTransport(
        HTTPTransportConfig(
            "https://api.example.com",
            max_response_bytes=4,
            resolve_host=False,
        ),
        transport=oversized,
    )
    with pytest.raises(ResponseTooLargeError):
        client.request("GET", "/v1/models")
    client.close()


def test_sync_transport_returns_bounded_response_and_redacts_errors():
    observed = {}

    def handler(request):
        observed["request"] = request
        return httpx.Response(200, json={"answer": "ok"})

    client = SyncHTTPTransport(
        HTTPTransportConfig("https://api.example.com/base", resolve_host=False),
        transport=httpx.MockTransport(handler),
    )
    response = client.request("POST", "/v1/chat", json={"prompt": "hello"})
    client.close()
    assert response.json() == {"answer": "ok"}
    assert str(observed["request"].url) == "https://api.example.com/base/v1/chat"
    assert observed["request"].headers["accept-encoding"] == "identity"

    secret = "secret-provider-key-value"

    def failing_handler(request):
        raise httpx.ConnectError(f"failed with {secret}", request=request)

    client = SyncHTTPTransport(
        HTTPTransportConfig("https://api.example.com", resolve_host=False),
        transport=httpx.MockTransport(failing_handler),
        sensitive_values=(secret,),
    )
    with pytest.raises(TransportRequestError) as caught:
        client.request("GET", "/v1/models")
    client.close()
    assert secret not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


def test_buffered_transports_reject_compressed_responses_before_decoding():
    sync = SyncHTTPTransport(
        HTTPTransportConfig("https://api.example.com", resolve_host=False),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"content-encoding": "gzip"},
                stream=httpx.ByteStream(b"compressed"),
            )
        ),
    )
    with pytest.raises(TransportSecurityError, match="Compressed"):
        sync.request("GET", "/v1/models", headers={"Accept-Encoding": "gzip"})
    sync.close()

    async def scenario():
        observed = {}

        async def handler(request):
            observed["encoding"] = request.headers["accept-encoding"]
            return httpx.Response(
                200,
                headers={"content-encoding": "br"},
                stream=TrackingAsyncSecurityStream(b"compressed"),
            )

        client = AsyncHTTPTransport(
            HTTPTransportConfig("https://api.example.com", resolve_host=False),
            transport=httpx.MockTransport(handler),
        )
        with pytest.raises(TransportSecurityError, match="Compressed"):
            await client.request("GET", "/v1/models")
        await client.close()
        return observed

    assert asyncio.run(scenario())["encoding"] == "identity"


def test_async_transport_matches_sync_security_and_response_shape():
    async def scenario():
        async def handler(request):
            return httpx.Response(200, json={"answer": "ok"})

        client = AsyncHTTPTransport(
            HTTPTransportConfig("https://api.example.com/base", resolve_host=False),
            transport=httpx.MockTransport(handler),
        )
        response = await client.request("POST", "/v1/chat", json={"prompt": "hi"})
        await client.close()
        return response

    response = asyncio.run(scenario())
    assert response.status_code == 200
    assert response.json() == {"answer": "ok"}


def test_buffered_transports_enforce_hard_total_deadline():
    sync_release = threading.Event()

    def blocking_sync_handler(request):
        sync_release.wait(timeout=2)
        return httpx.Response(200, json={"late": True})

    sync = SyncHTTPTransport(
        HTTPTransportConfig(
            "https://api.example.com",
            resolve_host=False,
            timeout_seconds=0.02,
            connect_timeout_seconds=0.01,
        ),
        transport=httpx.MockTransport(blocking_sync_handler),
    )
    started = time.monotonic()
    try:
        with pytest.raises(TransportTimeoutError, match="total deadline"):
            sync.request("GET", "/slow")
        assert time.monotonic() - started < 0.25
    finally:
        sync_release.set()
    sync.close()

    async def scenario():
        async_release = threading.Event()

        async def cancellation_resistant_handler(request):
            try:
                while not async_release.is_set():
                    await asyncio.sleep(0.005)
            except asyncio.CancelledError:
                while not async_release.is_set():
                    await asyncio.sleep(0.005)
            return httpx.Response(200, json={"late": True})

        client = AsyncHTTPTransport(
            HTTPTransportConfig(
                "https://api.example.com",
                resolve_host=False,
                timeout_seconds=0.02,
                connect_timeout_seconds=0.01,
            ),
            transport=httpx.MockTransport(cancellation_resistant_handler),
        )
        async_started = time.monotonic()
        try:
            with pytest.raises(TransportTimeoutError, match="total deadline"):
                await client.request("GET", "/slow")
            assert time.monotonic() - async_started < 0.25
        finally:
            async_release.set()
            await asyncio.sleep(0.02)
            await client.close()

    asyncio.run(scenario())
