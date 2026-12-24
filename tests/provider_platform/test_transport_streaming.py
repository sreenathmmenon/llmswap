import asyncio
import threading
import time

import httpx
import pytest

from llmswap.provider_platform.transport import (
    AsyncHTTPTransport,
    HTTPTransportConfig,
    ResponseTooLargeError,
    SyncHTTPTransport,
    TransportRequestError,
    TransportSecurityError,
    TransportTimeoutError,
)


class TrackingSyncStream(httpx.SyncByteStream):
    def __init__(self, chunks, error=None):
        self.chunks = chunks
        self.error = error
        self.closed = False

    def __iter__(self):
        yield from self.chunks
        if self.error is not None:
            raise self.error

    def close(self):
        self.closed = True


class TrackingAsyncStream(httpx.AsyncByteStream):
    def __init__(self, chunks, error=None):
        self.chunks = chunks
        self.error = error
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.error is not None:
            raise self.error

    async def aclose(self):
        self.closed = True


def _sync_client(stream, **limits):
    def handler(request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=stream,
        )

    config = HTTPTransportConfig(
        "https://api.example.com/v1",
        resolve_host=False,
        **limits,
    )
    return SyncHTTPTransport(config, transport=httpx.MockTransport(handler))


def _async_client(stream, **limits):
    async def handler(request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=stream,
        )

    config = HTTPTransportConfig(
        "https://api.example.com/v1",
        resolve_host=False,
        **limits,
    )
    return AsyncHTTPTransport(config, transport=httpx.MockTransport(handler))


def test_sync_stream_yields_bounded_lines_and_closes_on_exit():
    body = TrackingSyncStream([b"data: one\r", b"\n\ndata: two", b"\n"])
    client = _sync_client(body)

    with client.stream("POST", "/chat/completions", json={"stream": True}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"] == "text/event-stream"
        assert list(response.iter_lines()) == ["data: one", "", "data: two"]

    assert body.closed is True
    client.close()


def test_sync_stream_early_exit_and_caller_error_both_close_response():
    body = TrackingSyncStream([b"first\n", b"second\n"])
    client = _sync_client(body)
    with client.stream("GET", "/events") as response:
        assert next(response.iter_lines()) == "first"
    assert body.closed is True
    client.close()

    body = TrackingSyncStream([b"first\n"])
    client = _sync_client(body)
    with (
        pytest.raises(RuntimeError, match="caller stopped"),
        client.stream("GET", "/events"),
    ):
        raise RuntimeError("caller stopped")
    assert body.closed is True
    client.close()


@pytest.mark.parametrize(
    ("chunks", "limits", "message"),
    [
        ([b"12345"], {"max_response_bytes": 5, "max_stream_chunk_bytes": 4}, "chunk"),
        (
            [b"123", b"456"],
            {"max_response_bytes": 5, "max_stream_chunk_bytes": 5},
            "streaming response",
        ),
        (
            [b"123", b"45\n"],
            {
                "max_response_bytes": 10,
                "max_stream_chunk_bytes": 10,
                "max_sse_line_bytes": 4,
            },
            "SSE line",
        ),
    ],
)
def test_sync_stream_enforces_chunk_body_and_sse_line_limits(chunks, limits, message):
    body = TrackingSyncStream(chunks)
    client = _sync_client(body, **limits)

    with (
        pytest.raises(ResponseTooLargeError, match=message),
        client.stream("GET", "/events") as response,
    ):
        list(response.iter_lines())

    assert body.closed is True
    client.close()


def test_stream_rejects_oversized_content_length_and_redirect_then_closes():
    oversized_body = TrackingSyncStream([])
    oversized = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            headers={"content-length": "100"},
            stream=oversized_body,
        )
    )
    client = SyncHTTPTransport(
        HTTPTransportConfig(
            "https://api.example.com",
            resolve_host=False,
            max_response_bytes=10,
            max_stream_chunk_bytes=10,
            max_sse_line_bytes=10,
        ),
        transport=oversized,
    )
    with pytest.raises(ResponseTooLargeError), client.stream("GET", "/events"):
        pass
    assert oversized_body.closed is True
    client.close()


def test_stream_rejects_compressed_response_before_body_consumption():
    sync_body = TrackingSyncStream([b"compressed"])
    sync = SyncHTTPTransport(
        HTTPTransportConfig("https://api.example.com", resolve_host=False),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"content-encoding": "gzip"},
                stream=sync_body,
            )
        ),
    )
    with (
        pytest.raises(TransportSecurityError, match="Compressed"),
        sync.stream("GET", "/events", headers={"Accept-Encoding": "gzip"}),
    ):
        pass
    assert sync_body.closed is True
    sync.close()

    async def scenario():
        async_body = TrackingAsyncStream([b"compressed"])
        observed = {}

        async def handler(request):
            observed["encoding"] = request.headers["accept-encoding"]
            return httpx.Response(
                200,
                headers={"content-encoding": "br"},
                stream=async_body,
            )

        client = AsyncHTTPTransport(
            HTTPTransportConfig("https://api.example.com", resolve_host=False),
            transport=httpx.MockTransport(handler),
        )
        with pytest.raises(TransportSecurityError, match="Compressed"):
            async with client.stream("GET", "/events"):
                pass
        assert async_body.closed is True
        await client.close()
        return observed

    assert asyncio.run(scenario())["encoding"] == "identity"

    redirect_body = TrackingSyncStream([])
    redirect = httpx.MockTransport(
        lambda request: httpx.Response(
            307,
            headers={"location": "https://attacker.example/events"},
            stream=redirect_body,
        )
    )
    client = SyncHTTPTransport(
        HTTPTransportConfig("https://api.example.com", resolve_host=False),
        transport=redirect,
    )
    with (
        pytest.raises(TransportSecurityError, match="redirects"),
        client.stream("GET", "/events"),
    ):
        pass
    assert redirect_body.closed is True
    client.close()


def test_stream_read_error_is_redacted_without_secret_exception_chain():
    secret = "stream-secret-canary"
    body = TrackingSyncStream(
        [b"data: safe\n"],
        httpx.ReadError(f"provider failed with {secret}"),
    )
    client = SyncHTTPTransport(
        HTTPTransportConfig("https://api.example.com", resolve_host=False),
        transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=body)),
        sensitive_values=(secret,),
    )

    with (
        pytest.raises(TransportRequestError) as caught,
        client.stream("GET", "/events") as response,
    ):
        list(response.iter_lines())

    assert secret not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert body.closed is True
    client.close()


def test_invalid_utf8_has_no_provider_body_in_exception_chain():
    body = TrackingSyncStream([b"data: \xff\n"])
    client = _sync_client(body)

    with (
        pytest.raises(TransportRequestError) as caught,
        client.stream("GET", "/events") as response,
    ):
        list(response.iter_lines())

    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert "\\xff" not in str(caught.value)
    assert body.closed is True
    client.close()


def test_async_stream_matches_lines_limits_and_early_close():
    async def scenario():
        body = TrackingAsyncStream([b"data: one\r", b"\n\ndata: two\n"])
        client = _async_client(body)
        async with client.stream("POST", "/chat", json={"stream": True}) as response:
            lines = [line async for line in response.aiter_lines()]
        assert body.closed is True
        await client.close()

        limited_body = TrackingAsyncStream([b"123", b"45\n"])
        client = _async_client(
            limited_body,
            max_response_bytes=10,
            max_stream_chunk_bytes=10,
            max_sse_line_bytes=4,
        )
        with pytest.raises(ResponseTooLargeError, match="SSE line"):
            async with client.stream("GET", "/events") as response:
                _ = [line async for line in response.aiter_lines()]
        assert limited_body.closed is True
        await client.close()
        return lines

    assert asyncio.run(scenario()) == ["data: one", "", "data: two"]


def test_async_stream_caller_cancellation_path_closes_response():
    async def scenario():
        body = TrackingAsyncStream([b"data: one\n"])
        client = _async_client(body)
        with pytest.raises(asyncio.CancelledError):
            async with client.stream("GET", "/events"):
                raise asyncio.CancelledError()
        assert body.closed is True
        await client.close()

    asyncio.run(scenario())


def test_streams_enforce_total_deadline_during_cancellation_resistant_read():
    sync_release = threading.Event()

    class BlockingSyncStream(httpx.SyncByteStream):
        def __iter__(self):
            sync_release.wait(timeout=2)
            yield b"late"

        def close(self):
            pass

    sync = _sync_client(
        BlockingSyncStream(), timeout_seconds=0.02, connect_timeout_seconds=0.01
    )
    started = time.monotonic()
    try:
        with (
            pytest.raises(TransportTimeoutError, match="total deadline"),
            sync.stream("GET", "/slow") as response,
        ):
            list(response.iter_bytes())
        assert time.monotonic() - started < 0.25
    finally:
        sync_release.set()
    sync.close()

    async def scenario():
        async_release = threading.Event()

        class BlockingAsyncStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                try:
                    while not async_release.is_set():
                        await asyncio.sleep(0.005)
                except asyncio.CancelledError:
                    while not async_release.is_set():
                        await asyncio.sleep(0.005)
                yield b"late"

            async def aclose(self):
                pass

        client = _async_client(
            BlockingAsyncStream(),
            timeout_seconds=0.02,
            connect_timeout_seconds=0.01,
        )
        async_started = time.monotonic()
        try:
            with pytest.raises(TransportTimeoutError, match="total deadline"):
                async with client.stream("GET", "/slow") as response:
                    _ = [chunk async for chunk in response.aiter_bytes()]
            assert time.monotonic() - async_started < 0.25
        finally:
            async_release.set()
            await asyncio.sleep(0.02)
            await client.close()

    asyncio.run(scenario())
