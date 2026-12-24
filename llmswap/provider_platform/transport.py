"""Secure HTTP transport primitives for provider adapters.

This module deliberately contains no provider-specific request or response
logic. Protocol adapters can share these controls without sharing an SDK or
running an async event loop inside the synchronous API.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json as json_module
import queue
import socket
import threading
import time
from collections.abc import (
    AsyncIterator,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote, urlparse, urlunparse

import httpx

from ..security import remove_sensitive_data, validate_network_address


class TransportSecurityError(ValueError):
    """Raised before a request crosses an unsafe network boundary."""


class TransportRequestError(RuntimeError):
    """Secret-safe wrapper for transport failures."""


class TransportTimeoutError(TransportRequestError):
    """Raised when a provider exchange exceeds its total wall-clock budget."""


class ResponseTooLargeError(TransportRequestError):
    """Raised when a provider response exceeds the configured byte limit."""


Resolver = Callable[[str, int], Iterable[str]]
_MAX_PENDING_RESOLVERS = 4
_RESOLVER_SLOTS = threading.BoundedSemaphore(_MAX_PENDING_RESOLVERS)
_MAX_PENDING_SYNC_EXCHANGES = 16
_SYNC_EXCHANGE_SLOTS = threading.BoundedSemaphore(_MAX_PENDING_SYNC_EXCHANGES)
_SYNC_CLEANUP_SLOTS = threading.BoundedSemaphore(4)


def _run_sync_with_deadline(
    call: Callable[[], Any],
    *,
    timeout: float,
    cleanup_late_result: Callable[[Any], None] | None = None,
    cleanup_operation: bool = False,
) -> Any:
    """Run cancellation-resistant sync code behind a bounded hard deadline."""

    if timeout <= 0:
        raise TransportTimeoutError("Provider request exceeded its total deadline")
    slots = _SYNC_CLEANUP_SLOTS if cleanup_operation else _SYNC_EXCHANGE_SLOTS
    if not slots.acquire(blocking=False):
        raise TransportRequestError("Provider request capacity is exhausted")
    outcome: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)
    expired = threading.Event()

    def invoke() -> None:
        succeeded = False
        value: Any = None
        try:
            value = call()
            succeeded = True
        except BaseException as error:
            value = error
        finally:
            if succeeded and expired.is_set() and cleanup_late_result is not None:
                with suppress(Exception):
                    cleanup_late_result(value)
            with suppress(queue.Full):
                outcome.put_nowait((succeeded, value))
            slots.release()

    try:
        threading.Thread(
            target=invoke,
            name="llmswap-sync-provider-transport",
            daemon=True,
        ).start()
    except BaseException:
        slots.release()
        raise

    try:
        succeeded, value = outcome.get(timeout=timeout)
    except queue.Empty:
        expired.set()
        raise TransportTimeoutError(
            "Provider request exceeded its total deadline"
        ) from None
    if not succeeded:
        if isinstance(value, BaseException):
            raise value
        raise TransportRequestError("Provider request failed")
    return value


def _system_resolver(host: str, port: int) -> Iterable[str]:
    records = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return (str(record[4][0]) for record in records)


def _resolved_addresses(host: str, port: int, resolver: Resolver) -> tuple[str, ...]:
    """Resolve without retaining resolver exceptions that may contain host data."""

    resolution_failed = False
    try:
        addresses = tuple(resolver(host, port))
    except Exception:  # noqa: BLE001 - resolver failures are deliberately opaque
        resolution_failed = True
        addresses = ()
    if resolution_failed:
        raise TransportSecurityError("Provider endpoint hostname could not be resolved")
    if not addresses:
        raise TransportSecurityError(
            "Provider endpoint hostname did not resolve to an address"
        )
    return addresses


def _start_bounded_resolution(
    host: str, port: int, resolver: Resolver
) -> queue.Queue[tuple[str, ...] | None]:
    """Start one daemon resolver while globally bounding abandoned lookups."""

    if not _RESOLVER_SLOTS.acquire(blocking=False):
        raise TransportSecurityError("Provider endpoint hostname resolution is busy")
    result: queue.Queue[tuple[str, ...] | None] = queue.Queue(maxsize=1)

    def run() -> None:
        try:
            try:
                addresses = _resolved_addresses(host, port, resolver)
            except Exception:  # noqa: BLE001 - never retain resolver exception text
                addresses = None
            result.put_nowait(addresses)
        finally:
            _RESOLVER_SLOTS.release()

    threading.Thread(
        target=run,
        name="llmswap-bounded-resolver",
        daemon=True,
    ).start()
    return result


def _resolved_addresses_bounded(
    host: str, port: int, resolver: Resolver, timeout: float
) -> tuple[str, ...]:
    result = _start_bounded_resolution(host, port, resolver)
    try:
        addresses = result.get(timeout=timeout)
    except queue.Empty:
        raise TransportSecurityError(
            "Provider endpoint hostname resolution timed out"
        ) from None
    if addresses is None:
        raise TransportSecurityError("Provider endpoint hostname could not be resolved")
    return addresses


async def _resolved_addresses_bounded_async(
    host: str, port: int, resolver: Resolver, timeout: float
) -> tuple[str, ...]:
    result = _start_bounded_resolution(host, port, resolver)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        try:
            addresses = result.get_nowait()
        except queue.Empty:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TransportSecurityError(
                    "Provider endpoint hostname resolution timed out"
                ) from None
            await asyncio.sleep(min(0.01, remaining))
            continue
        if addresses is None:
            raise TransportSecurityError(
                "Provider endpoint hostname could not be resolved"
            )
        return addresses


def _is_explicit_loopback(host: str) -> bool:
    if host.lower() in {"localhost", "localhost.localdomain"}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_address(
    value: str,
    *,
    allow_private_network: bool,
    explicit_loopback: bool,
) -> None:
    validate_network_address(
        value,
        allow_private_network=allow_private_network,
        explicit_loopback=explicit_loopback,
        error_cls=TransportSecurityError,
        context="provider",
    )


def validate_endpoint_url(
    url: str,
    *,
    allow_private_network: bool = False,
    resolve_host: bool = False,
    resolver: Resolver | None = None,
) -> str:
    """Validate and normalize one provider base URL.

    Public and private-network endpoints require HTTPS. Plain HTTP is accepted
    only when the caller explicitly names a loopback destination. Credentials,
    queries, fragments, and control characters are never valid in a base URL.
    """

    raw = str(url).strip()
    if not raw or any(ord(character) < 32 for character in raw):
        raise TransportSecurityError("Provider endpoint is empty or malformed")

    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise TransportSecurityError(
            "Provider endpoint must be an absolute HTTP(S) URL"
        )
    if parsed.username or parsed.password:
        raise TransportSecurityError(
            "Credentials must not be embedded in a provider URL"
        )
    if parsed.query or parsed.fragment:
        raise TransportSecurityError(
            "Provider base URL must not contain a query or fragment"
        )
    invalid_port = False
    try:
        _ = parsed.port
    except ValueError:
        invalid_port = True
    if invalid_port:
        raise TransportSecurityError("Provider endpoint has an invalid port")

    host = parsed.hostname.lower()
    explicit_loopback = _is_explicit_loopback(host)
    if parsed.scheme == "http" and not explicit_loopback:
        raise TransportSecurityError(
            "Provider endpoints require HTTPS; HTTP is allowed only for loopback"
        )

    try:
        literal_address = ipaddress.ip_address(host)
    except ValueError:
        literal_address = None
    if literal_address is not None:
        _validate_address(
            str(literal_address),
            allow_private_network=allow_private_network,
            explicit_loopback=explicit_loopback,
        )

    if resolve_host and literal_address is None:
        lookup = resolver or _system_resolver
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        addresses = _resolved_addresses(host, port, lookup)
        for address in addresses:
            _validate_address(
                address,
                allow_private_network=allow_private_network,
                explicit_loopback=explicit_loopback,
            )

    path = parsed.path.rstrip("/")
    normalized = parsed._replace(
        scheme=parsed.scheme.lower(),
        netloc=parsed.netloc.lower(),
        path=path,
        params="",
        query="",
        fragment="",
    )
    return urlunparse(normalized)


def join_endpoint_path(base_url: str, path: str) -> str:
    """Join an adapter-owned relative path without changing the approved host."""

    candidate = str(path)
    if not candidate or any(ord(character) < 32 for character in candidate):
        raise TransportSecurityError("Provider request path is empty or malformed")
    parsed_path = urlparse(candidate)
    if (
        parsed_path.scheme
        or parsed_path.netloc
        or parsed_path.query
        or parsed_path.fragment
    ):
        raise TransportSecurityError(
            "Provider request path must be a relative URL path"
        )
    decoded_segments = unquote(parsed_path.path).replace("\\", "/").split("/")
    if any(segment in {".", ".."} for segment in decoded_segments):
        raise TransportSecurityError("Provider request path contains traversal")

    parsed_base = urlparse(base_url)
    joined_path = f"{parsed_base.path.rstrip('/')}/{parsed_path.path.lstrip('/')}"
    return urlunparse(parsed_base._replace(path=joined_path))


@dataclass(frozen=True)
class HTTPTransportConfig:
    """Bounded, privacy-preserving transport configuration."""

    base_url: str
    timeout_seconds: float = 30.0
    connect_timeout_seconds: float = 10.0
    max_connections: int = 20
    max_keepalive_connections: int = 10
    max_response_bytes: int = 10 * 1024 * 1024
    max_stream_chunk_bytes: int = 1024 * 1024
    max_sse_line_bytes: int = 256 * 1024
    allow_private_network: bool = False
    resolve_host: bool = True
    trust_env: bool = False

    def __post_init__(self) -> None:
        normalized = validate_endpoint_url(
            self.base_url,
            allow_private_network=self.allow_private_network,
            # Configuration loading validates syntax and literal addresses only.
            # The final destination is resolved, validated and pinned per request.
            resolve_host=False,
        )
        object.__setattr__(self, "base_url", normalized)
        if not 0 < self.timeout_seconds <= 600:
            raise ValueError("timeout_seconds must be between 0 and 600")
        if not 0 < self.connect_timeout_seconds <= self.timeout_seconds:
            raise ValueError(
                "connect_timeout_seconds must be positive and not exceed timeout"
            )
        if not 1 <= self.max_connections <= 1_000:
            raise ValueError("max_connections must be between 1 and 1000")
        if not 0 <= self.max_keepalive_connections <= self.max_connections:
            raise ValueError(
                "max_keepalive_connections must not exceed max_connections"
            )
        if not 1 <= self.max_response_bytes <= 100 * 1024 * 1024:
            raise ValueError("max_response_bytes must be between 1 byte and 100 MiB")
        object.__setattr__(
            self,
            "max_stream_chunk_bytes",
            min(self.max_stream_chunk_bytes, self.max_response_bytes),
        )
        object.__setattr__(
            self,
            "max_sse_line_bytes",
            min(self.max_sse_line_bytes, self.max_response_bytes),
        )
        if not 1 <= self.max_stream_chunk_bytes <= 100 * 1024 * 1024:
            raise ValueError(
                "max_stream_chunk_bytes must be between 1 byte and 100 MiB"
            )
        if not 1 <= self.max_sse_line_bytes <= 100 * 1024 * 1024:
            raise ValueError("max_sse_line_bytes must be between 1 byte and 100 MiB")


def _safe_error(error: Exception, sensitive_values: Sequence[str]) -> str:
    result = str(error)
    for value in sensitive_values:
        result = remove_sensitive_data(result, value)
    return remove_sensitive_data(result)


def _pinned_request(
    request: httpx.Request,
    *,
    allow_private_network: bool,
    resolver: Resolver,
    resolution_timeout: float = 10.0,
) -> httpx.Request:
    """Create a request whose connection target is a validated IP literal.

    The HTTP Host header and TLS SNI retain the original hostname, so certificate
    verification and virtual hosting work normally. The downstream transport
    receives only the literal address and therefore performs no second DNS
    lookup between validation and connection.
    """

    host = request.url.host
    explicit_loopback = _is_explicit_loopback(host)
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None

    if literal is None:
        port = request.url.port or (443 if request.url.scheme == "https" else 80)
        addresses = _resolved_addresses_bounded(
            host, port, resolver, resolution_timeout
        )
        for address in addresses:
            _validate_address(
                address,
                allow_private_network=allow_private_network,
                explicit_loopback=explicit_loopback,
            )
        destination = addresses[0]
    else:
        destination = str(literal)
        _validate_address(
            destination,
            allow_private_network=allow_private_network,
            explicit_loopback=explicit_loopback,
        )

    return _clone_pinned_request(request, destination, host)


async def _pinned_request_async(
    request: httpx.Request,
    *,
    allow_private_network: bool,
    resolver: Resolver,
) -> httpx.Request:
    """Pin without blocking the event loop or retaining timed-out workers."""

    host = request.url.host
    explicit_loopback = _is_explicit_loopback(host)
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is None:
        timeout_data = request.extensions.get("timeout", {})
        connect_timeout = timeout_data.get("connect") or 10.0
        port = request.url.port or (443 if request.url.scheme == "https" else 80)
        addresses = await _resolved_addresses_bounded_async(
            host, port, resolver, float(connect_timeout)
        )
        for address in addresses:
            _validate_address(
                address,
                allow_private_network=allow_private_network,
                explicit_loopback=explicit_loopback,
            )
        destination = addresses[0]
    else:
        destination = str(literal)
        _validate_address(
            destination,
            allow_private_network=allow_private_network,
            explicit_loopback=explicit_loopback,
        )
    return _clone_pinned_request(request, destination, host)


def _clone_pinned_request(
    request: httpx.Request, destination: str, original_host: str
) -> httpx.Request:
    extensions = dict(request.extensions)
    extensions["sni_hostname"] = original_host
    pinned = httpx.Request(
        request.method,
        request.url.copy_with(host=destination),
        headers=request.headers.raw,
        extensions=extensions,
    )
    pinned.stream = request.stream
    return pinned


class _PinnedSyncTransport(httpx.BaseTransport):
    """Resolve, validate, then connect to the exact validated IP address."""

    def __init__(
        self,
        inner: httpx.BaseTransport,
        *,
        allow_private_network: bool,
        resolver: Resolver,
        resolution_timeout: float = 10.0,
    ) -> None:
        self._inner = inner
        self._allow_private_network = allow_private_network
        self._resolver = resolver
        self._resolution_timeout = resolution_timeout

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        pinned = _pinned_request(
            request,
            allow_private_network=self._allow_private_network,
            resolver=self._resolver,
            resolution_timeout=self._resolution_timeout,
        )
        return self._inner.handle_request(pinned)

    def close(self) -> None:
        self._inner.close()


class _PinnedAsyncTransport(httpx.AsyncBaseTransport):
    """Async counterpart to the literal-address pinned sync transport."""

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport,
        *,
        allow_private_network: bool,
        resolver: Resolver,
    ) -> None:
        self._inner = inner
        self._allow_private_network = allow_private_network
        self._resolver = resolver

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        pinned = await _pinned_request_async(
            request,
            allow_private_network=self._allow_private_network,
            resolver=self._resolver,
        )
        return await self._inner.handle_async_request(pinned)

    async def aclose(self) -> None:
        await self._inner.aclose()


def _bounded_content(response: httpx.Response, limit: int) -> bytes:
    _check_identity_encoding(response)
    content_length = response.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > limit:
                raise ResponseTooLargeError("Provider response exceeded byte limit")
        except ValueError:
            pass
    chunks = []
    total = 0
    for chunk in response.iter_bytes():
        total += len(chunk)
        if total > limit:
            raise ResponseTooLargeError("Provider response exceeded byte limit")
        chunks.append(chunk)
    return b"".join(chunks)


async def _bounded_content_async(response: httpx.Response, limit: int) -> bytes:
    _check_identity_encoding(response)
    content_length = response.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > limit:
                raise ResponseTooLargeError("Provider response exceeded byte limit")
        except ValueError:
            pass
    chunks = []
    total = 0
    async for chunk in response.aiter_bytes():
        total += len(chunk)
        if total > limit:
            raise ResponseTooLargeError("Provider response exceeded byte limit")
        chunks.append(chunk)
    return b"".join(chunks)


class SyncStreamResponse:
    """A bounded streaming response owned by ``SyncHTTPTransport.stream``."""

    def __init__(
        self,
        response: httpx.Response,
        config: HTTPTransportConfig,
        sensitive_values: Sequence[str],
        *,
        deadline: float,
    ) -> None:
        self._response = response
        self._config = config
        self._sensitive_values = sensitive_values
        self._deadline = deadline
        self._consumed = False
        _check_identity_encoding(response)
        _check_content_length(response, config.max_response_bytes)

    @property
    def status_code(self) -> int:
        return self._response.status_code

    @property
    def headers(self) -> httpx.Headers:
        return self._response.headers

    @property
    def request(self) -> httpx.Request:
        return self._response.request

    def iter_bytes(self) -> Iterator[bytes]:
        """Yield decoded response chunks within per-chunk and total limits.

        Uses one bounded background reader thread per stream (rather than a thread
        per chunk) so hard wall-clock deadlines remain enforceable without O(chunks)
        thread-creation overhead.
        """
        if self._consumed:
            raise RuntimeError("Provider stream has already been consumed")
        self._consumed = True
        if self._deadline - time.monotonic() <= 0:
            raise TransportTimeoutError("Provider request exceeded its total deadline")
        if not _SYNC_EXCHANGE_SLOTS.acquire(blocking=False):
            raise TransportRequestError("Provider request capacity is exhausted")

        chunk_queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=4)
        stop_event = threading.Event()

        def reader() -> None:
            try:
                for chunk in self._response.iter_bytes():
                    if stop_event.is_set():
                        return
                    while not stop_event.is_set():
                        try:
                            chunk_queue.put(("chunk", chunk), timeout=0.05)
                            break
                        except queue.Full:
                            continue
                with suppress(queue.Full):
                    chunk_queue.put(("done", None), timeout=0.05)
            except BaseException as error:  # noqa: BLE001 - propagate stream failure
                with suppress(queue.Full):
                    chunk_queue.put(("error", error), timeout=0.05)
            finally:
                _SYNC_EXCHANGE_SLOTS.release()

        try:
            threading.Thread(
                target=reader,
                name="llmswap-sync-stream-reader",
                daemon=True,
            ).start()
        except BaseException:
            _SYNC_EXCHANGE_SLOTS.release()
            raise

        total = 0
        try:
            while True:
                remaining = self._deadline - time.monotonic()
                if remaining <= 0:
                    raise TransportTimeoutError(
                        "Provider request exceeded its total deadline"
                    )
                try:
                    kind, payload = chunk_queue.get(timeout=remaining)
                except queue.Empty:
                    raise TransportTimeoutError(
                        "Provider request exceeded its total deadline"
                    ) from None

                if kind == "done":
                    return
                if kind == "error":
                    if isinstance(payload, TransportTimeoutError):
                        raise payload
                    raise TransportRequestError(
                        _safe_error(payload, self._sensitive_values)
                    ) from None

                chunk = payload
                if chunk is None:
                    raise TransportRequestError(
                        "Provider stream returned an empty chunk"
                    )
                if len(chunk) > self._config.max_stream_chunk_bytes:
                    raise ResponseTooLargeError(
                        "Provider stream chunk exceeded byte limit"
                    )
                total += len(chunk)
                if total > self._config.max_response_bytes:
                    raise ResponseTooLargeError(
                        "Provider streaming response exceeded byte limit"
                    )
                yield chunk
        finally:
            stop_event.set()

    def iter_lines(self) -> Iterator[str]:
        """Yield UTF-8 SSE lines without allowing an unbounded line buffer."""

        buffer = bytearray()
        for chunk in self.iter_bytes():
            buffer.extend(chunk)
            while True:
                newline = buffer.find(b"\n")
                if newline < 0:
                    break
                raw_line = bytes(buffer[:newline])
                del buffer[: newline + 1]
                yield _decode_stream_line(raw_line, self._config.max_sse_line_bytes)
            if len(buffer) > self._config.max_sse_line_bytes:
                raise ResponseTooLargeError("Provider SSE line exceeded byte limit")
        if buffer:
            yield _decode_stream_line(bytes(buffer), self._config.max_sse_line_bytes)

    def close(self) -> None:
        self._response.close()


class AsyncStreamResponse:
    """A bounded streaming response owned by ``AsyncHTTPTransport.stream``."""

    def __init__(
        self,
        response: httpx.Response,
        config: HTTPTransportConfig,
        sensitive_values: Sequence[str],
        *,
        worker_loop: asyncio.AbstractEventLoop,
        deadline: float,
    ) -> None:
        self._response = response
        self._config = config
        self._sensitive_values = sensitive_values
        self._worker_loop = worker_loop
        self._deadline = deadline
        self._iterator: AsyncIterator[bytes] | None = None
        self._consumed = False
        _check_identity_encoding(response)
        _check_content_length(response, config.max_response_bytes)

    @property
    def status_code(self) -> int:
        return self._response.status_code

    @property
    def headers(self) -> httpx.Headers:
        return self._response.headers

    @property
    def request(self) -> httpx.Request:
        return self._response.request

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        """Yield decoded chunks with sync-equivalent resource bounds."""

        if self._consumed:
            raise RuntimeError("Provider stream has already been consumed")
        self._consumed = True
        total = 0
        while True:
            failure: TransportRequestError | None = None
            try:
                chunk = await self._run_on_worker(self._next_chunk())
            except StopAsyncIteration:
                return
            except TransportTimeoutError:
                raise
            except Exception as error:  # noqa: BLE001 - normalize HTTP stream errors
                failure = TransportRequestError(
                    _safe_error(error, self._sensitive_values)
                )
            if failure is not None:
                raise failure
            if len(chunk) > self._config.max_stream_chunk_bytes:
                raise ResponseTooLargeError("Provider stream chunk exceeded byte limit")
            total += len(chunk)
            if total > self._config.max_response_bytes:
                raise ResponseTooLargeError(
                    "Provider streaming response exceeded byte limit"
                )
            yield chunk

    async def aiter_lines(self) -> AsyncIterator[str]:
        """Yield bounded UTF-8 SSE lines with sync-equivalent semantics."""

        buffer = bytearray()
        async for chunk in self.aiter_bytes():
            buffer.extend(chunk)
            while True:
                newline = buffer.find(b"\n")
                if newline < 0:
                    break
                raw_line = bytes(buffer[:newline])
                del buffer[: newline + 1]
                yield _decode_stream_line(raw_line, self._config.max_sse_line_bytes)
            if len(buffer) > self._config.max_sse_line_bytes:
                raise ResponseTooLargeError("Provider SSE line exceeded byte limit")
        if buffer:
            yield _decode_stream_line(bytes(buffer), self._config.max_sse_line_bytes)

    async def _next_chunk(self) -> bytes:
        if self._iterator is None:
            self._iterator = self._response.aiter_bytes().__aiter__()
        return await self._iterator.__anext__()

    async def _run_on_worker(self, coroutine: Any, *, cleanup: bool = False) -> Any:
        timeout = (
            min(self._config.connect_timeout_seconds, 2.0)
            if cleanup
            else self._deadline - time.monotonic()
        )
        if timeout <= 0:
            coroutine.close()
            raise TransportTimeoutError("Provider stream exceeded its total deadline")
        future = asyncio.run_coroutine_threadsafe(coroutine, self._worker_loop)
        wrapped = asyncio.wrap_future(future)
        try:
            done, _pending = await asyncio.wait({wrapped}, timeout=timeout)
        except BaseException:
            future.cancel()
            raise
        if not done:
            future.cancel()
            raise TransportTimeoutError("Provider stream exceeded its total deadline")
        return wrapped.result()

    async def aclose(self) -> None:
        await self._run_on_worker(self._response.aclose(), cleanup=True)


def _check_content_length(response: httpx.Response, limit: int) -> None:
    content_length = response.headers.get("content-length")
    if content_length:
        try:
            exceeds_limit = int(content_length) > limit
        except ValueError:
            exceeds_limit = False
        if exceeds_limit:
            raise ResponseTooLargeError("Provider response exceeded byte limit")


def _check_identity_encoding(response: httpx.Response) -> None:
    encoding = response.headers.get("content-encoding", "identity").strip().lower()
    if encoding != "identity":
        raise TransportSecurityError(
            "Compressed provider responses are disabled to enforce byte limits"
        )


def _identity_headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    result = dict(headers or {})
    for name in tuple(result):
        if name.lower() == "accept-encoding":
            del result[name]
    result["Accept-Encoding"] = "identity"
    return result


def _request_payload(
    headers: Mapping[str, str] | None, value: Any
) -> tuple[dict[str, str], bytes | None]:
    """Serialize adapter JSON identically across supported HTTPX versions."""

    result = _identity_headers(headers)
    if value is None:
        return result, None
    content = json_module.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    if not any(name.lower() == "content-type" for name in result):
        result["Content-Type"] = "application/json"
    return result, content


def _decode_stream_line(raw_line: bytes, limit: int) -> str:
    if len(raw_line) > limit:
        raise ResponseTooLargeError("Provider SSE line exceeded byte limit")
    if raw_line.endswith(b"\r"):
        raw_line = raw_line[:-1]
    invalid_utf8 = False
    try:
        decoded = raw_line.decode("utf-8")
    except UnicodeDecodeError:
        invalid_utf8 = True
        decoded = ""
    if invalid_utf8:
        raise TransportRequestError("Provider stream was not valid UTF-8")
    return decoded


class SyncHTTPTransport:
    """Synchronous bounded transport with redirects and proxy inheritance off."""

    def __init__(
        self,
        config: HTTPTransportConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        sensitive_values: Sequence[str] = (),
        resolver: Resolver | None = None,
    ):
        self.config = config
        self._sensitive_values = tuple(value for value in sensitive_values if value)
        timeout = httpx.Timeout(
            config.timeout_seconds, connect=config.connect_timeout_seconds
        )
        limits = httpx.Limits(
            max_connections=config.max_connections,
            max_keepalive_connections=config.max_keepalive_connections,
        )
        if transport is None:
            transport = _PinnedSyncTransport(
                httpx.HTTPTransport(
                    limits=limits,
                    trust_env=config.trust_env,
                    retries=0,
                ),
                allow_private_network=config.allow_private_network,
                resolver=resolver or _system_resolver,
                resolution_timeout=config.connect_timeout_seconds,
            )
        self._client = httpx.Client(
            timeout=timeout,
            limits=limits,
            follow_redirects=False,
            trust_env=config.trust_env,
            transport=transport,
        )

    def request(
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Any = None,
    ) -> httpx.Response:
        url = join_endpoint_path(self.config.base_url, path)
        deadline = time.monotonic() + self.config.timeout_seconds
        validate_endpoint_url(
            self.config.base_url,
            allow_private_network=self.config.allow_private_network,
            resolve_host=False,
        )
        try:
            request_headers, request_content = _request_payload(headers, json)

            def perform() -> httpx.Response:
                with self._client.stream(
                    method,
                    url,
                    headers=request_headers,
                    content=request_content,
                    follow_redirects=False,
                ) as response:
                    if response.is_redirect:
                        raise TransportSecurityError(
                            "Provider redirects are disabled by default"
                        )
                    content = _bounded_content(response, self.config.max_response_bytes)
                    if time.monotonic() > deadline:
                        raise TransportTimeoutError(
                            "Provider request exceeded its total deadline"
                        )
                    return httpx.Response(
                        response.status_code,
                        headers=response.headers,
                        content=content,
                        request=response.request,
                        extensions=response.extensions,
                    )

            return _run_sync_with_deadline(
                perform,
                timeout=deadline - time.monotonic(),
            )
        except (TransportSecurityError, ResponseTooLargeError, TransportTimeoutError):
            raise
        except Exception as error:  # noqa: BLE001 - normalize all HTTP client errors
            failure = TransportRequestError(_safe_error(error, self._sensitive_values))
        raise failure

    @contextmanager
    def stream(
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Any = None,
    ) -> Iterator[SyncStreamResponse]:
        """Open one bounded stream and close it on exit or early cancellation."""

        url = join_endpoint_path(self.config.base_url, path)
        deadline = time.monotonic() + self.config.timeout_seconds
        validate_endpoint_url(
            self.config.base_url,
            allow_private_network=self.config.allow_private_network,
            resolve_host=False,
        )
        failure: TransportRequestError | None = None
        response: httpx.Response | None = None
        try:
            request_headers, request_content = _request_payload(headers, json)

            def open_response() -> httpx.Response:
                request = self._client.build_request(
                    method,
                    url,
                    headers=request_headers,
                    content=request_content,
                )
                return self._client.send(request, stream=True)

            response = _run_sync_with_deadline(
                open_response,
                timeout=deadline - time.monotonic(),
                cleanup_late_result=lambda late: late.close(),
            )
        except TransportSecurityError:
            raise
        except TransportTimeoutError:
            raise
        except Exception as error:  # noqa: BLE001 - normalize HTTP open errors
            failure = TransportRequestError(_safe_error(error, self._sensitive_values))
        if failure is not None:
            raise failure
        assert response is not None

        if response.is_redirect:
            response.close()
            raise TransportSecurityError("Provider redirects are disabled by default")

        try:
            wrapped = SyncStreamResponse(
                response,
                self.config,
                self._sensitive_values,
                deadline=deadline,
            )
        except Exception:
            response.close()
            raise

        try:
            yield wrapped
        except BaseException:
            with suppress(Exception):
                response.close()
            raise
        close_failure: TransportRequestError | None = None
        try:
            response.close()
        except Exception as error:  # noqa: BLE001 - normalize HTTP close errors
            close_failure = TransportRequestError(
                _safe_error(error, self._sensitive_values)
            )
        if close_failure is not None:
            raise close_failure

    def close(self) -> None:
        _run_sync_with_deadline(
            self._client.close,
            timeout=min(self.config.connect_timeout_seconds, 2.0),
            cleanup_operation=True,
        )

    def __enter__(self) -> SyncHTTPTransport:  # noqa: PYI034 - Python 3.9
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


class AsyncHTTPTransport:
    """Asynchronous transport with a hard, isolated wall-clock boundary.

    HTTPX and arbitrary custom transports may suppress task cancellation.  The
    owned client therefore runs on a dedicated daemon event-loop thread.  A
    caller deadline can return without waiting for a cancellation-resistant
    backend, while one transport can strand at most its own bounded worker.
    Closing the transport stops that loop even if a provider operation is bad.
    """

    def __init__(
        self,
        config: HTTPTransportConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sensitive_values: Sequence[str] = (),
        resolver: Resolver | None = None,
    ):
        self.config = config
        self._sensitive_values = tuple(value for value in sensitive_values if value)
        self._timeout = httpx.Timeout(
            config.timeout_seconds, connect=config.connect_timeout_seconds
        )
        self._limits = httpx.Limits(
            max_connections=config.max_connections,
            max_keepalive_connections=config.max_keepalive_connections,
        )
        if transport is None:
            transport = _PinnedAsyncTransport(
                httpx.AsyncHTTPTransport(
                    limits=self._limits,
                    trust_env=config.trust_env,
                    retries=0,
                ),
                allow_private_network=config.allow_private_network,
                resolver=resolver or _system_resolver,
            )
        self._transport = transport
        self._loop: asyncio.AbstractEventLoop | None = None
        self._client: httpx.AsyncClient | None = None
        self._ready = threading.Event()
        self._startup_failed = False
        self._closed = False
        self._thread = threading.Thread(
            target=self._run_worker_loop,
            name="llmswap-async-provider-transport",
            daemon=True,
        )
        self._thread.start()
        if not self._ready.wait(timeout=min(config.connect_timeout_seconds, 10.0)):
            raise TransportRequestError("Async provider transport failed to start")
        if self._startup_failed:
            raise TransportRequestError("Async provider transport failed to start")

    def _run_worker_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            self._client = httpx.AsyncClient(
                timeout=self._timeout,
                limits=self._limits,
                follow_redirects=False,
                trust_env=self.config.trust_env,
                transport=self._transport,
            )
        except Exception:  # constructor details are never retained or exposed
            self._startup_failed = True
            self._ready.set()
            loop.close()
            return
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            # Do not wait for cancellation-resistant provider code here.  The
            # loop is isolated on a daemon thread precisely for that boundary.
            loop.close()

    async def _submit(self, coroutine: Any, *, timeout: float) -> Any:
        if self._closed or self._loop is None or self._client is None:
            coroutine.close()
            raise TransportRequestError("Async provider transport is closed")
        future = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
        wrapped = asyncio.wrap_future(future)
        try:
            done, _pending = await asyncio.wait({wrapped}, timeout=timeout)
        except BaseException:
            future.cancel()
            raise
        if not done:
            future.cancel()
            raise TransportTimeoutError("Provider request exceeded its total deadline")
        return wrapped.result()

    async def _request_impl(
        self,
        method: str,
        url: str,
        request_headers: Mapping[str, str],
        request_content: bytes | None,
    ) -> httpx.Response:
        client = self._client
        if client is None:
            raise TransportRequestError("Async provider transport is not initialized")
        async with client.stream(
            method,
            url,
            headers=request_headers,
            content=request_content,
            follow_redirects=False,
        ) as response:
            if response.is_redirect:
                raise TransportSecurityError(
                    "Provider redirects are disabled by default"
                )
            content = await _bounded_content_async(
                response, self.config.max_response_bytes
            )
            return httpx.Response(
                response.status_code,
                headers=response.headers,
                content=content,
                request=response.request,
                extensions=response.extensions,
            )

    async def request(
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Any = None,
    ) -> httpx.Response:
        url = join_endpoint_path(self.config.base_url, path)
        validate_endpoint_url(
            self.config.base_url,
            allow_private_network=self.config.allow_private_network,
            resolve_host=False,
        )
        try:
            request_headers, request_content = _request_payload(headers, json)
            return await self._submit(
                self._request_impl(method, url, request_headers, request_content),
                timeout=self.config.timeout_seconds,
            )
        except (TransportSecurityError, ResponseTooLargeError, TransportTimeoutError):
            raise
        except Exception as error:  # noqa: BLE001 - normalize all HTTP client errors
            failure = TransportRequestError(_safe_error(error, self._sensitive_values))
        raise failure

    async def _open_stream_impl(
        self,
        method: str,
        url: str,
        request_headers: Mapping[str, str],
        request_content: bytes | None,
    ) -> httpx.Response:
        client = self._client
        if client is None:
            raise TransportRequestError("Async provider transport is not initialized")
        request = client.build_request(
            method,
            url,
            headers=request_headers,
            content=request_content,
        )
        return await client.send(request, stream=True)

    @asynccontextmanager
    async def stream(
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Any = None,
    ) -> AsyncIterator[AsyncStreamResponse]:
        """Open one bounded async stream and deterministically close it."""

        url = join_endpoint_path(self.config.base_url, path)
        validate_endpoint_url(
            self.config.base_url,
            allow_private_network=self.config.allow_private_network,
            resolve_host=False,
        )
        deadline = time.monotonic() + self.config.timeout_seconds
        failure: TransportRequestError | None = None
        response: httpx.Response | None = None
        try:
            request_headers, request_content = _request_payload(headers, json)
            response = await self._submit(
                self._open_stream_impl(method, url, request_headers, request_content),
                timeout=max(0.0, deadline - time.monotonic()),
            )
        except TransportSecurityError:
            raise
        except TransportTimeoutError:
            raise
        except Exception as error:  # noqa: BLE001 - normalize HTTP open errors
            failure = TransportRequestError(_safe_error(error, self._sensitive_values))
        if failure is not None:
            raise failure
        assert response is not None

        if response.is_redirect:
            await self._submit(
                response.aclose(),
                timeout=min(self.config.connect_timeout_seconds, 2.0),
            )
            raise TransportSecurityError("Provider redirects are disabled by default")

        try:
            if self._loop is None:
                raise TransportRequestError(
                    "Async provider transport is not initialized"
                )
            wrapped = AsyncStreamResponse(
                response,
                self.config,
                self._sensitive_values,
                worker_loop=self._loop,
                deadline=deadline,
            )
        except Exception:
            await self._submit(
                response.aclose(),
                timeout=min(self.config.connect_timeout_seconds, 2.0),
            )
            raise

        try:
            yield wrapped
        except BaseException:
            with suppress(Exception):
                await wrapped.aclose()
            raise
        close_failure: TransportRequestError | None = None
        try:
            await wrapped.aclose()
        except Exception as error:  # noqa: BLE001 - normalize HTTP close errors
            close_failure = TransportRequestError(
                _safe_error(error, self._sensitive_values)
            )
        if close_failure is not None:
            raise close_failure

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        loop = self._loop
        client = self._client
        close_failure: TransportRequestError | None = None
        if loop is not None and client is not None and loop.is_running():
            future = asyncio.run_coroutine_threadsafe(client.aclose(), loop)
            wrapped = asyncio.wrap_future(future)
            try:
                done, _pending = await asyncio.wait(
                    {wrapped}, timeout=min(self.config.connect_timeout_seconds, 2.0)
                )
                if not done:
                    future.cancel()
                    close_failure = TransportRequestError(
                        "Async provider transport cleanup timed out"
                    )
                else:
                    wrapped.result()
            except Exception as error:  # noqa: BLE001 - sanitize cleanup failures
                close_failure = TransportRequestError(
                    _safe_error(error, self._sensitive_values)
                )
            finally:
                loop.call_soon_threadsafe(loop.stop)
        if close_failure is not None:
            raise close_failure

    async def __aenter__(self) -> AsyncHTTPTransport:  # noqa: PYI034 - Python 3.9
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        await self.close()
