"""Interfaces and safe failures shared by protocol adapters.

Adapters translate normalized values to a wire protocol.  They deliberately do
not select a provider, model, deployment, retry policy, or network trust mode.
"""

from __future__ import annotations

from collections.abc import AsyncIterable, Iterable, Mapping
from contextlib import AbstractAsyncContextManager, AbstractContextManager
from typing import Any, Protocol, runtime_checkable

import httpx

from ..contracts import (
    NormalizedError,
    NormalizedRequest,
    NormalizedResponse,
    NormalizedStreamEvent,
)


class AdapterError(RuntimeError):
    """An adapter failure containing only a normalized, secret-safe error."""

    def __init__(self, error: NormalizedError):
        if not isinstance(error, NormalizedError):
            raise TypeError("error must be a NormalizedError")
        self.error = error
        super().__init__(error.safe_message)


@runtime_checkable
class SyncRequestTransport(Protocol):
    """The bounded request surface required by a synchronous adapter."""

    def request(
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Any = None,
    ) -> httpx.Response: ...


@runtime_checkable
class AsyncRequestTransport(Protocol):
    """The bounded request surface required by an asynchronous adapter."""

    async def request(
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Any = None,
    ) -> httpx.Response: ...


@runtime_checkable
class SyncStreamResponse(Protocol):
    """A bounded streaming response owned by its transport."""

    @property
    def status_code(self) -> int: ...

    @property
    def headers(self) -> Mapping[str, str]: ...

    def iter_lines(self) -> Iterable[str | bytes]: ...


@runtime_checkable
class AsyncStreamResponse(Protocol):
    """The asynchronous equivalent of :class:`SyncStreamResponse`."""

    @property
    def status_code(self) -> int: ...

    @property
    def headers(self) -> Mapping[str, str]: ...

    def aiter_lines(self) -> AsyncIterable[str | bytes]: ...


@runtime_checkable
class SyncStreamingTransport(SyncRequestTransport, Protocol):
    """Expected streaming extension for the synchronous HTTP transport."""

    def stream(
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Any = None,
    ) -> AbstractContextManager[SyncStreamResponse]: ...


@runtime_checkable
class AsyncStreamingTransport(AsyncRequestTransport, Protocol):
    """Expected streaming extension for the asynchronous HTTP transport."""

    def stream(
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Any = None,
    ) -> AbstractAsyncContextManager[AsyncStreamResponse]: ...


class SyncProtocolAdapter(Protocol):
    """Provider-neutral synchronous generation surface."""

    def generate(self, request: NormalizedRequest) -> NormalizedResponse: ...

    def stream(self, request: NormalizedRequest) -> Iterable[NormalizedStreamEvent]: ...


class AsyncProtocolAdapter(Protocol):
    """Provider-neutral asynchronous generation surface."""

    async def generate(self, request: NormalizedRequest) -> NormalizedResponse: ...

    def stream(
        self, request: NormalizedRequest
    ) -> AsyncIterable[NormalizedStreamEvent]: ...


__all__ = [
    "AdapterError",
    "AsyncProtocolAdapter",
    "AsyncRequestTransport",
    "AsyncStreamResponse",
    "AsyncStreamingTransport",
    "SyncProtocolAdapter",
    "SyncRequestTransport",
    "SyncStreamResponse",
    "SyncStreamingTransport",
]
