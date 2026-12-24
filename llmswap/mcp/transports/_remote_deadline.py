"""Bounded hard-deadline execution for legacy remote MCP transports."""

from __future__ import annotations

import math
import socket
import threading
import urllib.error
from dataclasses import dataclass
from typing import Callable, Generic, List, Optional, TypeVar

_T = TypeVar("_T")
_MAX_REMOTE_OPERATIONS = 16
_REMOTE_OPERATION_SLOTS = threading.BoundedSemaphore(_MAX_REMOTE_OPERATIONS)


@dataclass(frozen=True)
class RemoteFailure:
    """Opaque failure metadata that never retains an upstream exception."""

    kind: str
    status: Optional[int] = None
    retry_after: Optional[float] = None


@dataclass(frozen=True)
class RemoteOutcome(Generic[_T]):
    """Value-or-failure result returned without raising an upstream exception."""

    value: Optional[_T] = None
    failure: Optional[RemoteFailure] = None


def _bounded_retry_after(error: urllib.error.HTTPError) -> Optional[float]:
    try:
        value = float(error.headers.get("Retry-After", ""))
    except (AttributeError, TypeError, ValueError):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return min(value, 3600.0)


def _opaque_failure(error: BaseException) -> RemoteFailure:
    if isinstance(error, urllib.error.HTTPError):
        try:
            status = int(error.code)
        except (TypeError, ValueError):
            status = None
        if status is not None and not 100 <= status <= 599:
            status = None
        return RemoteFailure(
            "http_status", status=status, retry_after=_bounded_retry_after(error)
        )
    if isinstance(error, urllib.error.URLError):
        if isinstance(error.reason, (TimeoutError, socket.timeout)):
            return RemoteFailure("timeout")
        return RemoteFailure("network")
    if isinstance(error, (TimeoutError, socket.timeout)):
        return RemoteFailure("timeout")
    return RemoteFailure("internal")


def run_remote_operation(
    operation: Callable[[], _T],
    timeout: float,
    *,
    cleanup_abandoned: Optional[Callable[[_T], None]] = None,
) -> RemoteOutcome[_T]:
    """Run blocking DNS/connect/header/body work behind a capped hard deadline.

    The semaphore is released only when the underlying operation really exits.
    A timed-out operation therefore cannot create an unbounded abandoned-thread
    pool. Raw exceptions are reduced to opaque metadata in the worker and are
    never raised or retained by the caller.
    """

    slots = _REMOTE_OPERATION_SLOTS
    if not slots.acquire(blocking=False):
        return RemoteOutcome(failure=RemoteFailure("capacity"))

    completed = threading.Event()
    state_lock = threading.Lock()
    values: List[_T] = []
    failures: List[RemoteFailure] = []
    abandoned = False

    def _run() -> None:
        nonlocal abandoned
        value: Optional[_T] = None
        try:
            try:
                value = operation()
            except BaseException as error:
                failure = _opaque_failure(error)
                with state_lock:
                    failures.append(failure)
            else:
                should_cleanup = False
                with state_lock:
                    if abandoned:
                        should_cleanup = True
                    else:
                        values.append(value)
                if should_cleanup and cleanup_abandoned is not None:
                    try:
                        cleanup_abandoned(value)
                    except Exception:
                        pass
        finally:
            slots.release()
            completed.set()

    worker = threading.Thread(
        target=_run,
        daemon=True,
        name="MCP-remote-operation",
    )
    try:
        worker.start()
    except Exception:
        slots.release()
        return RemoteOutcome(failure=RemoteFailure("capacity"))

    if not completed.wait(timeout):
        value_to_clean: Optional[_T] = None
        with state_lock:
            abandoned = True
            if values:
                value_to_clean = values.pop()
        if value_to_clean is not None and cleanup_abandoned is not None:
            try:
                cleanup_abandoned(value_to_clean)
            except Exception:
                pass
        return RemoteOutcome(failure=RemoteFailure("timeout"))

    with state_lock:
        if failures:
            return RemoteOutcome(failure=failures[0])
        if values:
            return RemoteOutcome(value=values[0])
    return RemoteOutcome(failure=RemoteFailure("internal"))
