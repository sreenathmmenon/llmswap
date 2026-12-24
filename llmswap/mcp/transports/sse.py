"""
SSE (Server-Sent Events) Transport

For remote MCP servers with real-time streaming.
Best for: Real-time updates, remote servers, webhooks.
"""

import json
import logging
import math
import queue
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

from ...provider_platform.transport import join_endpoint_path
from ...security import open_validated_url, validate_remote_url
from ..exceptions import (
    MCPAuthenticationError,
    MCPConnectionError,
    MCPTimeoutError,
    MCPTransportError,
)
from ._remote_deadline import RemoteFailure, run_remote_operation
from .base import BaseTransport

logger = logging.getLogger(__name__)


class SSETransport(BaseTransport):
    """
    SSE (Server-Sent Events) transport for remote MCP servers

    Uses HTTP GET for receiving events and POST for sending messages.
    Supports auto-reconnection with Last-Event-ID.
    """

    DEFAULT_MAX_EVENT_BYTES = 1024 * 1024
    DEFAULT_MAX_QUEUE_MESSAGES = 256
    DEFAULT_MAX_QUEUE_BYTES = 4 * 1024 * 1024

    def __init__(
        self,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 30.0,
        reconnect_interval: float = 5.0,
        allow_private_network: bool = False,
        max_event_bytes: int = DEFAULT_MAX_EVENT_BYTES,
        max_queue_messages: int = DEFAULT_MAX_QUEUE_MESSAGES,
        max_queue_bytes: int = DEFAULT_MAX_QUEUE_BYTES,
    ):
        """
        Initialize SSE transport

        Args:
            url: Base URL of MCP server (e.g., http://api.example.com/mcp)
            headers: Optional HTTP headers (e.g., Authorization)
            timeout: Default timeout for operations
            reconnect_interval: Time to wait before reconnecting
        """
        super().__init__(timeout)
        self.url = validate_remote_url(url, allow_private_network).rstrip("/")
        self.headers = headers or {}
        if (
            isinstance(reconnect_interval, bool)
            or not isinstance(reconnect_interval, (int, float))
            or not math.isfinite(reconnect_interval)
            or reconnect_interval <= 0
        ):
            raise ValueError("reconnect_interval must be a positive finite number")
        self.reconnect_interval = float(reconnect_interval)
        self.allow_private_network = allow_private_network
        if (
            isinstance(max_event_bytes, bool)
            or not isinstance(max_event_bytes, int)
            or max_event_bytes < 1
        ):
            raise ValueError("max_event_bytes must be a positive integer")
        if (
            isinstance(max_queue_messages, bool)
            or not isinstance(max_queue_messages, int)
            or max_queue_messages < 1
        ):
            raise ValueError("max_queue_messages must be a positive integer")
        if (
            isinstance(max_queue_bytes, bool)
            or not isinstance(max_queue_bytes, int)
            or max_queue_bytes < 1
        ):
            raise ValueError("max_queue_bytes must be a positive integer")
        self.max_event_bytes = max_event_bytes
        self.max_queue_messages = max_queue_messages
        self.max_queue_bytes = max_queue_bytes

        self._sse_thread: Optional[threading.Thread] = None
        self._message_queue: queue.Queue = queue.Queue(maxsize=max_queue_messages)
        self._running = False
        self._failure: Optional[Exception] = None
        self._active_response = None
        self._last_event_id: Optional[str] = None
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._stream_established = False
        self._queue_bytes_lock = threading.Lock()
        self._queued_bytes = 0

    def connect(self) -> None:
        """Establish SSE connection to MCP server"""
        start_failure: Optional[Exception] = None
        with self._lock:
            if self._connected:
                raise MCPConnectionError("Already connected")

            # Start SSE listener thread
            self._failure = None
            self._drain_queue()
            self._stop_event.clear()
            self._ready_event.clear()
            self._stream_established = False
            self._running = True
            self._connected = True
            self._sse_thread = threading.Thread(
                target=self._sse_listener_loop, daemon=True, name="MCP-SSE-listener"
            )
            try:
                self._sse_thread.start()
            except Exception:
                self._running = False
                self._connected = False
                self._stop_event.set()
                start_failure = MCPConnectionError("Failed to start MCP SSE listener")
        if start_failure is not None:
            raise start_failure from None
        if not self._ready_event.wait(self.timeout):
            self.close()
            raise MCPTimeoutError("Timed out establishing MCP SSE stream")
        if self._failure is not None and not self._stream_established:
            failure = self._failure
            self.close()
            raise failure
        logger.info("Connected to MCP server via SSE")

    def send_message(
        self, message: Dict[str, Any], timeout: Optional[float] = None
    ) -> None:
        """Send message to MCP server via HTTP POST"""
        if not self._connected:
            raise MCPTransportError("Not connected")

        operation_timeout = self._operation_timeout(timeout)
        deadline = time.monotonic() + operation_timeout
        try:
            data = self._serialize_message(message, self.max_event_bytes)
        except MCPTransportError as error:
            self._fail(error)
            raise
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            timeout_failure = MCPTimeoutError("MCP SSE send deadline exceeded")
            self._fail(timeout_failure)
            raise timeout_failure from None

        def _send() -> int:
            request = urllib.request.Request(
                url=join_endpoint_path(self.url, "/messages"),
                data=data,
                headers={**self.headers, "Content-Type": "application/json"},
                method="POST",
            )

            with open_validated_url(
                request,
                timeout=remaining,
                allow_private_network=self.allow_private_network,
            ) as response:
                return self._status_code(response.status)

        outcome = run_remote_operation(_send, remaining)
        if outcome.failure is not None:
            failure = self._failure_error(
                outcome.failure, "MCP SSE send deadline exceeded"
            )
            self._fail(failure)
            raise failure from None
        if outcome.value != 200:
            failure = self._status_error(outcome.value)
            self._fail(failure)
            raise failure from None
        if time.monotonic() > deadline:
            failure = MCPTimeoutError("MCP SSE send deadline exceeded")
            self._fail(failure)
            raise failure from None

        logger.debug("Sent message via SSE")

    def receive_message(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Receive message from SSE stream"""
        timeout = timeout if timeout is not None else self.timeout
        if self._failure is not None:
            raise self._failure

        try:
            message, message_bytes = self._message_queue.get(timeout=timeout)
            with self._queue_bytes_lock:
                self._queued_bytes = max(0, self._queued_bytes - message_bytes)

            # Check if it's an error from listener thread
            if isinstance(message, Exception):
                raise message

            message_kind = "notification" if "method" in message else "response"
            logger.debug("Received MCP SSE %s", message_kind)

            return message

        except queue.Empty:
            raise MCPTimeoutError(
                f"Timeout waiting for SSE message ({timeout}s)", retry_after=timeout
            )

    def close(self) -> None:
        """Close SSE connection"""
        with self._lock:
            self._running = False
            self._connected = False
            self._stop_event.set()
            self._ready_event.set()
            response = self._active_response
        self._drain_queue()

        if response is not None:
            try:
                response.close()
            except Exception:
                pass

        if (
            self._sse_thread
            and self._sse_thread is not threading.current_thread()
            and self._sse_thread.is_alive()
        ):
            self._sse_thread.join(timeout=2.0)
        self._drain_queue()

        logger.info("Closed SSE connection")

    def is_healthy(self) -> bool:
        """Check if SSE transport is healthy"""
        return (
            self._connected
            and self._running
            and self._sse_thread is not None
            and self._sse_thread.is_alive()
        )

    def _sse_listener_loop(self) -> None:
        """Background thread that listens to SSE stream"""
        while self._running:
            try:
                self._connect_and_listen()
            except urllib.error.HTTPError as error:
                if error.code in {401, 403}:
                    self._fail(MCPAuthenticationError("Authentication failed"))
                    break
                if 400 <= error.code < 500:
                    self._fail(
                        MCPConnectionError(
                            f"SSE connection rejected with HTTP {error.code}"
                        )
                    )
                    break
                if not self._running:
                    break
                logger.error("SSE listener disconnected (HTTPError)")
            except (MCPAuthenticationError, MCPConnectionError) as error:
                if not self._stream_established:
                    self._fail(error)
                    break
                if not self._running:
                    break
                logger.error("SSE listener disconnected")
            except MCPTimeoutError as error:
                if not self._stream_established:
                    self._fail(error)
                    break
                if not self._running:
                    break
                logger.error("SSE listener deadline exceeded")
            except Exception as e:
                if not self._running or self._failure is not None:
                    break
                logger.error("SSE listener disconnected (%s)", type(e).__name__)

            if not self._running or self._failure is not None:
                break
            logger.info("Reconnecting SSE stream after backoff")
            if self._stop_event.wait(self.reconnect_interval):
                break

    def _connect_and_listen(self) -> None:
        """Connect to SSE endpoint and listen for events"""
        # Prepare request headers
        headers = {
            **self.headers,
            "Accept": "text/event-stream",
            "Cache-Control": "no-cache",
        }

        # Include Last-Event-ID for reconnection
        if self._last_event_id:
            headers["Last-Event-ID"] = self._last_event_id

        # Create request
        request = urllib.request.Request(
            url=join_endpoint_path(self.url, "/events"), headers=headers
        )

        outcome = run_remote_operation(
            lambda: open_validated_url(
                request,
                timeout=self.timeout,
                allow_private_network=self.allow_private_network,
            ),
            self.timeout,
            cleanup_abandoned=lambda abandoned: abandoned.close(),
        )
        if outcome.failure is not None:
            failure = self._failure_error(
                outcome.failure, "MCP SSE connection deadline exceeded"
            )
            raise failure from None
        response = outcome.value
        if response is None:
            raise MCPConnectionError("MCP SSE connection failed") from None
        with self._lock:
            self._active_response = response
        try:
            status = self._status_code(response.status)
            if status != 200:
                raise self._status_error(status) from None

            self._stream_established = True
            self._ready_event.set()

            logger.info("SSE connection established")

            # Read event stream using bytearray to avoid O(N^2) bytes concatenation
            buffer = bytearray()
            for chunk in iter(lambda: response.read(4096), b""):
                if not self._running:
                    break

                buffer.extend(chunk)

                # Process complete events (separated by double newline)
                while True:
                    boundary = re.search(rb"\r?\n\r?\n", buffer)
                    if boundary is None:
                        break
                    event_data = bytes(buffer[: boundary.start()])
                    del buffer[: boundary.end()]
                    if len(event_data) > self.max_event_bytes:
                        self._fail(
                            MCPTransportError(
                                "MCP SSE event exceeded the framing limit"
                            )
                        )
                        return
                    try:
                        decoded_event = event_data.decode("utf-8")
                    except UnicodeDecodeError:
                        self._fail(
                            MCPTransportError("MCP SSE event was not valid UTF-8")
                        )
                        return
                    self._process_sse_event(decoded_event, len(event_data))
                    if self._failure is not None:
                        return

                if len(buffer) > self.max_event_bytes:
                    self._fail(
                        MCPTransportError("MCP SSE event exceeded the framing limit")
                    )
                    return
        finally:
            with self._lock:
                if self._active_response is response:
                    self._active_response = None
            try:
                response.close()
            except Exception:
                pass

    def _process_sse_event(self, event_data: str, event_bytes: int) -> None:
        """Process SSE event"""
        event_id = None
        data_lines = []

        # Parse event fields
        for line in event_data.split("\n"):
            if line.startswith("id:"):
                event_id = line[3:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())

        # Store event ID for reconnection only if strictly printable ASCII <= 256 bytes
        if (
            event_id
            and len(event_id) <= 256
            and all(32 <= ord(ch) < 127 for ch in event_id)
        ):
            self._last_event_id = event_id

        # Parse data as JSON
        if data_lines:
            try:
                data = "\n".join(data_lines)
                message = json.loads(data)
                if not isinstance(message, dict):
                    raise ValueError("MCP SSE message was not an object")
                self._enqueue(message, event_bytes)
            except (json.JSONDecodeError, RecursionError) as e:
                logger.error("Rejected malformed MCP SSE event (%s)", type(e).__name__)
                self._fail(
                    MCPTransportError(f"Invalid MCP SSE message ({type(e).__name__})")
                )
            except ValueError as error:
                self._fail(
                    MCPTransportError(
                        f"Invalid MCP SSE message ({type(error).__name__})"
                    )
                )

    def _enqueue(self, message: Any, message_bytes: int) -> None:
        overflow = False
        with self._queue_bytes_lock:
            if self._queued_bytes + message_bytes > self.max_queue_bytes:
                overflow = True
            else:
                try:
                    self._message_queue.put_nowait((message, message_bytes))
                    self._queued_bytes += message_bytes
                    return
                except queue.Full:
                    overflow = True
        if overflow:
            self._fail(MCPTransportError("MCP SSE message queue exceeded its limit"))

    def _fail(self, error: Exception) -> None:
        """Terminally fail an over-limit or desynchronized SSE connection."""
        with self._lock:
            if self._failure is not None:
                return
            self._failure = error
            self._running = False
            self._connected = False
            self._stop_event.set()
            self._ready_event.set()
            response = self._active_response
        self._drain_queue()
        try:
            self._message_queue.put_nowait((error, 0))
        except queue.Full:
            pass
        if response is not None:
            try:
                response.close()
            except Exception:
                pass

    def _drain_queue(self) -> None:
        with self._queue_bytes_lock:
            try:
                while True:
                    self._message_queue.get_nowait()
            except queue.Empty:
                pass
            self._queued_bytes = 0

    @staticmethod
    def _status_code(value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            return 0
        return value if 100 <= value <= 599 else 0

    @staticmethod
    def _status_error(status: Optional[int]) -> Exception:
        if status in {401, 403}:
            return MCPAuthenticationError("MCP server authentication failed")
        return MCPConnectionError(
            f"MCP SSE request failed with status {status or 'unknown'}"
        )

    @classmethod
    def _failure_error(cls, failure: RemoteFailure, timeout_message: str) -> Exception:
        if failure.kind == "timeout":
            return MCPTimeoutError(timeout_message)
        if failure.kind == "capacity":
            return MCPTransportError(
                "MCP remote operation capacity exhausted", retry_after=0.05
            )
        if failure.kind == "http_status":
            error = cls._status_error(failure.status)
            if failure.status == 429:
                return MCPTransportError(
                    "MCP SSE request was rate limited",
                    retry_after=failure.retry_after,
                )
            return error
        return MCPConnectionError("MCP SSE connection failed")
