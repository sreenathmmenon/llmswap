"""
HTTP Transport

For remote MCP servers using HTTP requests.
Best for: Enterprise scale, load balancing, cloud deployment.
"""

import json
import logging
import math
import queue
import threading
import time
import urllib.request
from typing import Any, Dict, Optional, Tuple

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


class HTTPTransport(BaseTransport):
    """
    HTTP transport for remote MCP servers

    Uses request-response HTTP pattern with connection pooling and retry logic.
    Best for enterprise-grade deployments with load balancing.
    """

    DEFAULT_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
    RETRYABLE_METHODS = frozenset({"tools/list", "resources/list", "prompts/list"})

    def __init__(
        self,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 30.0,
        max_retries: int = 1,
        retry_backoff: float = 1.0,
        allow_private_network: bool = False,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    ):
        """
        Initialize HTTP transport

        Args:
            url: Base URL of MCP server (e.g., https://api.example.com/mcp)
            headers: Optional HTTP headers (e.g., Authorization)
            timeout: Default timeout for operations
            max_retries: Maximum retry attempts on failure
            retry_backoff: Base backoff time for retries (exponential)
        """
        super().__init__(timeout)
        self.url = validate_remote_url(url, allow_private_network).rstrip("/")
        self.headers = headers or {}
        if (
            isinstance(max_retries, bool)
            or not isinstance(max_retries, int)
            or max_retries < 1
        ):
            raise ValueError("max_retries must be a positive integer")
        if (
            isinstance(retry_backoff, bool)
            or not isinstance(retry_backoff, (int, float))
            or not math.isfinite(retry_backoff)
            or retry_backoff < 0
        ):
            raise ValueError("retry_backoff must be a non-negative finite number")
        self.max_retries = max_retries
        self.retry_backoff = float(retry_backoff)
        self.allow_private_network = allow_private_network
        if (
            isinstance(max_response_bytes, bool)
            or not isinstance(max_response_bytes, int)
            or max_response_bytes < 1
        ):
            raise ValueError("max_response_bytes must be a positive integer")
        self.max_response_bytes = max_response_bytes

        # Pending requests for async pattern (optional)
        self._pending_requests: Dict[str, queue.Queue] = {}
        self._lock = threading.Lock()

    def connect(self) -> None:
        """Test connection to MCP server"""

        def _health_check() -> int:
            request = urllib.request.Request(
                url=join_endpoint_path(self.url, "/health"),
                headers={**self.headers},
                method="GET",
            )
            with open_validated_url(
                request,
                timeout=self.timeout,
                allow_private_network=self.allow_private_network,
            ) as response:
                return self._status_code(response.status)

        outcome = run_remote_operation(_health_check, self.timeout)
        if outcome.failure is not None:
            failure = self._failure_error(
                outcome.failure,
                timeout_message="MCP HTTP connection deadline exceeded",
                connecting=True,
            )
            raise failure from None
        if outcome.value != 200:
            failure = MCPConnectionError(
                f"MCP HTTP health check failed with status {outcome.value}"
            )
            raise failure from None

        self._connected = True
        logger.info("Connected to MCP server via HTTP")

    def send_message(
        self, message: Dict[str, Any], timeout: Optional[float] = None
    ) -> None:
        """
        Send message to MCP server via HTTP POST

        Note: For request-response pattern, use send_and_receive() instead.
        This method is for fire-and-forget notifications.
        """
        if not self._connected:
            raise MCPTransportError("Not connected")

        self._send_http_request(message, timeout)

    def receive_message(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """
        Receive message from MCP server

        Note: HTTP transport uses request-response pattern.
        This method is typically not used directly.
        Use send_and_receive() for synchronous request-response.
        """
        raise MCPTransportError(
            "HTTP transport uses request-response pattern. "
            "Use send_and_receive() method instead."
        )

    def send_and_receive(
        self, message: Dict[str, Any], timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Send request and wait for response (synchronous)

        Args:
            message: JSON-RPC request
            timeout: Timeout in seconds

        Returns:
            JSON-RPC response
        """
        if not self._connected:
            raise MCPTransportError("Not connected")

        timeout = self._operation_timeout(timeout)
        deadline = time.monotonic() + timeout

        # State-changing JSON-RPC methods are never replayed automatically.
        # Explicitly configured retries apply only to bounded discovery reads.
        method = message.get("method")
        max_attempts = self.max_retries if method in self.RETRYABLE_METHODS else 1
        terminal_failure: Optional[Exception] = None
        for attempt in range(max_attempts):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise MCPTimeoutError("MCP HTTP response deadline exceeded")
            try:
                response_data = self._send_http_request(message, remaining)
            except MCPTimeoutError:
                self.close()
                raise
            except MCPAuthenticationError:
                raise
            except MCPConnectionError:
                if not self._connected:
                    raise
                if attempt >= max_attempts - 1:
                    terminal_failure = MCPConnectionError(
                        f"MCP HTTP connection failed after {max_attempts} attempts"
                    )
                    break
                backoff_time = self.retry_backoff * (2**attempt)
                remaining = deadline - time.monotonic()
                if remaining <= backoff_time:
                    self.close()
                    raise MCPTimeoutError(
                        "MCP HTTP response deadline exceeded"
                    ) from None
                logger.warning(
                    "MCP HTTP discovery request failed; retrying attempt %s/%s",
                    attempt + 1,
                    max_attempts,
                )
                if threading.Event().wait(backoff_time):
                    raise MCPTimeoutError("MCP HTTP response deadline exceeded")
            except MCPTransportError:
                if not self._connected:
                    raise
                if attempt < max_attempts - 1:
                    # Exponential backoff
                    backoff_time = self.retry_backoff * (2**attempt)
                    remaining = deadline - time.monotonic()
                    if remaining <= backoff_time:
                        self.close()
                        raise MCPTimeoutError(
                            "MCP HTTP response deadline exceeded"
                        ) from None
                    logger.warning(
                        "MCP HTTP discovery request failed; retrying attempt %s/%s",
                        attempt + 1,
                        max_attempts,
                    )
                    threading.Event().wait(backoff_time)
                else:
                    terminal_failure = MCPTransportError(
                        f"MCP HTTP request failed after {max_attempts} attempts"
                    )
                    break
            else:
                parse_failure = None
                try:
                    response = json.loads(response_data)
                except (json.JSONDecodeError, RecursionError) as error:
                    self.close()
                    parse_failure = MCPTransportError(
                        f"Invalid MCP HTTP JSON response ({type(error).__name__})"
                    )
                if parse_failure is not None:
                    raise parse_failure from None
                if not isinstance(response, dict):
                    self.close()
                    raise MCPTransportError(
                        "Invalid MCP HTTP JSON response (non-object)"
                    )
                if time.monotonic() > deadline:
                    self.close()
                    raise MCPTimeoutError("MCP HTTP response deadline exceeded")
                return response

        if terminal_failure is not None:
            raise terminal_failure from None
        raise MCPTransportError("MCP HTTP request did not run")

    def close(self) -> None:
        """Close HTTP connection"""
        self._connected = False
        logger.info("Closed HTTP connection")

    def is_healthy(self) -> bool:
        """Check if HTTP transport is healthy"""
        if not self._connected:
            return False

        def _health_check() -> int:
            request = urllib.request.Request(
                url=join_endpoint_path(self.url, "/health"),
                headers={**self.headers},
                method="GET",
            )
            with open_validated_url(
                request,
                timeout=5.0,
                allow_private_network=self.allow_private_network,
            ) as response:
                return self._status_code(response.status)

        outcome = run_remote_operation(_health_check, min(5.0, self.timeout))
        return outcome.failure is None and outcome.value == 200

    def _send_http_request(
        self, message: Dict[str, Any], timeout: Optional[float] = None
    ) -> str:
        """
        Send HTTP request and return response body

        Args:
            message: JSON-RPC message
            timeout: Timeout in seconds

        Returns:
            Response body as string
        """
        operation_timeout = self._operation_timeout(timeout)
        deadline = time.monotonic() + operation_timeout

        try:
            data = self._serialize_message(message, self.max_response_bytes)
        except MCPTransportError:
            self.close()
            raise
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            self.close()
            raise MCPTimeoutError("MCP HTTP response deadline exceeded")

        def _request() -> Tuple[int, bytes, Optional[str]]:
            request = urllib.request.Request(
                url=join_endpoint_path(self.url, "/rpc"),
                data=data,
                headers={
                    **self.headers,
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                method="POST",
            )
            with open_validated_url(
                request,
                timeout=remaining,
                allow_private_network=self.allow_private_network,
            ) as response:
                status = self._status_code(response.status)
                if status != 200:
                    return status, b"", None
                content_length = response.headers.get("content-length")
                if content_length is not None:
                    try:
                        declared_length = int(content_length)
                    except ValueError:
                        return status, b"", "invalid_content_length"
                    if declared_length > self.max_response_bytes:
                        return status, b"", "body_limit"

                read_timeout = deadline - time.monotonic()
                if read_timeout <= 0:
                    return status, b"", "timeout"
                try:
                    response.fp.raw._sock.settimeout(read_timeout)
                except (AttributeError, OSError):
                    pass
                response_bytes = response.read(self.max_response_bytes + 1)
                if len(response_bytes) > self.max_response_bytes:
                    return status, b"", "body_limit"
                if time.monotonic() > deadline:
                    return status, b"", "timeout"
                return status, response_bytes, None

        outcome = run_remote_operation(_request, remaining)
        if outcome.failure is not None:
            failure = self._failure_error(
                outcome.failure,
                timeout_message="MCP HTTP response deadline exceeded",
                connecting=False,
            )
            if isinstance(failure, MCPTimeoutError):
                self.close()
            raise failure from None

        status, response_bytes, problem = outcome.value or (0, b"", "internal")
        if status != 200:
            failure = self._status_error(status, connecting=False)
            raise failure from None
        if problem is not None:
            self.close()
            if problem == "timeout":
                raise MCPTimeoutError("MCP HTTP response deadline exceeded") from None
            if problem == "invalid_content_length":
                raise MCPTransportError(
                    "MCP HTTP response had an invalid content length"
                ) from None
            if problem == "body_limit":
                raise MCPTransportError(
                    "MCP HTTP response exceeded the body limit"
                ) from None
            raise MCPTransportError("MCP HTTP request failed") from None

        decode_failure = False
        try:
            response_data = response_bytes.decode("utf-8")
        except UnicodeDecodeError:
            decode_failure = True
        if decode_failure:
            self.close()
            raise MCPTransportError("MCP HTTP response was not valid UTF-8") from None

        logger.debug("MCP HTTP request completed")
        return response_data

    @staticmethod
    def _status_code(value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            return 0
        return value if 100 <= value <= 599 else 0

    @staticmethod
    def _status_error(status: Optional[int], *, connecting: bool) -> Exception:
        if status in {401, 403}:
            return MCPAuthenticationError("MCP server authentication failed")
        if status == 429:
            return MCPTransportError("MCP HTTP request was rate limited")
        if connecting:
            return MCPConnectionError(
                f"MCP HTTP connection failed with status {status or 'unknown'}"
            )
        return MCPTransportError(
            f"MCP HTTP request failed with status {status or 'unknown'}"
        )

    @classmethod
    def _failure_error(
        cls,
        failure: RemoteFailure,
        *,
        timeout_message: str,
        connecting: bool,
    ) -> Exception:
        if failure.kind == "timeout":
            return MCPTimeoutError(timeout_message)
        if failure.kind == "capacity":
            return MCPTransportError(
                "MCP remote operation capacity exhausted", retry_after=0.05
            )
        if failure.kind == "http_status":
            error = cls._status_error(failure.status, connecting=connecting)
            if failure.status == 429 and isinstance(error, MCPTransportError):
                error.retry_after = failure.retry_after
            return error
        if connecting or failure.kind == "network":
            return MCPConnectionError("MCP HTTP connection failed")
        return MCPTransportError("MCP HTTP request failed")
