"""
Base Transport Interface

Abstract base class for all MCP transports.
"""

import json
import math
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from ..exceptions import MCPTransportError


class BaseTransport(ABC):
    """Base class for MCP transports"""

    def __init__(self, timeout: float = 30.0):
        """
        Initialize transport

        Args:
            timeout: Default timeout for operations in seconds
        """
        self.timeout = timeout
        self._connected = False

    @abstractmethod
    def connect(self) -> None:
        """
        Establish connection to MCP server

        Raises:
            MCPConnectionError: If connection fails
        """

    @abstractmethod
    def send_message(
        self, message: Dict[str, Any], timeout: Optional[float] = None
    ) -> None:
        """
        Send message to MCP server

        Args:
            message: JSON-RPC message to send

        Raises:
            MCPTransportError: If send fails
        """

    @abstractmethod
    def receive_message(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """
        Receive message from MCP server

        Args:
            timeout: Timeout in seconds (None for default)

        Returns:
            Received JSON-RPC message

        Raises:
            MCPTimeoutError: If timeout exceeded
            MCPTransportError: If receive fails
        """

    @abstractmethod
    def close(self) -> None:
        """Close connection to MCP server"""

    @abstractmethod
    def is_healthy(self) -> bool:
        """
        Check if transport is healthy

        Returns:
            True if connection is healthy, False otherwise
        """

    def is_connected(self) -> bool:
        """Check if transport is connected"""
        return self._connected

    def _operation_timeout(self, timeout: Optional[float]) -> float:
        value = self.timeout if timeout is None else timeout
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError("timeout must be a positive finite number")
        return float(value)

    @staticmethod
    def _serialize_message(message: Dict[str, Any], max_bytes: int) -> bytes:
        try:
            data = json.dumps(
                message,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError, RecursionError) as error:
            raise MCPTransportError(
                f"MCP message serialization failed ({type(error).__name__})"
            ) from None
        if len(data) > max_bytes:
            raise MCPTransportError("MCP outbound message exceeded the size limit")
        return data

    def __enter__(self):
        """Context manager entry"""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.close()
        return False
