"""
MCP Client

Main client for connecting to and interacting with MCP servers.
"""

import json
import logging
import math
import threading
import time
from collections.abc import Mapping
from typing import Any, Dict, List, Optional

from .._version import __version__ as _LLMSWAP_VERSION
from .exceptions import (
    MCPConnectionError,
    MCPError,
    MCPProtocolError,
    MCPTimeoutError,
    MCPTransportError,
)
from .protocol import JSONRPCResponse, MCPProtocol
from .transports import BaseTransport, StdioTransport

logger = logging.getLogger(__name__)


class MCPClient:
    """
    MCP Client for connecting to Model Context Protocol servers

    Usage:
        # Create client
        client = MCPClient()

        # Connect to MCP server (stdio)
        client.connect_stdio(["python", "mcp_server.py"])

        # List available tools
        tools = client.list_tools()

        # Call a tool
        result = client.call_tool("calculator", {"expression": "2+2"})

        # Close connection
        client.close()
    """

    SUPPORTED_PROTOCOL_VERSIONS = frozenset(
        {"2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"}
    )
    MAX_TOOL_PAGES = 100
    MAX_DISCOVERED_TOOLS = 512
    MAX_DISCOVERED_RESOURCES = 512
    MAX_DISCOVERY_BYTES = 8 * 1024 * 1024
    MAX_DISCOVERED_TOOL_BYTES = 256 * 1024
    MAX_CURSOR_BYTES = 4 * 1024
    MAX_CURSOR_TOTAL_BYTES = 64 * 1024

    def __init__(
        self, client_name: str = "llmswap", client_version: str = _LLMSWAP_VERSION
    ):
        """
        Initialize MCP client

        Args:
            client_name: Name of this MCP client
            client_version: Version of this MCP client
        """
        self.client_name = client_name
        self.client_version = client_version
        self.transport: Optional[BaseTransport] = None
        self._initialized = False
        self._server_info: Optional[Dict[str, Any]] = None
        self._request_lock = threading.RLock()
        self._tools_change_generation = 0
        self._tools_stale = False

    def connect_stdio(
        self,
        command: List[str],
        cwd: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        timeout: float = 30.0,
        inherit_env: bool = False,
        max_message_bytes: int = StdioTransport.DEFAULT_MAX_MESSAGE_BYTES,
        max_queue_messages: int = StdioTransport.DEFAULT_MAX_QUEUE_MESSAGES,
        max_queue_bytes: int = StdioTransport.DEFAULT_MAX_QUEUE_BYTES,
        sandbox: Optional[Any] = None,
    ) -> None:
        """
        Connect to MCP server via stdio transport

        Args:
            command: Command to start MCP server
            cwd: Working directory for server
            env: Environment variables
            timeout: Connection timeout
        """
        from pathlib import Path

        candidate = StdioTransport(
            command=command,
            cwd=Path(cwd) if cwd else None,
            env=env,
            timeout=timeout,
            inherit_env=inherit_env,
            max_message_bytes=max_message_bytes,
            max_queue_messages=max_queue_messages,
            max_queue_bytes=max_queue_bytes,
            sandbox=sandbox,
        )

        with self._request_lock:
            if self.transport is not None:
                raise MCPConnectionError("MCP client is already connected")
            self.transport = candidate
            try:
                candidate.connect()
                self._initialize()
            except Exception:
                try:
                    candidate.close()
                finally:
                    self.transport = None
                    self._initialized = False
                    self._server_info = None
                raise

        logger.info("Connected to MCP server via stdio")

    def _initialize(self) -> None:
        """Initialize MCP session with server"""
        if not self.transport:
            raise MCPError("No transport connected")

        with self._request_lock:
            effective_timeout = self._validated_timeout(
                None, getattr(self.transport, "timeout", 30.0)
            )
            deadline = time.monotonic() + effective_timeout
            init_request = MCPProtocol.initialize(
                {"name": self.client_name, "version": self.client_version}
            )
            if init_request.id is None:
                raise MCPProtocolError("initialize request did not have an id")

            send_and_receive = getattr(self.transport, "send_and_receive", None)
            if callable(send_and_receive):
                response_data = send_and_receive(
                    init_request.to_dict(), timeout=self._remaining(deadline)
                )
                response = self._parse_response(response_data, init_request.id)
            else:
                self.transport.send_message(
                    init_request.to_dict(), timeout=self._remaining(deadline)
                )
                response = self._receive_response(
                    init_request.id, timeout=self._remaining(deadline)
                )

            if response.is_error():
                raise MCPConnectionError(
                    "MCP initialization failed",
                    details=self._sanitized_remote_error_details(response.error),
                )

            if not isinstance(response.result, dict):
                raise MCPProtocolError("Initialize response did not contain a result")
            negotiated_version = response.result.get("protocolVersion")
            if negotiated_version not in self.SUPPORTED_PROTOCOL_VERSIONS:
                raise MCPProtocolError(
                    "MCP server negotiated an unsupported protocol version"
                )

            # The MCP lifecycle requires this notification before normal
            # requests. Publish initialized state only after it was sent.
            initialized = MCPProtocol.initialized()
            self.transport.send_message(
                initialized.to_dict(), timeout=self._remaining(deadline)
            )
            self._server_info = response.result
            self._initialized = True

        logger.info("MCP session initialized")

    def list_tools(self, timeout: Optional[float] = None) -> List[Dict[str, Any]]:
        """
        List available tools from MCP server

        Returns:
            List of tool definitions
        """
        transport = self._ensure_initialized()
        effective_timeout = self._validated_timeout(
            timeout, getattr(transport, "timeout", 30.0)
        )
        deadline = time.monotonic() + effective_timeout
        tools: List[Dict[str, Any]] = []
        discovery_bytes = 0
        cursor: Optional[str] = None
        seen_cursors = set()
        cursor_bytes = 0
        with self._request_lock:
            generation_at_start = self._tools_change_generation
            for _page in range(self.MAX_TOOL_PAGES):
                request = MCPProtocol.list_tools(cursor)
                if request.id is None:
                    raise MCPProtocolError("tools/list request did not have an id")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.close()
                    raise MCPTimeoutError("MCP tools/list deadline exceeded")
                response = self._send_request(
                    request.to_dict(), request.id, timeout=remaining
                )

                if response.is_error():
                    raise MCPError(
                        "MCP tools/list request failed",
                        details=self._sanitized_remote_error_details(response.error),
                    )
                if not isinstance(response.result, dict):
                    raise MCPProtocolError(
                        "tools/list response did not contain an object"
                    )
                page_tools = response.result.get("tools", [])
                if not isinstance(page_tools, list):
                    self.close()
                    raise MCPProtocolError(
                        "tools/list response contained malformed tools"
                    )
                if len(tools) + len(page_tools) > self.MAX_DISCOVERED_TOOLS:
                    self.close()
                    raise MCPProtocolError("MCP tools/list exceeded the tool limit")

                next_cursor = response.result.get("nextCursor")
                encoded_cursor_bytes = 0
                if next_cursor is not None:
                    if not isinstance(next_cursor, str) or not next_cursor:
                        self.close()
                        raise MCPProtocolError(
                            "tools/list returned an invalid pagination cursor"
                        )
                    # Character precheck avoids allocating a UTF-8 encoding for
                    # a pathological native-transport cursor.
                    if len(next_cursor) > self.MAX_CURSOR_BYTES:
                        self.close()
                        raise MCPProtocolError(
                            "tools/list returned an oversized pagination cursor"
                        )
                    encoded_cursor_bytes = len(next_cursor.encode("utf-8"))
                    if encoded_cursor_bytes > self.MAX_CURSOR_BYTES:
                        self.close()
                        raise MCPProtocolError(
                            "tools/list returned an oversized pagination cursor"
                        )
                    if (
                        cursor_bytes + encoded_cursor_bytes
                        > self.MAX_CURSOR_TOTAL_BYTES
                    ):
                        self.close()
                        raise MCPProtocolError(
                            "tools/list exceeded the pagination cursor limit"
                        )
                    if next_cursor in seen_cursors:
                        self.close()
                        raise MCPProtocolError(
                            "tools/list repeated a pagination cursor"
                        )

                # Built-in transports cap each decoded response body before it
                # reaches this cumulative measurement boundary.
                try:
                    page_bytes = len(
                        json.dumps(
                            response.result,
                            ensure_ascii=False,
                            separators=(",", ":"),
                            allow_nan=False,
                        ).encode("utf-8")
                    )
                except (TypeError, ValueError, RecursionError):
                    self.close()
                    raise MCPProtocolError(
                        "tools/list response could not be safely measured"
                    ) from None
                if discovery_bytes + page_bytes > self.MAX_DISCOVERY_BYTES:
                    self.close()
                    raise MCPProtocolError(
                        "MCP tools/list exceeded the discovery byte limit"
                    )
                discovery_bytes += page_bytes
                for tool in page_tools:
                    if not isinstance(tool, dict):
                        self.close()
                        raise MCPProtocolError(
                            "tools/list response contained malformed tools"
                        )
                    try:
                        tool_bytes = len(
                            json.dumps(
                                tool,
                                ensure_ascii=False,
                                separators=(",", ":"),
                                allow_nan=False,
                            ).encode("utf-8")
                        )
                    except (TypeError, ValueError, RecursionError):
                        self.close()
                        raise MCPProtocolError(
                            "tools/list contained an unmeasurable tool"
                        ) from None
                    if tool_bytes > self.MAX_DISCOVERED_TOOL_BYTES:
                        self.close()
                        raise MCPProtocolError(
                            "MCP tools/list contained an oversized tool"
                        )
                    tools.append(tool)

                if next_cursor is None:
                    self._tools_stale = (
                        self._tools_change_generation != generation_at_start
                    )
                    break
                cursor_bytes += encoded_cursor_bytes
                seen_cursors.add(next_cursor)
                cursor = next_cursor
            else:
                self.close()
                raise MCPProtocolError("MCP tools/list exceeded the page limit")

        logger.info("Discovered %d tools from MCP server", len(tools))
        return tools

    def call_tool(
        self, tool_name: str, arguments: Dict[str, Any], timeout: Optional[float] = None
    ) -> Any:
        """
        Call a tool on the MCP server

        Args:
            tool_name: Name of tool to call
            arguments: Tool arguments
            timeout: Optional timeout override

        Returns:
            Tool result
        """
        request = MCPProtocol.call_tool(tool_name, arguments)
        if request.id is None:
            raise MCPProtocolError("tools/call request did not have an id")
        response = self._send_request(request.to_dict(), request.id, timeout=timeout)

        if response.is_error():
            raise MCPError(
                "MCP tool execution failed",
                details=self._sanitized_remote_error_details(response.error),
            )

        logger.info("MCP tool executed successfully")

        return response.result

    def list_resources(self) -> List[Dict[str, Any]]:
        """
        List available resources from MCP server

        Returns:
            List of resource definitions
        """
        request = MCPProtocol.list_resources()
        if request.id is None:
            raise MCPProtocolError("resources/list request did not have an id")
        response = self._send_request(request.to_dict(), request.id)

        if response.is_error():
            raise MCPError(
                "MCP resources/list request failed",
                details=self._sanitized_remote_error_details(response.error),
            )

        if not isinstance(response.result, dict):
            raise MCPProtocolError("resources/list response did not contain an object")
        resources = response.result.get("resources", [])
        if not isinstance(resources, list) or not all(
            isinstance(resource, dict) for resource in resources
        ):
            raise MCPProtocolError(
                "resources/list response contained malformed resources"
            )
        if len(resources) > self.MAX_DISCOVERED_RESOURCES:
            raise MCPProtocolError(
                f"resources/list exceeded maximum of {self.MAX_DISCOVERED_RESOURCES} resources"
            )
        encoded_size = len(
            json.dumps(resources, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        )
        if encoded_size > self.MAX_DISCOVERY_BYTES:
            raise MCPProtocolError("resources/list payload exceeded byte limit")
        return resources

    def close(self) -> None:
        """Close connection to MCP server"""
        with self._request_lock:
            transport = self.transport
            self.transport = None
            self._initialized = False
            self._server_info = None
        if transport:
            transport.close()
            logger.info("Closed MCP connection")

    def is_connected(self) -> bool:
        """Check if connected to MCP server"""
        return (
            self.transport is not None
            and self.transport.is_connected()
            and self._initialized
        )

    @property
    def tools_stale(self) -> bool:
        """Whether the server notified that its discovered tool list changed."""
        return self._tools_stale

    def _ensure_initialized(self) -> BaseTransport:
        """Ensure MCP session is initialized"""
        if not self._initialized:
            raise MCPError("MCP session not initialized. Call connect_* first.")

        if not self.transport:
            raise MCPError("No transport connected")
        return self.transport

    def _receive_response(
        self, request_id: str, timeout: Optional[float] = None
    ) -> JSONRPCResponse:
        """Wait for the response matching a request, skipping notifications."""
        transport = self.transport
        if not transport:
            raise MCPError("No transport connected")
        effective_timeout = self._validated_timeout(
            timeout, getattr(transport, "timeout", 30.0)
        )
        deadline = time.monotonic() + effective_timeout

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise MCPTimeoutError("MCP response deadline exceeded")
            try:
                message = transport.receive_message(timeout=remaining)
            except (MCPTimeoutError, MCPTransportError):
                self.close()
                raise
            if isinstance(message, dict) and "method" in message:
                # A synchronous peer cannot safely reply here: a server that
                # stops reading could block the reply past this deadline.
                if "id" in message:
                    self.close()
                    raise MCPProtocolError(
                        "MCP server-initiated requests are not supported"
                    )
                if message.get("method") == "notifications/tools/list_changed":
                    self._tools_change_generation += 1
                    self._tools_stale = True
                continue

            return self._parse_response(message, request_id)

    def _send_request(
        self,
        message: Dict[str, Any],
        request_id: str,
        timeout: Optional[float] = None,
    ) -> JSONRPCResponse:
        """Use a transport's native request/response operation when available."""
        with self._request_lock:
            transport = self._ensure_initialized()
            effective_timeout = self._validated_timeout(
                timeout, getattr(transport, "timeout", 30.0)
            )
            deadline = time.monotonic() + effective_timeout
            send_and_receive = getattr(transport, "send_and_receive", None)
            if callable(send_and_receive):
                try:
                    response_data = send_and_receive(
                        message, timeout=self._remaining(deadline)
                    )
                except (MCPTimeoutError, MCPTransportError):
                    self.close()
                    raise
                self._remaining(deadline)
                return self._parse_response(response_data, request_id)

            try:
                transport.send_message(message, timeout=self._remaining(deadline))
            except (MCPTimeoutError, MCPTransportError):
                self.close()
                raise
            return self._receive_response(request_id, timeout=self._remaining(deadline))

    @staticmethod
    def _validated_timeout(value: Optional[float], default: float) -> float:
        timeout = default if value is None else value
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a positive finite number")
        return float(timeout)

    @staticmethod
    def _sanitized_remote_error_details(error: Any) -> Dict[str, Any]:
        """Retain only the non-secret JSON-RPC numeric error code."""
        if not isinstance(error, dict):
            return {}
        code = error.get("code")
        if isinstance(code, int) and not isinstance(code, bool):
            return {"remote_code": code}
        return {}

    def _remaining(self, deadline: float) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            self.close()
            raise MCPTimeoutError("MCP operation deadline exceeded")
        return remaining

    def _parse_response(self, message: Any, request_id: str) -> JSONRPCResponse:
        """Validate a JSON-RPC response envelope without retaining remote data."""
        if not isinstance(message, dict):
            return self._reject_response("MCP transport returned a malformed response")
        if message.get("jsonrpc") != "2.0":
            return self._reject_response(
                "MCP response used an invalid JSON-RPC version"
            )
        if "id" not in message or not (
            type(message["id"]) is type(request_id) and message["id"] == request_id
        ):
            return self._reject_response(
                "MCP transport returned a mismatched response id"
            )
        if "method" in message:
            return self._reject_response("MCP response contained a method")

        has_result = "result" in message
        has_error = "error" in message
        if has_result == has_error:
            return self._reject_response(
                "MCP response must contain exactly one result or error"
            )

        if has_error:
            error = message["error"]
            if not isinstance(error, Mapping):
                return self._reject_response("MCP response contained an invalid error")
            code = error.get("code")
            remote_message = error.get("message")
            if (
                isinstance(code, bool)
                or not isinstance(code, int)
                or not isinstance(remote_message, str)
            ):
                return self._reject_response("MCP response contained an invalid error")
            return JSONRPCResponse(
                id=message["id"],
                error={"code": code, "message": "Remote MCP error"},
                jsonrpc="2.0",
            )

        return JSONRPCResponse(
            id=message["id"], result=message["result"], jsonrpc="2.0"
        )

    def _reject_response(self, message: str):
        self.close()
        raise MCPProtocolError(message)

    def __enter__(self):
        """Context manager entry"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.close()
        return False
