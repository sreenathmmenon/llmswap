"""
MCP (Model Context Protocol) Client Implementation

Bounded MCP client with a verified stdio transport and legacy HTTP/SSE support.

The stdio path is the production-validated v6 integration. The HTTP and SSE
transports implement the repository's legacy request/response protocol; they
are experimental compatibility surfaces, not MCP Streamable HTTP clients, and
must not be assumed compatible with every remote MCP server.

Usage:
    from llmswap.mcp import MCPClient

    # Local MCP server via stdio
    client = MCPClient()
    client.connect_stdio(["python", "mcp_server.py"])
    tools = client.list_tools()
    result = client.call_tool("my_tool", {"arg": "value"})

    # Remote MCP server via HTTP
    from llmswap.mcp.transports import HTTPTransport
    transport = HTTPTransport("https://api.example.com/mcp")
    # ... (See documentation for full examples)
"""

from .client import MCPClient
from .exceptions import (
    MCPAuthenticationError,
    MCPConnectionError,
    MCPError,
    MCPExecutionLimitError,
    MCPProtocolError,
    MCPServerError,
    MCPTimeoutError,
    MCPToolDeniedError,
    MCPToolExecutionError,
    MCPToolResultSchemaError,
    MCPToolSchemaError,
    MCPTransportError,
)
from .sandbox import PreparedSandbox, SandboxPolicy, prepare_sandbox

__all__ = [
    "GuardedMCPSession",
    "MCPAuthenticationError",
    "MCPClient",
    "MCPConnectionError",
    "MCPError",
    "MCPExecutionLimitError",
    "MCPProtocolError",
    "MCPServerError",
    "MCPTimeoutError",
    "MCPToolDeniedError",
    "MCPToolExecutionError",
    "MCPToolResultSchemaError",
    "MCPToolSchemaError",
    "MCPTransportError",
    "PreparedSandbox",
    "SandboxPolicy",
    "connect_streamable_http",
    "guard_mcp_session",
    "prepare_sandbox",
]


def __getattr__(name: str):
    if name in {"GuardedMCPSession", "guard_mcp_session"}:
        from . import guard

        return getattr(guard, name)
    if name == "connect_streamable_http":
        from .streamable_http import connect_streamable_http

        return connect_streamable_http
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


from .._version import __version__ as __version__
