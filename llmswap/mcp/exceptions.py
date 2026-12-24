"""
MCP-specific exceptions

Production-grade error handling with clear messages and recovery guidance.
"""

from datetime import datetime, timezone
from typing import Any, Dict, Optional


class MCPError(Exception):
    """Base exception for all MCP errors"""

    def __init__(
        self,
        message: str,
        error_code: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        retry_after: Optional[float] = None,
    ):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.details = details or {}
        self.retry_after = retry_after
        self.timestamp = datetime.now(timezone.utc)

    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to dict for logging/monitoring"""
        return {
            "error_type": self.__class__.__name__,
            "error_code": self.error_code,
            "message": self.message,
            "details": self.details,
            "timestamp": self.timestamp.isoformat(),
            "retry_after": self.retry_after,
        }


class MCPConnectionError(MCPError):
    """Connection to MCP server failed"""


class MCPTimeoutError(MCPError):
    """MCP operation timed out"""


class MCPAuthenticationError(MCPError):
    """MCP server authentication failed"""


class MCPTransportError(MCPError):
    """MCP transport layer error"""


class MCPServerError(MCPError):
    """MCP server returned an error"""


class MCPToolExecutionError(MCPError):
    """MCP tool execution failed"""

    def __init__(self, tool_name: str, message: str, tool_error: Optional[Dict] = None):
        super().__init__(
            message=f"Tool '{tool_name}' execution failed: {message}",
            error_code="TOOL_EXECUTION_FAILED",
            details={"tool_name": tool_name, "tool_error": tool_error},
        )


class MCPPermissionError(MCPError):
    """A tool call was not explicitly approved by the application or user."""

    def __init__(self, tool_name: str):
        super().__init__(
            message=f"Tool '{tool_name}' requires explicit approval before execution",
            error_code="TOOL_APPROVAL_REQUIRED",
            details={"tool_name": tool_name},
        )


class MCPToolDeniedError(MCPPermissionError):
    """A deterministic execution policy denied a tool call."""

    def __init__(self, tool_name: str, reason_code: str = "policy_denied"):
        MCPError.__init__(
            self,
            message=f"Tool '{tool_name}' was denied by execution policy",
            error_code="TOOL_POLICY_DENIED",
            details={"tool_name": tool_name, "reason_code": reason_code},
        )


class MCPToolSchemaError(MCPError):
    """A tool definition or invocation failed local schema validation."""

    def __init__(self, tool_name: str, reason_code: str = "invalid_arguments"):
        super().__init__(
            message=f"Arguments for MCP tool '{tool_name}' failed validation",
            error_code="TOOL_SCHEMA_INVALID",
            details={"tool_name": tool_name, "reason_code": reason_code},
        )


class MCPToolResultSchemaError(MCPError):
    """A structured MCP result did not satisfy the declared output schema."""

    def __init__(self, tool_name: str, reason_code: str = "invalid_result"):
        super().__init__(
            message=f"Structured result for MCP tool '{tool_name}' failed validation",
            error_code="TOOL_RESULT_SCHEMA_INVALID",
            details={"tool_name": tool_name, "reason_code": reason_code},
        )


class MCPExecutionLimitError(MCPError):
    """A local execution size, time, call, or round limit was exceeded."""

    def __init__(self, tool_name: str, reason_code: str):
        super().__init__(
            message=f"Execution limit reached for MCP tool '{tool_name}'",
            error_code="TOOL_EXECUTION_LIMIT",
            details={"tool_name": tool_name, "reason_code": reason_code},
        )


class MCPProtocolError(MCPError):
    """MCP protocol violation"""
