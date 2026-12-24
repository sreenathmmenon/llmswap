"""Official MCP Streamable HTTP connector wrapped in LLMSwap Zero-Trust ExecutionGuard."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable, Dict, Optional

import httpx

from ..execution import ExecutionLimits, ToolInvocation
from ..security import DataPolicy, validate_remote_url
from .guard import GuardedMCPSession, guard_mcp_session


@asynccontextmanager
async def connect_streamable_http(
    url: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    allow_private_network: bool = False,
    timeout: float = 30.0,
    server_name: str = "remote",
    policy: Optional[Any] = None,
    data_policy: Optional[DataPolicy | str] = None,
    limits: Optional[ExecutionLimits] = None,
    approval_handler: Optional[Callable[[ToolInvocation], Any]] = None,
    frame_untrusted_output: bool = True,
    allow_auto_approve_mutating: bool = False,
) -> AsyncIterator[GuardedMCPSession]:
    """Open an official MCP Streamable HTTP session behind SSRF validation and ExecutionGuard.

    Requires ``pip install llmswap[mcp]``.
    """
    validated_url = validate_remote_url(
        url, allow_private_network=allow_private_network, resolve_host=True
    )
    try:
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client
    except ImportError as error:
        raise RuntimeError(
            "Streamable HTTP MCP support requires the official mcp SDK: "
            "pip install llmswap[mcp]"
        ) from error

    # Harden the underlying httpx client: no redirects across trust boundaries,
    # no implicit proxy environment hijacking.
    async with httpx.AsyncClient(
        headers=headers or {},
        timeout=httpx.Timeout(timeout),
        follow_redirects=False,
        trust_env=False,
    ) as http_client:
        async with streamable_http_client(validated_url, http_client=http_client) as (
            read_stream,
            write_stream,
            _get_session_id,
        ):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                guarded = guard_mcp_session(
                    session,
                    server_name=server_name,
                    policy=policy,
                    data_policy=data_policy,
                    limits=limits,
                    approval_handler=approval_handler,
                    frame_untrusted_output=frame_untrusted_output,
                    allow_auto_approve_mutating=allow_auto_approve_mutating,
                )
                yield guarded
