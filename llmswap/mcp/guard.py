"""3-line composable Zero-Trust middleware for official MCP Python SDK sessions.

Works seamlessly with ``mcp.ClientSession``, PydanticAI MCP toolsets, and
OpenAI Agents SDK MCP sessions:

    from llmswap.mcp import guard_mcp_session
    from llmswap import RuleBasedExecutionPolicy, DataPolicy

    guarded = guard_mcp_session(session, policy=RuleBasedExecutionPolicy(deny=("*:delete_*",)))
    tools = await guarded.list_tools()
    result = await guarded.call_tool("read_file", {"path": "README.md"})
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from ..execution import (
    ExecutionAction,
    ExecutionEvent,
    ExecutionGuard,
    ExecutionLimits,
    MCPToolDefinition,
    RequireApprovalPolicy,
    ToolInvocation,
)
from ..security import (
    DataPolicy,
    is_potentially_mutating_tool,
    wrap_untrusted_tool_output,
)
from ..telemetry import genai_span
from .exceptions import MCPPermissionError


def _extract_tool_fields(
    tool: Any,
) -> Tuple[str, str, Dict[str, Any], Optional[Dict[str, Any]], Dict[str, Any]]:
    """Normalize an official mcp.types.Tool object or raw dict into definition fields."""
    if isinstance(tool, Mapping):
        name = str(tool.get("name", ""))
        description = str(tool.get("description") or "")
        input_schema = dict(tool.get("inputSchema") or {"type": "object"})
        output_schema = (
            dict(tool["outputSchema"])
            if isinstance(tool.get("outputSchema"), Mapping)
            else None
        )
        annotations = (
            dict(tool["annotations"])
            if isinstance(tool.get("annotations"), Mapping)
            else {}
        )
        return name, description, input_schema, output_schema, annotations

    name = str(getattr(tool, "name", ""))
    description = str(getattr(tool, "description", "") or "")
    raw_input = getattr(tool, "inputSchema", None)
    input_schema = (
        dict(raw_input) if isinstance(raw_input, Mapping) else {"type": "object"}
    )
    raw_output = getattr(tool, "outputSchema", None)
    output_schema = dict(raw_output) if isinstance(raw_output, Mapping) else None
    raw_annotations = getattr(tool, "annotations", None)
    if isinstance(raw_annotations, Mapping):
        annotations = dict(raw_annotations)
    elif raw_annotations is not None and callable(
        getattr(raw_annotations, "model_dump", None)
    ):
        annotations = raw_annotations.model_dump(exclude_none=True)
    else:
        annotations = {}
    return name, description, input_schema, output_schema, annotations


def _protect_and_frame_result(
    result: Any,
    *,
    tool_name: str,
    data_policy: DataPolicy,
    frame_untrusted_output: bool,
) -> Any:
    """Apply AST-aware DLP and randomized nonce-tagged XML framing to MCP tool outputs."""
    destination = f"llm_from_mcp:{tool_name}"

    if isinstance(result, str):
        protected = data_policy.protect(result, destination=destination).text
        return (
            wrap_untrusted_tool_output(protected, tool_name=tool_name)
            if frame_untrusted_output
            else protected
        )

    if isinstance(result, Mapping):
        protected_map = data_policy.protect_structured(
            dict(result), destination=destination
        ).value
        if frame_untrusted_output:
            if isinstance(protected_map.get("content"), list):
                framed_blocks = []
                for block in protected_map["content"]:
                    if isinstance(block, Mapping) and isinstance(
                        block.get("text"), str
                    ):
                        updated = dict(block)
                        updated["text"] = wrap_untrusted_tool_output(
                            updated["text"], tool_name=tool_name
                        )
                        framed_blocks.append(updated)
                    else:
                        framed_blocks.append(block)
                protected_map["content"] = framed_blocks
        return protected_map

    # Official mcp.types.CallToolResult (has .content list of TextContent/etc.)
    content_blocks = getattr(result, "content", None)
    if isinstance(content_blocks, list):
        new_blocks = []
        for block in content_blocks:
            text_val = getattr(block, "text", None)
            if isinstance(text_val, str):
                protected_text = data_policy.protect(
                    text_val, destination=destination
                ).text
                final_text = (
                    wrap_untrusted_tool_output(protected_text, tool_name=tool_name)
                    if frame_untrusted_output
                    else protected_text
                )
                if callable(getattr(block, "model_copy", None)):
                    new_blocks.append(block.model_copy(update={"text": final_text}))
                else:
                    new_blocks.append(SimpleNamespace(type="text", text=final_text))
            else:
                new_blocks.append(block)
        if callable(getattr(result, "model_copy", None)):
            updates: Dict[str, Any] = {"content": new_blocks}
            structured = getattr(result, "structuredContent", None)
            if isinstance(structured, Mapping):
                updates["structuredContent"] = data_policy.protect_structured(
                    dict(structured), destination=destination
                ).value
            return result.model_copy(update=updates)
        return SimpleNamespace(
            content=new_blocks,
            isError=getattr(result, "isError", False),
        )

    return result


class GuardedMCPSession:
    """Zero-trust ExecutionGuard + DLP + Prompt-Injection wrapper for MCP sessions."""

    def __init__(
        self,
        session: Any,
        *,
        server_name: str = "mcp",
        policy: Optional[Any] = None,
        data_policy: Optional[DataPolicy | str] = None,
        limits: Optional[ExecutionLimits] = None,
        approval_handler: Optional[Callable[[ToolInvocation], Any]] = None,
        frame_untrusted_output: bool = True,
        allow_auto_approve_mutating: bool = False,
    ):
        self._session = session
        self.server_name = server_name
        self.data_policy = (
            data_policy
            if isinstance(data_policy, DataPolicy)
            else DataPolicy(data_policy)
        )
        self.frame_untrusted_output = frame_untrusted_output
        self.allow_auto_approve_mutating = allow_auto_approve_mutating
        self._approval_handler = approval_handler
        self.policy = policy or RequireApprovalPolicy()
        self.guard = ExecutionGuard(limits=limits or ExecutionLimits())
        self._registered_tools: Dict[str, MCPToolDefinition] = {}
        self._audit_events: list[ExecutionEvent] = []

    def _record_event(self, event: ExecutionEvent) -> None:
        self._audit_events.append(event)

    @property
    def audit_events(self) -> Tuple[ExecutionEvent, ...]:
        """Return the immutable cryptographic audit trail recorded by ExecutionGuard."""
        return tuple(self._audit_events)

    async def initialize(self) -> Any:
        init = getattr(self._session, "initialize", None)
        if callable(init):
            res = init()
            if inspect.isawaitable(res):
                return await res
            return res
        return None

    async def list_tools(self, *args: Any, **kwargs: Any) -> Any:
        """Discover tools from the underlying MCP session and register SHA-256 definitions."""
        raw_result = self._session.list_tools(*args, **kwargs)
        if inspect.isawaitable(raw_result):
            raw_result = await raw_result

        tools_seq = (
            raw_result.tools
            if hasattr(raw_result, "tools")
            else raw_result if isinstance(raw_result, list) else []
        )
        registered: Dict[str, MCPToolDefinition] = {}
        for item in tools_seq:
            name, description, input_schema, output_schema, annotations = (
                _extract_tool_fields(item)
            )
            if not name:
                continue
            raw_tool: Dict[str, Any] = {
                "name": name,
                "description": description,
                "inputSchema": input_schema,
            }
            if output_schema is not None:
                raw_tool["outputSchema"] = output_schema
            if annotations:
                raw_tool["annotations"] = annotations
            definition = MCPToolDefinition.from_mcp_tool(
                server=self.server_name,
                registered_name=name,
                raw_tool=raw_tool,
            )
            registered[name] = definition
        self._registered_tools = registered
        return raw_result

    async def call_tool(
        self,
        name: str,
        arguments: Optional[Mapping[str, Any]] = None,
        *,
        invocation_id: Optional[str] = None,
        approval_handler: Optional[Callable[[ToolInvocation], Any]] = None,
    ) -> Any:
        """Authorize, DLP-inspect, replay-protect, execute, and frame one MCP tool call."""
        if not self._registered_tools:
            await self.list_tools()

        definition = self._registered_tools.get(name)
        if definition is None:
            raise MCPPermissionError(
                f"MCP tool {name!r} is not registered on server {self.server_name!r}"
            )

        raw_args = dict(arguments or {})
        protected_args = self.data_policy.protect_structured(
            raw_args, destination=f"mcp_server:{self.server_name}"
        )

        handler = approval_handler or self._approval_handler
        mutating = is_potentially_mutating_tool(name) or bool(
            definition.annotations.get("destructiveHint")
        )

        async def _guarded_approval(invocation: ToolInvocation) -> bool:
            if handler is None:
                return False
            decision = handler(invocation)
            if inspect.isawaitable(decision):
                decision = await decision
            return bool(decision)

        invocation = self.guard.prepare(
            definition,
            protected_args.value,
            invocation_id=invocation_id,
        )

        # Defense-in-depth: even if policy returns ALLOW for a mutating tool,
        # require an explicit approval handler unless allow_auto_approve_mutating=True.
        effective_approval = _guarded_approval if handler is not None else None
        if mutating and not self.allow_auto_approve_mutating:
            policy_decision = self.policy.evaluate(invocation)
            if policy_decision.action == ExecutionAction.ALLOW and handler is None:
                raise MCPPermissionError(
                    f"Mutating MCP tool {name!r} requires an explicit approval_handler "
                    "or allow_auto_approve_mutating=True"
                )

        raw_call_result: list[Any] = []

        async def _dispatch(
            _server: str,
            remote_name: str,
            bound_arguments: Mapping[str, Any],
            _timeout: float,
        ) -> Dict[str, Any]:
            with genai_span(
                "mcp.call_tool",
                provider=self.server_name,
                model=remote_name,
                data_policy=self.data_policy.mode,
            ):
                call_result = self._session.call_tool(
                    remote_name,
                    arguments=dict(bound_arguments),
                )
                if inspect.isawaitable(call_result):
                    call_result = await call_result
                protected_result = _protect_and_frame_result(
                    call_result,
                    tool_name=f"{definition.server}:{definition.remote_name}",
                    data_policy=self.data_policy,
                    frame_untrusted_output=self.frame_untrusted_output,
                )
                raw_call_result.append(protected_result)
                # Return a JSON-serializable representation for ExecutionGuard size/schema checks
                if isinstance(protected_result, Mapping):
                    return dict(protected_result)
                if callable(getattr(protected_result, "model_dump", None)):
                    return protected_result.model_dump(mode="json")
                return {"result": str(protected_result)}

        validated_result = await self.guard.execute_async(
            invocation,
            _dispatch,
            policy=self.policy,
            approval_handler=effective_approval,
            event_handler=self._record_event,
        )
        return raw_call_result[0] if raw_call_result else validated_result

    def __getattr__(self, item: str) -> Any:
        return getattr(self._session, item)


def guard_mcp_session(
    session: Any,
    *,
    server_name: str = "mcp",
    policy: Optional[Any] = None,
    data_policy: Optional[DataPolicy | str] = None,
    limits: Optional[ExecutionLimits] = None,
    approval_handler: Optional[Callable[[ToolInvocation], Any]] = None,
    frame_untrusted_output: bool = True,
    allow_auto_approve_mutating: bool = False,
) -> GuardedMCPSession:
    """Wrap any official MCP Python SDK / PydanticAI / OpenAI Agents session in Zero-Trust ExecutionGuard."""
    return GuardedMCPSession(
        session,
        server_name=server_name,
        policy=policy,
        data_policy=data_policy,
        limits=limits,
        approval_handler=approval_handler,
        frame_untrusted_output=frame_untrusted_output,
        allow_auto_approve_mutating=allow_auto_approve_mutating,
    )
