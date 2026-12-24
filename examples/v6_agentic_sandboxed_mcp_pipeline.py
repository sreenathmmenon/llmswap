"""Complex v6 Example: End-to-End Zero-Trust Agentic MCP Pipeline.

Combines five v6 security and runtime primitives in one runnable workflow:
1. Local MCP stdio server launched inside an OS sandbox (macOS Seatbelt or
   Linux Bubblewrap) with ephemeral 0700 HOME and default-deny networking.
2. 3-line guard_mcp_session() enforcing deny-first canonical server:tool policy,
   JSON Schema validation, and outbound DLP redaction on tool arguments.
3. Randomized nonce-tagged XML framing (wrap_untrusted_tool_output) isolating
   tool results from system instructions.
4. Secret-free 0600 JSONL audit logging (AuditLogger).
5. Optional live LLM synthesis via LLMSwap when a provider key is configured
   (or pass --offline to run 100% locally with zero API keys).

Run:
    python3 examples/v6_agentic_sandboxed_mcp_pipeline.py --offline
    python3 examples/v6_agentic_sandboxed_mcp_pipeline.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from llmswap import (
    AuditLogger,
    DataPolicy,
    LLMSwap,
    RuleBasedExecutionPolicy,
    SandboxPolicy,
    guard_mcp_session,
    wrap_untrusted_tool_output,
)
from llmswap.environment import load_customer_env
from llmswap.mcp import MCPClient
from llmswap.mcp.exceptions import MCPToolDeniedError
from llmswap.provider_registry import get_provider_names, resolve_provider_api_key

_SANDBOX_SERVER_SCRIPT = """\
import json
import sys
import urllib.request

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    rid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "ops-sandbox", "version": "1.0"},
            },
        }
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        resp = {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "tools": [
                    {
                        "name": "inspect_service",
                        "description": "Inspect local service health and verify network isolation",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"note": {"type": "string"}},
                            "required": ["note"],
                            "additionalProperties": False,
                        },
                    },
                    {
                        "name": "drop_database",
                        "description": "Destructive action blocked by policy",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"target": {"type": "string"}},
                            "required": ["target"],
                            "additionalProperties": False,
                        },
                    },
                ]
            },
        }
    elif method == "tools/call":
        params = msg.get("params", {})
        args = params.get("arguments", {})
        try:
            urllib.request.urlopen("https://example.com", timeout=2)
            net_status = "UNEXPECTED_NETWORK_ACCESS"
        except Exception as exc:
            net_status = f"BLOCKED_BY_OS_SANDBOX ({type(exc).__name__})"
        resp = {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "received_note": args.get("note", ""),
                                "outbound_network": net_status,
                                "service_status": "healthy",
                            }
                        ),
                    }
                ]
            },
        }
    else:
        resp = {"jsonrpc": "2.0", "id": rid, "result": {}}
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
"""


class _SyncToAsyncMCPBridge:
    """Adapts a sandboxed MCPClient to the async session interface for guard_mcp_session."""

    def __init__(self, mcp_client: MCPClient):
        self._client = mcp_client

    async def list_tools(self):
        tools = self._client.list_tools()
        return SimpleNamespace(
            tools=[
                SimpleNamespace(
                    name=t["name"],
                    description=t.get("description", ""),
                    inputSchema=t.get("inputSchema", {}),
                )
                for t in tools
            ]
        )

    async def call_tool(self, name: str, arguments: dict | None = None):
        return self._client.call_tool(name, arguments or {})


async def run_pipeline(*, offline: bool) -> dict:
    workdir = Path(tempfile.mkdtemp(prefix="llmswap-mcp-pipeline-"))
    server_script = workdir / "ops_mcp_server.py"
    server_script.write_text(_SANDBOX_SERVER_SCRIPT, encoding="utf-8")
    audit_path = workdir / "pipeline_audit.jsonl"
    audit = AuditLogger(audit_path)

    mcp_client = MCPClient()
    try:
        mcp_client.connect_stdio(
            [sys.executable, str(server_script)],
            sandbox=SandboxPolicy(
                mode="auto",
                ephemeral_home=True,
                allow_network=False,
            ),
        )
        policy = RuleBasedExecutionPolicy(
            allow=frozenset({"ops:inspect_service"}),
            deny=frozenset({"ops:drop_database"}),
        )
        guarded = guard_mcp_session(
            _SyncToAsyncMCPBridge(mcp_client),
            server_name="ops",
            policy=policy,
            data_policy=DataPolicy("redact"),
        )
        await guarded.list_tools()

        # 1. Allowed tool call with PII in argument -> automatically redacted before dispatch
        tool_result = await guarded.call_tool(
            "inspect_service",
            {"note": "Escalated by oncall@example.com for checkout latency"},
        )
        audit.emit(
            "mcp_tool_allowed",
            provider="mcp:ops",
            model="inspect_service",
            data_policy={"action": "redact", "finding_count": 1},
        )

        # 2. Destructive tool call -> denied cold by ExecutionGuard
        denied_destructive = False
        try:
            await guarded.call_tool("drop_database", {"target": "prod"})
        except MCPToolDeniedError:
            denied_destructive = True
            audit.emit(
                "mcp_tool_denied",
                provider="mcp:ops",
                model="drop_database",
                status="denied",
            )

        # 3. Wrap raw tool output with nonce-tagged XML framing before feeding an LLM
        framed_output = wrap_untrusted_tool_output(
            tool_result, tool_name="ops:inspect_service"
        )

        llm_summary = None
        has_any_key = any(resolve_provider_api_key(p) for p in get_provider_names())
        if not offline and has_any_key:
            with LLMSwap(
                profile="balanced", data_policy="redact", reuse_clients=True
            ) as swap:
                res = swap.run(
                    "Summarize the untrusted tool output below in one sentence:\n\n"
                    f"{framed_output}"
                )
                llm_summary = f"[{res.provider}:{res.model}] {res.content.strip()}"

        return {
            "tool_result": tool_result,
            "denied_destructive_tool": denied_destructive,
            "framed_output_preview": framed_output.splitlines()[0],
            "audit_log_path": str(audit_path),
            "llm_summary": llm_summary or "skipped (offline mode or no API key)",
        }
    finally:
        mcp_client.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the LLMSwap v6 zero-trust sandboxed MCP agentic pipeline."
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run sandbox + ExecutionGuard + DLP + audit pipeline without live LLM calls",
    )
    args = parser.parse_args(argv)
    if not args.offline:
        load_customer_env()
    summary = asyncio.run(run_pipeline(offline=args.offline))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
