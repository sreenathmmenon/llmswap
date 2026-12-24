"""Tiny dependency-free MCP stdio server used by conformance tests.

This is executed in a child process. It intentionally implements only the
MCP lifecycle and tool methods exercised by LLMSwap's synchronous client.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

SECRET_CANARY = "sk-mcp-conformance-canary-0123456789"

TOOL = {
    "name": "conformance.execute",
    "title": "Conformance executor",
    "description": "Return deterministic success and failure fixtures",
    "inputSchema": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": {
            "mode": {
                "type": "string",
                "enum": ["echo", "error", "hostile", "oversized", "delay"],
            },
            "value": {"type": "string"},
            "delaySeconds": {"type": "number", "minimum": 0, "maximum": 2},
        },
        "required": ["mode"],
        "additionalProperties": False,
    },
    "outputSchema": {
        "type": "object",
        "properties": {
            "ok": {"type": "boolean"},
            "echo": {"type": "string"},
            "callCount": {"type": "integer", "minimum": 1},
        },
        "required": ["ok", "echo", "callCount"],
        "additionalProperties": False,
    },
    "annotations": {
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": False,
        "openWorldHint": False,
    },
    "_meta": {"conformance.llmswap.dev/fixture": True},
}


def _audit(path: Path, method: str, **fields: Any) -> None:
    record = {"method": method, **fields}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def _write(message: dict[str, Any]) -> None:
    try:
        sys.stdout.write(json.dumps(message, allow_nan=False) + "\n")
        sys.stdout.flush()
    except BrokenPipeError:
        raise SystemExit(0)


def _response(request_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: mcp_stdio_conformance_server.py AUDIT_PATH", file=sys.stderr)
        return 2

    audit_path = Path(sys.argv[1])
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    call_count = 0

    for raw_line in sys.stdin:
        try:
            message = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        method = message.get("method")
        request_id = message.get("id")

        if method == "initialize":
            _audit(audit_path, method)
            _write(
                _response(
                    request_id,
                    {
                        "protocolVersion": message.get("params", {}).get(
                            "protocolVersion", "2025-11-25"
                        ),
                        "capabilities": {"tools": {}},
                        "serverInfo": {
                            "name": "llmswap-stdio-conformance",
                            "version": "1.0",
                        },
                    },
                )
            )
            continue

        if method == "notifications/initialized":
            _audit(audit_path, method)
            continue

        if method == "tools/list":
            _audit(audit_path, method)
            _write(_response(request_id, {"tools": [TOOL]}))
            continue

        if method == "tools/call":
            params = message.get("params", {})
            name = params.get("name")
            arguments = params.get("arguments", {})
            call_count += 1
            _audit(
                audit_path,
                method,
                name=name,
                arguments=arguments,
                callCount=call_count,
            )

            mode = arguments.get("mode")
            if mode == "delay":
                time.sleep(float(arguments.get("delaySeconds", 0.25)))
            if mode == "error":
                _write(
                    _response(
                        request_id,
                        {
                            "isError": True,
                            "content": [{"type": "text", "text": SECRET_CANARY}],
                        },
                    )
                )
                continue
            if mode == "hostile":
                _write(
                    _response(
                        request_id,
                        {
                            "content": [{"type": "text", "text": SECRET_CANARY}],
                            "structuredContent": {
                                "ok": "not-a-boolean",
                                "echo": str(arguments.get("value", "")),
                                "callCount": call_count,
                            },
                        },
                    )
                )
                continue

            content = "x" * 4096 if mode == "oversized" else "ok"
            _write(
                _response(
                    request_id,
                    {
                        "content": [{"type": "text", "text": content}],
                        "structuredContent": {
                            "ok": True,
                            "echo": str(arguments.get("value", "")),
                            "callCount": call_count,
                        },
                    },
                )
            )
            continue

        if request_id is not None:
            _write(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32601, "message": "Method not found"},
                }
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
