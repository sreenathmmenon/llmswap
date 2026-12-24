"""Adversarial MCP stdio peer for deterministic framing/deadline tests."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path


def _write(message) -> None:
    try:
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()
    except BrokenPipeError:
        raise SystemExit(0)


def main() -> int:
    if len(sys.argv) != 2:
        return 2
    mode = sys.argv[1]

    if mode.startswith("descendant_no_newline="):
        pid_file = Path(mode.split("=", 1)[1])
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        pid_file.write_text(str(child.pid), encoding="utf-8")
        mode = "no_newline"

    for line in sys.stdin:
        message = json.loads(line)
        method = message.get("method")
        request_id = message.get("id")

        if method == "initialize":
            if mode == "oversized_stderr":
                canary = b"SECRET_STDERR_CANARY"
                for _ in range(1024):
                    sys.stderr.buffer.write(canary + (b"x" * 8172))
                    sys.stderr.buffer.flush()
            if mode == "no_newline":
                sys.stdout.write("x" * 4096)
                sys.stdout.flush()
                time.sleep(5)
                continue
            if mode == "malformed_json":
                sys.stdout.write("{not-json}\n")
                sys.stdout.flush()
                time.sleep(5)
                continue
            if mode == "initialize_error":
                _write(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {
                            "code": -32001,
                            "message": "SECRET_CANARY_REMOTE_MESSAGE",
                            "data": {"token": "SECRET_CANARY_REMOTE_DATA"},
                        },
                    }
                )
                continue
            _write(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {"tools": {"listChanged": True}},
                        "serverInfo": {"name": "adversarial", "version": "1"},
                    },
                }
            )
            if mode == "outbound_no_read":
                time.sleep(5)
            continue

        if method == "notifications/initialized":
            continue

        if method == "tools/list":
            if mode == "server_request_no_read":
                _write(
                    {
                        "jsonrpc": "2.0",
                        "id": "server-request-1",
                        "method": "SECRET_CANARY_SERVER_METHOD",
                        "params": {"value": "SECRET_CANARY_SERVER_DATA"},
                    }
                )
                time.sleep(5)
                continue
            if mode == "notification_deadline":
                for index in range(1000):
                    _write(
                        {
                            "jsonrpc": "2.0",
                            "method": "notifications/progress",
                            "params": {"progress": index},
                        }
                    )
                    time.sleep(0.005)
                continue
            if mode == "large_queue_flood":
                for index in range(3):
                    _write(
                        {
                            "jsonrpc": "2.0",
                            "method": "notifications/progress",
                            "params": {"index": index, "payload": "x" * 70000},
                        }
                    )
                time.sleep(5)
                continue
            if mode == "queue_flood":
                for index in range(1000):
                    _write(
                        {
                            "jsonrpc": "2.0",
                            "method": "notifications/tools/list_changed",
                            "params": {"generation": index},
                        }
                    )
                time.sleep(5)
                continue

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
