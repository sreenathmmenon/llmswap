"""
stdio Transport

For local MCP servers that communicate via standard input/output.
Best for: Local development, security-sensitive operations, low-latency.
"""

import json
import logging
import os
import queue
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..exceptions import MCPConnectionError, MCPTimeoutError, MCPTransportError
from ..sandbox import PreparedSandbox, SandboxPolicy, prepare_sandbox
from .base import BaseTransport

logger = logging.getLogger(__name__)


class StdioTransport(BaseTransport):
    """stdio transport for local MCP servers"""

    DEFAULT_MAX_MESSAGE_BYTES = 4 * 1024 * 1024
    DEFAULT_MAX_QUEUE_MESSAGES = 256
    DEFAULT_MAX_QUEUE_BYTES = 8 * 1024 * 1024

    def __init__(
        self,
        command: List[str],
        cwd: Optional[Path] = None,
        env: Optional[Dict[str, str]] = None,
        timeout: float = 30.0,
        inherit_env: bool = False,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
        max_queue_messages: int = DEFAULT_MAX_QUEUE_MESSAGES,
        max_queue_bytes: int = DEFAULT_MAX_QUEUE_BYTES,
        sandbox: Optional[SandboxPolicy] = None,
    ):
        """
        Initialize stdio transport

        Args:
            command: Command to start MCP server (e.g., ["python", "server.py"])
            cwd: Working directory for server process
            env: Environment variables for server process
            timeout: Default timeout for operations
        """
        super().__init__(timeout)
        self.command = command
        self.cwd = cwd
        self.env = env
        self.inherit_env = inherit_env
        if (
            isinstance(max_message_bytes, bool)
            or not isinstance(max_message_bytes, int)
            or max_message_bytes < 1
        ):
            raise ValueError("max_message_bytes must be a positive integer")
        if (
            isinstance(max_queue_messages, bool)
            or not isinstance(max_queue_messages, int)
            or max_queue_messages < 1
        ):
            raise ValueError("max_queue_messages must be a positive integer")
        if (
            isinstance(max_queue_bytes, bool)
            or not isinstance(max_queue_bytes, int)
            or max_queue_bytes < 1
        ):
            raise ValueError("max_queue_bytes must be a positive integer")
        self.max_message_bytes = max_message_bytes
        self.max_queue_messages = max_queue_messages
        self.max_queue_bytes = max_queue_bytes
        self.sandbox = sandbox
        self._prepared_sandbox: Optional[PreparedSandbox] = None

        self._process: Optional[subprocess.Popen] = None
        self._stdout_reader: Optional[threading.Thread] = None
        self._stderr_reader: Optional[threading.Thread] = None
        self._message_queue: queue.Queue = queue.Queue(maxsize=max_queue_messages)
        self._failure: Optional[Exception] = None
        self._stderr_observed = False
        self._running = False
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._queue_bytes_lock = threading.Lock()
        self._queued_bytes = 0

    def connect(self) -> None:
        """Start MCP server process"""
        start_failed = False
        with self._lock:
            if self._process is not None:
                raise MCPConnectionError("Already connected")

            try:
                self._failure = None
                self._stderr_observed = False
                self._drain_queue()
                # Prepare environment and optional OS sandbox containment
                process_env = self._prepare_env()
                launch_command = list(self.command)
                if self.sandbox is not None:
                    self._prepared_sandbox = prepare_sandbox(
                        launch_command, process_env, self.sandbox
                    )
                    launch_command = self._prepared_sandbox.command
                    process_env = self._prepared_sandbox.env

                # Start process
                process_group_options = (
                    {
                        "creationflags": int(
                            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                        )
                    }
                    if os.name == "nt"
                    else {"start_new_session": True}
                )
                self._process = subprocess.Popen(
                    launch_command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=self.cwd,
                    env=process_env,
                    bufsize=0,  # Unbuffered
                    text=False,  # Binary mode
                    **process_group_options,
                )

                # Start reader threads
                self._running = True
                self._stdout_reader = threading.Thread(
                    target=self._read_stdout, daemon=True, name="MCP-stdout-reader"
                )
                self._stderr_reader = threading.Thread(
                    target=self._read_stderr, daemon=True, name="MCP-stderr-reader"
                )

                self._stdout_reader.start()
                self._stderr_reader.start()

                self._connected = True

                logger.info("Started local MCP server subprocess")

            except Exception:
                start_failed = True
        if start_failed:
            # Cleanup must run after releasing ``_lock``; _cleanup() acquires it.
            self._cleanup()
            raise MCPConnectionError("Failed to start MCP server") from None

    def send_message(
        self, message: Dict[str, Any], timeout: Optional[float] = None
    ) -> None:
        """Send JSON-RPC message to MCP server"""
        if not self._is_connected():
            raise MCPTransportError("Not connected")

        operation_timeout = self._operation_timeout(timeout)
        deadline = time.monotonic() + operation_timeout
        try:
            data = self._serialize_message(message, self.max_message_bytes) + b"\n"
        except MCPTransportError as error:
            self._fail(error)
            raise

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            timeout_error = MCPTimeoutError("MCP stdio send deadline exceeded")
            self._fail(timeout_error)
            raise timeout_error

        done = threading.Event()
        write_error: List[BaseException] = []

        def _write() -> None:
            try:
                with self._write_lock:
                    process = self._process
                    if (
                        process is None
                        or process.stdin is None
                        or process.poll() is not None
                    ):
                        raise MCPTransportError("Process stdin not available")
                    stream = process.stdin
                    stream.write(data)
                    stream.flush()
            except BaseException as error:
                write_error.append(error)
            finally:
                done.set()

        writer = threading.Thread(target=_write, daemon=True, name="MCP-stdin-writer")
        writer.start()
        if not done.wait(remaining):
            timeout_error = MCPTimeoutError("MCP stdio send deadline exceeded")
            self._fail(timeout_error)
            raise timeout_error
        if write_error:
            send_error = MCPTransportError(
                f"MCP stdio send failed ({type(write_error[0]).__name__})"
            )
            self._fail(send_error)
            raise send_error

        logger.debug("Sent MCP stdio message")

    def receive_message(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Receive JSON-RPC message from MCP server"""
        timeout = timeout if timeout is not None else self.timeout
        if self._failure is not None:
            raise self._failure

        try:
            message, message_bytes = self._message_queue.get(timeout=timeout)
            with self._queue_bytes_lock:
                self._queued_bytes = max(0, self._queued_bytes - message_bytes)

            # Check if it's an error from reader thread
            if isinstance(message, Exception):
                raise message

            message_kind = "notification" if "method" in message else "response"
            logger.debug("Received MCP stdio %s", message_kind)

            return message

        except queue.Empty:
            raise MCPTimeoutError(
                f"Timeout waiting for message ({timeout}s)", retry_after=timeout
            )

    def close(self) -> None:
        """Gracefully shutdown MCP server"""
        self._cleanup()
        logger.info("Closed MCP server connection")

    def is_healthy(self) -> bool:
        """Check if transport is healthy"""
        with self._lock:
            if self._process is None:
                return False

            # Check process is alive
            if self._process.poll() is not None:
                return False

            # Check reader threads are alive
            if not self._stdout_reader or not self._stdout_reader.is_alive():
                return False

            return True

    def is_connected(self) -> bool:
        """Return live process state, not a stale logical connection flag."""

        return self._is_connected()

    def _is_connected(self) -> bool:
        """Check if connected (internal)"""
        return (
            self._connected
            and self._process is not None
            and self._process.poll() is None
        )

    def _prepare_env(self) -> Dict[str, str]:
        """Prepare environment variables for process"""
        import os

        if self.inherit_env:
            process_env = os.environ.copy()
        else:
            # MCP servers are third-party processes. Provider credentials and
            # unrelated application secrets must not be inherited implicitly.
            safe_names = {
                "PATH",
                "HOME",
                "USER",
                "LOGNAME",
                "SHELL",
                "TMPDIR",
                "TEMP",
                "TMP",
                "LANG",
                "LC_ALL",
                "SYSTEMROOT",
                "WINDIR",
                "PATHEXT",
                "COMSPEC",
                "SSL_CERT_FILE",
                "SSL_CERT_DIR",
                "REQUESTS_CA_BUNDLE",
                "NODE_EXTRA_CA_CERTS",
            }
            process_env = {
                name: value for name, value in os.environ.items() if name in safe_names
            }

        # Add/override with provided env vars
        if self.env:
            process_env.update(self.env)

        return process_env

    def _read_stdout(self):
        """Read messages from stdout (runs in thread)"""
        buffer = bytearray()

        while self._running:
            try:
                if not self._process or not self._process.stdout:
                    break

                # Read chunk
                chunk = self._process.stdout.read(4096)
                if not chunk:
                    if self._running:
                        self._fail(MCPTransportError("MCP stdio server closed stdout"))
                    break

                buffer.extend(chunk)

                # Process complete messages (newline-delimited JSON)
                while True:
                    newline = buffer.find(b"\n")
                    if newline < 0:
                        break
                    line = bytes(buffer[:newline])
                    del buffer[: newline + 1]

                    if len(line) > self.max_message_bytes:
                        self._fail(
                            MCPTransportError(
                                "MCP stdio message exceeded the framing limit"
                            )
                        )
                        return

                    if not line.strip():
                        continue

                    try:
                        message = json.loads(line.decode("utf-8"))
                        if not isinstance(message, dict):
                            raise ValueError("MCP message was not an object")
                        if not self._enqueue(message, len(line)):
                            return
                    except (json.JSONDecodeError, RecursionError) as e:
                        logger.error(
                            "Rejected malformed MCP stdio JSON (%s)",
                            type(e).__name__,
                        )
                        self._fail(
                            MCPTransportError(
                                f"Invalid MCP stdio message ({type(e).__name__})"
                            )
                        )
                        return
                    except (UnicodeDecodeError, ValueError) as error:
                        self._fail(
                            MCPTransportError(
                                f"Invalid MCP stdio message ({type(error).__name__})"
                            )
                        )
                        return

                if len(buffer) > self.max_message_bytes:
                    self._fail(
                        MCPTransportError(
                            "MCP stdio message exceeded the framing limit"
                        )
                    )
                    return

            except Exception as e:
                if self._running:
                    logger.error("MCP stdout reader failed (%s)", type(e).__name__)
                    self._fail(
                        MCPTransportError(
                            f"MCP stdio reader failed ({type(e).__name__})"
                        )
                    )
                break

    def _enqueue(self, message: Any, message_bytes: int) -> bool:
        overflow = False
        with self._queue_bytes_lock:
            if self._queued_bytes + message_bytes > self.max_queue_bytes:
                overflow = True
            else:
                try:
                    self._message_queue.put_nowait((message, message_bytes))
                    self._queued_bytes += message_bytes
                    return True
                except queue.Full:
                    overflow = True
        if overflow:
            self._fail(MCPTransportError("MCP stdio message queue exceeded its limit"))
        return False

    def _fail(self, error: Exception) -> None:
        """Terminally fail a desynchronized or over-limit stdio connection."""
        if self._failure is not None:
            return
        self._failure = error
        self._running = False
        self._connected = False
        self._drain_queue()
        try:
            self._message_queue.put_nowait((error, 0))
        except queue.Full:
            pass
        process = self._process
        if process is not None and process.poll() is None:
            try:
                # The subprocess is launched in its own process group. A
                # terminal framing/read/write failure must stop descendants as
                # well as the direct parent; otherwise a malicious MCP server
                # can orphan workers whenever the protocol fails closed.
                self._terminate_process_group(signal.SIGTERM)
            except Exception:
                pass

    def _read_stderr(self):
        """Read stderr for logging (runs in thread)"""
        while self._running:
            try:
                if not self._process or not self._process.stderr:
                    break

                chunk = self._process.stderr.read(4096)
                if not chunk:
                    break

                # Third-party stderr can contain file contents or credentials.
                # Drain it to avoid blocking the child, but never retain its
                # untrusted text in default diagnostics.
                if chunk.strip() and not self._stderr_observed:
                    self._stderr_observed = True
                    logger.debug("MCP server emitted stderr; content suppressed")

            except Exception as e:
                if self._running:
                    logger.error("MCP stderr reader failed (%s)", type(e).__name__)
                break

    def _drain_queue(self) -> None:
        with self._queue_bytes_lock:
            try:
                while True:
                    self._message_queue.get_nowait()
            except queue.Empty:
                pass
            self._queued_bytes = 0

    def _cleanup(self):
        """Clean up process and threads"""
        with self._lock:
            self._running = False
            self._connected = False
            self._drain_queue()

            if self._process:
                try:
                    # Try graceful shutdown first
                    if self._process.poll() is None:
                        self._terminate_process_group(signal.SIGTERM)

                        # Wait briefly for graceful shutdown
                        try:
                            self._process.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            # Force kill if necessary
                            self._terminate_process_group(
                                getattr(signal, "SIGKILL", None)
                            )
                            self._process.wait()

                    # Close pipes
                    if self._process.stdin:
                        self._process.stdin.close()
                    if self._process.stdout:
                        self._process.stdout.close()
                    if self._process.stderr:
                        self._process.stderr.close()

                except Exception as e:
                    logger.error("MCP subprocess cleanup failed (%s)", type(e).__name__)

                finally:
                    self._process = None

            # Wait for threads to finish
            if self._stdout_reader and self._stdout_reader.is_alive():
                self._stdout_reader.join(timeout=1.0)
            if self._stderr_reader and self._stderr_reader.is_alive():
                self._stderr_reader.join(timeout=1.0)
            self._drain_queue()
            if self._prepared_sandbox is not None:
                self._prepared_sandbox.cleanup()
                self._prepared_sandbox = None

    def _terminate_process_group(self, sig: Optional[int]) -> None:
        """Terminate the isolated MCP subprocess group, including children."""

        process = self._process
        if process is None or process.poll() is not None:
            return
        sigkill = getattr(signal, "SIGKILL", None)
        if os.name != "nt" and sig is not None:
            try:
                os.killpg(process.pid, sig)
                return
            except (ProcessLookupError, PermissionError, OSError):
                pass
        if sig is None or (sigkill is not None and sig == sigkill):
            process.kill()
        else:
            process.terminate()
