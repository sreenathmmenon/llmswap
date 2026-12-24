"""Async client for llmswap with streaming support."""

import asyncio
import hashlib
import inspect
import json
import logging
import re
import threading
from contextlib import suppress
from datetime import timedelta
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    get_args,
)

from .cache import InMemoryCache
from .capabilities import (
    filter_supported_option_kwargs,
    normalize_reasoning_effort,
)
from .exceptions import (
    AllProvidersFailedError,
    ConfigurationError,
    DataPolicyViolation,
)
from .logging_handler import LLMLogger
from .provider_platform.factory import create_provider
from .provider_registry import get_provider_names
from .response import LLMResponse
from .security import DataPolicy, safe_error_string

logger = logging.getLogger(__name__)


async def _coerce_awaitable(awaitable: Awaitable[Any]) -> Any:
    """Wrap any Awaitable in a real coroutine for asyncio.run/create_task."""

    return await awaitable


class AsyncLLMClient:
    """Async client for any LLM provider with streaming support."""

    MCP_DISCOVERY_TIMEOUT_SECONDS = 30.0
    MCP_CLOSE_TIMEOUT_SECONDS = 5.0
    MAX_MCP_TOOL_PAGES = 100
    MAX_DISCOVERED_MCP_TOOLS = 1_000
    MAX_MCP_DISCOVERY_BYTES = 8 * 1024 * 1024
    MAX_MCP_CURSOR_BYTES = 4 * 1024
    MAX_MCP_CURSOR_TOTAL_BYTES = 64 * 1024
    _MCP_CLOSE_CAPACITY = threading.BoundedSemaphore(8)
    _PROVIDER_DETECTION_CLOSE_CAPACITY = threading.BoundedSemaphore(8)

    def __init__(
        self,
        provider: str = "auto",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        fallback: bool = True,
        log_file: Optional[str] = None,
        log_level: str = "info",
        cache_enabled: bool = False,
        cache_ttl: int = 3600,
        cache_max_size_mb: int = 100,
        workspace_enabled: bool = False,
        data_policy: Optional[str] = None,
    ):
        """Initialize async LLM client.

        Args:
            provider: Provider name ("auto", "anthropic", "openai", "gemini", "cohere", "perplexity", "watsonx", "groq", "ollama", "xai", "sarvam")
            model: Model name (optional, uses provider defaults)
            api_key: API key (optional, uses environment variables)
            fallback: Enable fallback to other providers if primary fails
            log_file: Path to log file for request logging
            log_level: Logging level ("debug", "info", "warning", "error")
            cache_enabled: Enable response caching (default: False for security)
            cache_ttl: Default cache time-to-live in seconds (default: 3600)
            cache_max_size_mb: Maximum cache size in megabytes (default: 100)
        """
        self.fallback_enabled = fallback
        self.current_provider = None
        self._current_provider_name = "none"
        self._closed = False
        self.data_policy = DataPolicy(data_policy)
        self._retired_providers: List[Any] = []
        self._mcp_servers: Dict[str, Any] = {}
        self._mcp_tools: Dict[str, Dict[str, Any]] = {}
        self._mcp_enabled = False
        self._mcp_registration_lock = asyncio.Lock()
        from .execution import ExecutionGuard

        self._execution_guard = ExecutionGuard()

        # Initialize logger if log_file is provided
        self.logger = LLMLogger(log_file, log_level) if log_file else None

        # Initialize cache if enabled
        self._cache = (
            InMemoryCache(cache_max_size_mb, cache_ttl) if cache_enabled else None
        )

        self.workspace_manager = None

        # Provider priority order for auto-detection and fallback
        self.provider_order = get_provider_names()

        if provider == "auto":
            self.current_provider = self._detect_available_provider()
        else:
            self.current_provider = self._initialize_provider(provider, model, api_key)
            self._current_provider_name = str(provider).strip().lower()

    def _detect_available_provider(self):
        """Auto-detect first available provider based on environment variables."""
        for provider_name in self.provider_order:
            if not self._PROVIDER_DETECTION_CLOSE_CAPACITY.acquire(blocking=False):
                raise ConfigurationError(
                    "Provider auto-detection cleanup capacity is exhausted"
                )
            provider = None
            try:
                provider = self._initialize_provider(provider_name)
                if provider.is_available():
                    self._current_provider_name = provider_name
                    self._PROVIDER_DETECTION_CLOSE_CAPACITY.release()
                    return provider
            except ConfigurationError:
                pass
            except BaseException:
                if provider is not None:
                    self._close_rejected_detected_provider(provider)
                else:
                    self._PROVIDER_DETECTION_CLOSE_CAPACITY.release()
                raise
            if provider is not None:
                self._close_rejected_detected_provider(provider)
            else:
                self._PROVIDER_DETECTION_CLOSE_CAPACITY.release()

        raise ConfigurationError(
            "No LLM providers available. Set at least one API key:\\n"
            "- ANTHROPIC_API_KEY\\n"
            "- OPENAI_API_KEY\\n"
            "- GOOGLE_API_KEY or GEMINI_API_KEY\\n"
            "- COHERE_API_KEY\\n"
            "- PERPLEXITY_API_KEY\\n"
            "- WATSONX_API_KEY and WATSONX_PROJECT_ID\\n"
            "- GROQ_API_KEY\\n"
            "Or run Ollama locally"
        )

    def _close_rejected_detected_provider(self, provider: Any) -> None:
        """Close a provider rejected by synchronous auto-detection.

        ``AsyncLLMClient`` retains a synchronous constructor for backward
        compatibility. Async provider cleanup therefore runs in a bounded
        daemon worker when detection happens inside an already-running event
        loop. The capacity slot is retained until cleanup really exits.
        """

        close = getattr(provider, "close", None)
        if not callable(close):
            self._PROVIDER_DETECTION_CLOSE_CAPACITY.release()
            return
        try:
            result = close()
        except Exception:
            self._PROVIDER_DETECTION_CLOSE_CAPACITY.release()
            return
        if not inspect.isawaitable(result):
            self._PROVIDER_DETECTION_CLOSE_CAPACITY.release()
            return

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            with suppress(Exception):
                asyncio.run(_coerce_awaitable(result))
            self._PROVIDER_DETECTION_CLOSE_CAPACITY.release()
            return

        def run_close() -> None:
            try:
                asyncio.run(_coerce_awaitable(result))
            except BaseException:
                pass
            finally:
                self._PROVIDER_DETECTION_CLOSE_CAPACITY.release()

        worker = threading.Thread(
            target=run_close,
            daemon=True,
            name="llmswap-provider-detection-close",
        )
        try:
            worker.start()
        except Exception:
            self._PROVIDER_DETECTION_CLOSE_CAPACITY.release()
            close_coroutine = getattr(result, "close", None)
            if callable(close_coroutine):
                close_coroutine()

    def _initialize_provider(
        self,
        provider_name: str,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        """Initialize one provider through the shared construction path."""

        return create_provider(
            provider_name,
            model=model,
            api_key=api_key,
            asynchronous=True,
        )

    def _query_cache_key(
        self,
        prompt: str,
        context: Optional[Dict[str, Any]],
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        extra_options: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Build a provider- and model-isolated async query cache key."""
        return InMemoryCache.create_cache_key(
            prompt,
            context,
            provider=provider or self.get_current_provider(),
            model=model or getattr(self.current_provider, "model", None),
            request_kind="async_query",
            tools=None,
            options=dict(extra_options) if extra_options else {},
        )

    async def close(self) -> None:
        """Release async MCP connections and owned providers."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        for server_name in list(getattr(self, "_mcp_servers", {})):
            with suppress(Exception):
                await self.remove_mcp_server(server_name)
        providers = [
            getattr(self, "current_provider", None),
            *getattr(self, "_retired_providers", []),
        ]
        self._retired_providers = []
        for provider in providers:
            with suppress(Exception):
                await self._close_provider(provider)
        client_logger = getattr(self, "logger", None)
        if client_logger is not None:
            with suppress(Exception):
                client_logger.close()

    @staticmethod
    async def _close_provider(provider) -> None:
        close = getattr(provider, "close", None)
        if close is not None:
            result = close()
            if inspect.isawaitable(result):
                await result

    async def _close_async_mcp_client(self, client: Any) -> None:
        """Bound native async and structural sync client cleanup."""

        close = getattr(client, "aclose", None) or getattr(client, "close", None)
        if close is None:
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.MCP_CLOSE_TIMEOUT_SECONDS
        if inspect.iscoroutinefunction(close):
            result = await self._await_hard_deadline(
                close(), max(0.001, deadline - loop.time())
            )
        else:
            if not self._MCP_CLOSE_CAPACITY.acquire(blocking=False):
                raise TimeoutError("MCP close capacity exhausted")
            completed = threading.Event()
            outcome = []

            def run_close() -> None:
                try:
                    outcome.append((True, close()))
                except BaseException as error:
                    outcome.append((False, error))
                finally:
                    completed.set()
                    self._MCP_CLOSE_CAPACITY.release()

            threading.Thread(
                target=run_close,
                daemon=True,
                name="llmswap-mcp-close",
            ).start()
            while not completed.is_set():
                if loop.time() >= deadline:
                    raise TimeoutError("MCP close timed out")
                await asyncio.sleep(min(0.01, max(0.001, deadline - loop.time())))
            succeeded, result = outcome[0]
            if not succeeded:
                raise result
        if inspect.isawaitable(result):
            await self._await_hard_deadline(result, max(0.001, deadline - loop.time()))

    @staticmethod
    async def _await_hard_deadline(awaitable, timeout: float):
        """Apply a caller-visible deadline even if code suppresses cancellation."""

        from .execution import _cancel_task_without_waiting

        task = asyncio.ensure_future(awaitable)
        try:
            done, _ = await asyncio.wait({task}, timeout=timeout)
            if not done:
                _cancel_task_without_waiting(task)
                await asyncio.sleep(0)
                raise asyncio.TimeoutError
            return task.result()
        except asyncio.CancelledError:
            if not task.done():
                _cancel_task_without_waiting(task)
            raise

    async def _close_rejected_mcp_client(self, client: Any) -> None:
        """Best-effort cleanup that never masks a rejected registration error."""

        try:
            await self._close_async_mcp_client(client)
        except (Exception, asyncio.CancelledError):
            pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        await self.close()

    async def add_mcp_client(self, name: str, client: Any) -> None:
        """Atomically discover and register one owned native async MCP client.

        Ownership transfers at call entry. A client rejected for any reason is
        closed exactly once; a successfully registered client remains open
        until it is removed or this :class:`AsyncLLMClient` is closed.
        """

        lock = getattr(self, "_mcp_registration_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._mcp_registration_lock = lock
        registered = False
        try:
            async with lock:
                await self._add_mcp_client_locked(name, client)
                registered = True
        finally:
            if not registered and not any(
                owned_client is client for owned_client in self._mcp_servers.values()
            ):
                await self._close_rejected_mcp_client(client)

    async def _add_mcp_client_locked(self, name: str, client: Any) -> None:
        """Register an already-connected native async MCP client.

        The supplied client must expose awaitable ``list_tools()``,
        ``call_tool(name, arguments, timeout=...)``, and preferably ``close()`` or
        ``aclose()`` methods. LLMSwap snapshots complete tool definitions before
        making the client available for governed execution.
        """

        from .execution import (
            MCPToolDefinition,
            _canonical_json,
            _CanonicalJSONLimitError,
            _validate_server_name,
        )
        from .mcp.exceptions import MCPConnectionError
        from .tools.schema import Tool

        name = _validate_server_name(name)
        if getattr(self, "_closed", False):
            raise MCPConnectionError("Async LLM client is closed")
        if name in self._mcp_servers:
            raise ValueError(f"MCP server '{name}' already exists")

        list_tools = getattr(client, "list_tools", None)
        call_tool = getattr(client, "call_tool", None)
        if not callable(list_tools) or not callable(call_tool):
            raise TypeError("Async MCP client must provide list_tools and call_tool")
        if not inspect.iscoroutinefunction(
            list_tools
        ) or not inspect.iscoroutinefunction(call_tool):
            raise TypeError("Async MCP client methods must be native coroutines")

        pending = {}
        occupied_names = set(self._mcp_tools)
        alias_suffixes: Dict[str, int] = {}
        discovered_count = 0
        discovered_bytes = 0
        cursor_bytes = 0
        cursor = None
        seen_cursors = set()
        deadline = (
            asyncio.get_running_loop().time() + self.MCP_DISCOVERY_TIMEOUT_SECONDS
        )
        try:
            for _page in range(self.MAX_MCP_TOOL_PAGES):
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise asyncio.TimeoutError

                if cursor is None:
                    pending_page = list_tools()
                else:
                    pagination_arguments = self._mcp_pagination_arguments(
                        list_tools, cursor
                    )
                    if pagination_arguments is None:
                        raise MCPConnectionError(
                            f"MCP server '{name}' requires unsupported pagination"
                        )
                    pending_page = list_tools(**pagination_arguments)

                page = await self._await_hard_deadline(pending_page, remaining)
                page_tools, next_cursor = self._normalize_mcp_tools_page(page)
                if discovered_count + len(page_tools) > self.MAX_DISCOVERED_MCP_TOOLS:
                    raise MCPConnectionError(
                        f"MCP server '{name}' exceeded the tool discovery limit"
                    )
                for tool in page_tools:
                    discovered_count += 1
                    try:
                        raw_tool = self._normalize_mcp_tool_definition(tool)
                        remaining_discovery_bytes = (
                            self.MAX_MCP_DISCOVERY_BYTES - discovered_bytes
                        )
                        if remaining_discovery_bytes < 1:
                            raise _CanonicalJSONLimitError(
                                "MCP discovery exceeds the local size limit"
                            )
                        encoded_tool = _canonical_json(
                            raw_tool,
                            "MCP tool",
                            max_bytes=remaining_discovery_bytes,
                        ).encode("utf-8")
                    except _CanonicalJSONLimitError:
                        raise MCPConnectionError(
                            f"MCP server '{name}' exceeded the discovery byte limit"
                        ) from None
                    except (RecursionError, TypeError, ValueError) as error:
                        logger.warning(
                            "Skipped malformed async MCP tool from %s at index %d (%s)",
                            name,
                            discovered_count - 1,
                            type(error).__name__,
                        )
                        continue
                    discovered_bytes += len(encoded_tool)
                    if discovered_bytes > self.MAX_MCP_DISCOVERY_BYTES:
                        raise MCPConnectionError(
                            f"MCP server '{name}' exceeded the discovery byte limit"
                        )
                    try:
                        remote_name = raw_tool.get("name")
                        if not isinstance(remote_name, str) or not remote_name.strip():
                            raise ValueError("MCP tool name must be a non-empty string")
                        registered_name = self._allocate_mcp_tool_name(
                            name,
                            remote_name,
                            occupied=occupied_names,
                            suffixes=alias_suffixes,
                        )
                        definition = MCPToolDefinition.from_mcp_tool(
                            server=name,
                            registered_name=registered_name,
                            raw_tool=raw_tool,
                        )
                        input_schema = definition.input_schema
                        properties = input_schema.get("properties", {})
                        required = input_schema.get("required", [])
                        if not isinstance(properties, dict) or not isinstance(
                            required, list
                        ):
                            raise ValueError(
                                "MCP input schema has invalid object fields"
                            )
                        pending[registered_name] = {
                            "server": name,
                            "remote_name": remote_name,
                            "definition": Tool(
                                name=registered_name,
                                description=definition.description,
                                parameters=properties,
                                required=required,
                                input_schema=input_schema,
                            ),
                            "mcp_tool": json.loads(encoded_tool),
                            "execution_definition": definition,
                        }
                    except Exception as error:
                        logger.warning(
                            "Skipped malformed async MCP tool from %s at index %d (%s)",
                            name,
                            discovered_count - 1,
                            type(error).__name__,
                        )

                if next_cursor is None:
                    break
                if not isinstance(next_cursor, str) or not next_cursor:
                    raise MCPConnectionError(
                        f"MCP server '{name}' returned an invalid pagination cursor"
                    )
                if len(next_cursor) > self.MAX_MCP_CURSOR_BYTES:
                    raise MCPConnectionError(
                        f"MCP server '{name}' exceeded the cursor size limit"
                    )
                encoded_cursor_bytes = len(next_cursor.encode("utf-8"))
                if encoded_cursor_bytes > self.MAX_MCP_CURSOR_BYTES:
                    raise MCPConnectionError(
                        f"MCP server '{name}' exceeded the cursor size limit"
                    )
                cursor_bytes += encoded_cursor_bytes
                discovered_bytes += encoded_cursor_bytes
                if cursor_bytes > self.MAX_MCP_CURSOR_TOTAL_BYTES:
                    raise MCPConnectionError(
                        f"MCP server '{name}' exceeded the cumulative cursor limit"
                    )
                if discovered_bytes > self.MAX_MCP_DISCOVERY_BYTES:
                    raise MCPConnectionError(
                        f"MCP server '{name}' exceeded the discovery byte limit"
                    )
                if next_cursor in seen_cursors:
                    raise MCPConnectionError(
                        f"MCP server '{name}' repeated a pagination cursor"
                    )
                seen_cursors.add(next_cursor)
                cursor = next_cursor
            else:
                raise MCPConnectionError(
                    f"MCP server '{name}' exceeded the tool discovery page limit"
                )
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            raise MCPConnectionError(
                f"Timed out discovering tools from MCP server '{name}'"
            ) from None
        except MCPConnectionError:
            raise
        except Exception as error:
            raise MCPConnectionError(
                f"Failed to discover tools from MCP server '{name}' "
                f"({type(error).__name__})"
            ) from None

        if getattr(self, "_closed", False):
            raise MCPConnectionError("Async LLM client is closed")
        self._mcp_servers[name] = client
        self._mcp_tools.update(pending)
        self._mcp_enabled = True

    @classmethod
    def _normalize_mcp_tools_page(cls, page: Any):
        """Accept LLMSwap's structural list or the official SDK result model."""

        if isinstance(page, list):
            return page, None
        if isinstance(page, Mapping):
            page_data = page
        else:
            tools = getattr(page, "tools", None)
            if isinstance(tools, list):
                return tools, getattr(
                    page, "nextCursor", getattr(page, "next_cursor", None)
                )
            page_data = cls._dump_mcp_sdk_model(page)

        tools = page_data.get("tools")
        if not isinstance(tools, list):
            raise ValueError("MCP tools page did not contain a list")
        next_cursor = page_data.get("nextCursor", page_data.get("next_cursor"))
        return tools, next_cursor

    @classmethod
    def _normalize_mcp_tool_definition(cls, tool: Any) -> Dict[str, Any]:
        if isinstance(tool, Mapping):
            return dict(tool)
        return cls._dump_mcp_sdk_model(tool)

    @staticmethod
    def _dump_mcp_sdk_model(value: Any) -> Dict[str, Any]:
        """Convert a Pydantic-style MCP SDK model without importing the SDK."""

        model_dump = getattr(value, "model_dump", None)
        if callable(model_dump):
            try:
                result = model_dump(mode="json", by_alias=True, exclude_none=True)
            except TypeError:
                result = model_dump(by_alias=True, exclude_none=True)
            if isinstance(result, Mapping):
                return dict(result)
        legacy_dump = getattr(value, "dict", None)
        if callable(legacy_dump):
            try:
                result = legacy_dump(by_alias=True, exclude_none=True)
            except TypeError:
                result = legacy_dump()
            if isinstance(result, Mapping):
                return dict(result)
        raise ValueError("MCP SDK value could not be converted to an object")

    @staticmethod
    def _mcp_pagination_arguments(list_tools: Callable, cursor: str):
        """Build pagination arguments for structural and official SDK clients."""

        try:
            parameters = inspect.signature(list_tools).parameters
        except (TypeError, ValueError):
            return None
        if "cursor" in parameters or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        ):
            return {"cursor": cursor}
        if "params" not in parameters:
            return None

        # MCP Python SDK 2.x accepts a PaginatedRequestParams model rather than
        # a raw cursor. Resolve the annotation structurally so LLMSwap does not
        # require the optional SDK merely to import.
        annotation = parameters["params"].annotation
        candidates = get_args(annotation) or (annotation,)
        for candidate in candidates:
            if candidate in (None, type(None)) or not callable(candidate):
                continue
            try:
                return {"params": candidate(cursor=cursor)}
            except (TypeError, ValueError):
                continue
        function = getattr(list_tools, "__func__", list_tools)
        function_globals = getattr(function, "__globals__", {})
        sdk_types = function_globals.get("types")
        candidate = getattr(sdk_types, "PaginatedRequestParams", None)
        if callable(candidate):
            try:
                return {"params": candidate(cursor=cursor)}
            except (TypeError, ValueError):
                pass
        return None

    @staticmethod
    def _mcp_read_timeout(call_tool: Callable, timeout: float):
        """Use the timeout representation declared by the connected SDK."""

        try:
            parameter = inspect.signature(call_tool).parameters["read_timeout_seconds"]
            annotation = parameter.annotation
            candidates = get_args(annotation) or (annotation,)
            if timedelta in candidates or any(
                "timedelta" in str(candidate) for candidate in candidates
            ):
                return timedelta(seconds=timeout)
        except (KeyError, TypeError, ValueError):
            pass
        # MCP Python SDK 2.x and unannotated structural clients use seconds.
        return timeout

    def _available_mcp_tool_name(
        self, server_name: str, remote_name: str, *, reserved=frozenset()
    ) -> str:
        occupied = set(self._mcp_tools) | set(reserved)
        return self._allocate_mcp_tool_name(
            server_name, remote_name, occupied=occupied, suffixes={}
        )

    def _allocate_mcp_tool_name(
        self,
        server_name: str,
        remote_name: str,
        *,
        occupied: set,
        suffixes: Dict[str, int],
    ) -> str:
        """Allocate one alias in amortized O(1) for collision-heavy catalogs."""

        sanitized_tool = re.sub(r"[^A-Za-z0-9_]", "_", remote_name).strip("_")
        if not sanitized_tool:
            sanitized_tool = "mcp_tool"
        candidate = self._bounded_mcp_tool_name(sanitized_tool)
        if candidate in occupied:
            sanitized_server = re.sub(r"[^A-Za-z0-9_]", "_", server_name).strip("_")
            candidate = self._bounded_mcp_tool_name(
                f"{sanitized_server or 'mcp'}__{sanitized_tool}"
            )
        base = candidate
        if candidate in occupied:
            suffix = suffixes.get(base, 2)
            while candidate in occupied:
                candidate = self._bounded_mcp_tool_name(f"{base}__{suffix}")
                suffix += 1
            suffixes[base] = suffix
        occupied.add(candidate)
        return candidate

    @staticmethod
    def _bounded_mcp_tool_name(name: str) -> str:
        if len(name) <= 64:
            return name
        digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]
        return f"{name[:51]}_{digest}"

    async def remove_mcp_server(self, name: str) -> None:
        """Close and unregister one async MCP client and its tool snapshots."""

        if name not in self._mcp_servers:
            raise ValueError(f"MCP server '{name}' not found")
        client = self._mcp_servers.pop(name)
        for tool_name in [
            tool_name
            for tool_name, tool in self._mcp_tools.items()
            if tool["server"] == name
        ]:
            del self._mcp_tools[tool_name]
        self._mcp_enabled = bool(self._mcp_servers)

        await self._close_async_mcp_client(client)

    def list_mcp_servers(self) -> List[str]:
        return list(self._mcp_servers)

    def list_mcp_tools(self, server_name: Optional[str] = None) -> List[Dict[str, Any]]:
        tools = []
        for tool in self._mcp_tools.values():
            if server_name and tool["server"] != server_name:
                continue
            tools.append(tool["execution_definition"].to_dict())
        return tools

    def prepare_mcp_tool_call(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        invocation_id: Optional[str] = None,
    ):
        """Create an immutable invocation without executing the async backend."""

        from .mcp.exceptions import MCPError

        if tool_name not in self._mcp_tools:
            raise MCPError(f"MCP tool '{tool_name}' not found")
        tool_info = self._mcp_tools[tool_name]
        server_client = self._mcp_servers.get(tool_info["server"])
        if getattr(server_client, "tools_stale", False):
            from .mcp.exceptions import MCPToolDeniedError

            raise MCPToolDeniedError(tool_name, "tool_definition_stale")
        definition = tool_info["execution_definition"]
        return self._execution_guard.prepare(
            definition, arguments, invocation_id=invocation_id
        )

    async def _execute_mcp_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: Dict[str, Any],
        timeout: float,
        *,
        expected_client: Any,
    ) -> Any:
        from .mcp.exceptions import MCPError, MCPToolDeniedError

        if (
            expected_client is None
            or self._mcp_servers.get(server_name) is not expected_client
        ):
            raise MCPToolDeniedError(tool_name, "dispatch_target_changed")
        try:
            call_tool = getattr(expected_client, "call_tool", None)
            if not callable(call_tool):
                raise MCPError("Registered async MCP client cannot call tools")
            timeout_arguments = {}
            try:
                parameter_names = set(inspect.signature(call_tool).parameters)
            except (TypeError, ValueError):
                parameter_names = set()
            if "read_timeout_seconds" in parameter_names:
                timeout_arguments["read_timeout_seconds"] = self._mcp_read_timeout(
                    call_tool, timeout
                )
            elif "timeout" in parameter_names:
                timeout_arguments["timeout"] = timeout

            result = call_tool(tool_name, arguments, **timeout_arguments)
            if not inspect.isawaitable(result):
                raise TypeError("async MCP call_tool must return an awaitable")
            completed = await result
            if isinstance(completed, Mapping):
                return completed
            return self._dump_mcp_sdk_model(completed)
        except MCPToolDeniedError:
            raise
        except Exception as error:
            raise MCPError(f"Tool execution failed ({type(error).__name__})") from None

    async def execute_mcp_invocation(
        self,
        invocation,
        *,
        approved: bool = False,
        policy=None,
        approval_handler: Optional[Callable[[Any], Any]] = None,
        event_handler: Optional[Callable[[Any], None]] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        """Authorize and natively await one immutable MCP invocation."""

        from .mcp.exceptions import MCPToolDeniedError

        def definition_is_current() -> bool:
            current = self._mcp_tools.get(invocation.tool.registered_name)
            server_client = self._mcp_servers.get(invocation.tool.server)
            return bool(
                current is not None
                and not getattr(server_client, "tools_stale", False)
                and current["server"] == invocation.tool.server
                and current["remote_name"] == invocation.tool.remote_name
                and current["execution_definition"].definition_digest
                == invocation.tool.definition_digest
            )

        if not definition_is_current():
            raise MCPToolDeniedError(
                invocation.tool.registered_name, "tool_definition_changed"
            )
        expected_client = self._mcp_servers.get(invocation.tool.server)
        if expected_client is None:
            raise MCPToolDeniedError(
                invocation.tool.registered_name, "dispatch_target_changed"
            )

        async def dispatch(server, remote_name, arguments, call_timeout):
            if (
                not definition_is_current()
                or self._mcp_servers.get(server) is not expected_client
            ):
                raise MCPToolDeniedError(
                    invocation.tool.registered_name, "dispatch_target_changed"
                )
            return await self._execute_mcp_tool(
                server,
                remote_name,
                arguments,
                call_timeout,
                expected_client=expected_client,
            )

        return await self._execution_guard.execute_async(
            invocation,
            dispatch,
            policy=policy,
            approval_handler=approval_handler,
            approved=approved,
            event_handler=event_handler,
            timeout=timeout,
        )

    async def execute_mcp_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        approved: bool = False,
        policy=None,
        approval_handler: Optional[Callable[[Any], Any]] = None,
        event_handler: Optional[Callable[[Any], None]] = None,
        invocation_id: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        invocation = self.prepare_mcp_tool_call(
            tool_name, arguments, invocation_id=invocation_id
        )
        return await self.execute_mcp_invocation(
            invocation,
            approved=approved,
            policy=policy,
            approval_handler=approval_handler,
            event_handler=event_handler,
            timeout=timeout,
        )

    async def query(
        self,
        prompt: str,
        cache_context: Optional[Dict[str, Any]] = None,
        cache_ttl: Optional[int] = None,
        cache_bypass: bool = False,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> LLMResponse:
        """Send query to current provider with optional fallback and caching.

        Args:
            prompt: Text prompt to send to LLM
            cache_context: Optional context dict (e.g., {"user_id": "123"}) for cache key
            cache_ttl: Override default cache TTL in seconds
            cache_bypass: Skip cache lookup and force fresh response
            reasoning_effort: Portable effort ("none", "minimal", "low", "medium", "high", "max")
            max_tokens: Explicit maximum output tokens override
            temperature: Sampling temperature override
            provider_options: Provider-specific extra parameters (validated, credential-free)

        Returns:
            LLMResponse with content, metadata, and usage info
        """
        if not self.current_provider:
            raise ConfigurationError("No provider initialized")

        normalized_effort = normalize_reasoning_effort(reasoning_effort)
        option_meta = {
            k: v
            for k, v in (
                ("reasoning_effort", normalized_effort),
                ("max_tokens", max_tokens),
                ("temperature", temperature),
                (
                    "provider_options",
                    dict(provider_options) if provider_options else None,
                ),
            )
            if v is not None
        }

        policy = getattr(self, "data_policy", None) or DataPolicy()
        protected = policy.protect(prompt, destination=self.get_current_provider())
        prompt = protected.text

        # Check cache if enabled and not bypassed
        cache_key = (
            self._query_cache_key(
                prompt, cache_context, extra_options=option_meta or None
            )
            if self._cache
            else ""
        )
        if self._cache and not cache_bypass:
            cached_data = self._cache.get(cache_key)

            if cached_data:
                response = LLMResponse(
                    content=cached_data["content"],
                    provider=cached_data.get("provider"),
                    model=cached_data.get("model"),
                    usage=cached_data.get("usage"),
                    reasoning_content=cached_data.get("reasoning_content"),
                )
                response.from_cache = True
                return response

        # Log request if logger is available
        if self.logger:
            self.logger.log_request(
                provider=self.current_provider.provider_name,
                model=self.current_provider.model,
                prompt_length=len(prompt),
            )

        try:
            call_opts = filter_supported_option_kwargs(
                self.current_provider.query,
                reasoning_effort=normalized_effort,
                max_tokens=max_tokens,
                temperature=temperature,
                provider_options=provider_options,
            )
            response = await self.current_provider.query(prompt, **call_opts)

            # Store in cache if enabled (omit raw_response vendor objects)
            if self._cache:
                cache_data = {
                    "content": response.content,
                    "provider": response.provider,
                    "model": response.model,
                    "usage": response.usage,
                    "reasoning_content": response.reasoning_content,
                }
                self._cache.set(cache_key, cache_data, cache_ttl)

            # Log response if logger is available
            if self.logger:
                self.logger.log_response(
                    provider=response.provider,
                    model=response.model,
                    response_length=len(response.content),
                    latency=response.latency,
                    metadata=response.metadata,
                )

            return response

        except DataPolicyViolation:
            raise
        except Exception as e:
            if not self.fallback_enabled:
                raise

            # Try fallback providers
            last_error = e
            for provider_name in self.provider_order:
                if provider_name == self.get_current_provider():
                    continue

                fallback_provider = None
                try:
                    fallback_provider = self._initialize_provider(provider_name)
                    if not fallback_provider.is_available():
                        await self._close_provider(fallback_provider)
                        fallback_provider = None
                        continue

                    original_provider = self.current_provider
                    fallback_opts = filter_supported_option_kwargs(
                        fallback_provider.query,
                        reasoning_effort=normalized_effort,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        provider_options=provider_options,
                    )
                    response = await fallback_provider.query(prompt, **fallback_opts)

                    if self._cache:
                        fallback_cache_key = self._query_cache_key(
                            prompt,
                            cache_context,
                            provider=provider_name,
                            model=fallback_provider.model,
                            extra_options=option_meta or None,
                        )
                        self._cache.set(
                            fallback_cache_key,
                            {
                                "content": response.content,
                                "provider": response.provider,
                                "model": response.model,
                                "usage": response.usage,
                                "reasoning_content": response.reasoning_content,
                            },
                            cache_ttl,
                        )

                    # Log fallback if logger is available
                    if self.logger:
                        self.logger.log_response(
                            provider=response.provider,
                            model=response.model,
                            response_length=len(response.content),
                            latency=response.latency,
                            metadata={
                                "fallback_from": original_provider.provider_name,
                                **response.metadata,
                            },
                        )

                    # Keep ownership of the previous provider until client
                    # close so the synchronous set_provider API stays stable.
                    if original_provider is not None:
                        self._retired_providers.append(original_provider)
                    self.current_provider = fallback_provider
                    self._current_provider_name = provider_name
                    self._closed = False

                    return response

                except Exception as fallback_error:
                    last_error = fallback_error
                    await self._close_provider(fallback_provider)
                    continue

            raise AllProvidersFailedError(
                "All providers failed. Last error: "
                f"{safe_error_string(last_error, None)}"
            )

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        """Stream response from LLM provider.

        Args:
            prompt: Text prompt to send to LLM

        Yields:
            String chunks of the response
        """
        if not self.current_provider:
            raise ConfigurationError("No provider initialized")

        provider_name = self.get_current_provider()
        policy = getattr(self, "data_policy", None) or DataPolicy()
        prompt = policy.protect(prompt, destination=provider_name).text

        if not hasattr(self.current_provider, "stream"):
            raise NotImplementedError(
                f"Provider {provider_name} doesn't support streaming yet"
            )

        # Log streaming request if logger is available
        if self.logger:
            self.logger.log_request(
                provider=self.current_provider.provider_name,
                model=self.current_provider.model,
                prompt_length=len(prompt),
                metadata={"streaming": True},
            )

        provider_stream = None
        try:
            chunk_count = 0
            provider_stream = self.current_provider.stream(prompt)
            async for chunk in provider_stream:
                chunk_count += 1
                yield chunk

            # Log streaming completion if logger is available
            if self.logger:
                self.logger.log_response(
                    provider=self.current_provider.provider_name,
                    model=self.current_provider.model,
                    response_length=0,  # Can't measure total length in streaming
                    latency=0,  # Can't measure total latency in streaming
                    metadata={"streaming": True, "chunks": chunk_count},
                )

        finally:
            close = getattr(provider_stream, "aclose", None)
            if close is not None:
                with suppress(Exception):
                    await close()

    def get_current_provider(self) -> str:
        """Get the name of the currently active provider."""
        if not self.current_provider:
            return "none"
        return getattr(
            self,
            "_current_provider_name",
            getattr(self.current_provider, "provider_name", "none"),
        )

    def set_provider(
        self,
        provider_name: str,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        """Switch to a different provider.

        Args:
            provider_name: Name of the provider to switch to
            model: Optional model name for the new provider
            api_key: Optional API key for the new provider
        """
        was_closed = getattr(self, "_closed", False)
        next_provider = self._initialize_provider(provider_name, model, api_key)
        previous_provider = self.current_provider
        self.current_provider = next_provider
        self._current_provider_name = str(provider_name).strip().lower()
        self._closed = False
        if previous_provider is not None and not was_closed:
            self._retired_providers.append(previous_provider)

    def is_provider_available(self, provider_name: str) -> bool:
        """Check whether a provider is configured, then close the probe."""
        provider = None
        try:
            provider = self._initialize_provider(provider_name)
            return provider.is_available()
        except ConfigurationError:
            return False
        finally:
            close = getattr(provider, "close", None)
            if close is not None:
                with suppress(Exception):
                    result = close()
                    if inspect.isawaitable(result):
                        try:
                            loop = asyncio.get_running_loop()
                        except RuntimeError:
                            asyncio.run(_coerce_awaitable(result))
                        else:
                            loop.create_task(_coerce_awaitable(result))

    def list_available_providers(self) -> List[str]:
        """List all available and configured providers."""
        available = []
        for provider_name in self.provider_order:
            if self.is_provider_available(provider_name):
                available.append(provider_name)
        return available

    def clear_cache(self) -> None:
        """Clear all cached responses."""
        if self._cache:
            self._cache.clear()

    def invalidate_cache(
        self, prompt: str, cache_context: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Invalidate a specific cached response.

        Args:
            prompt: The prompt to invalidate
            cache_context: Optional context used when caching

        Returns:
            True if entry was removed, False if not found
        """
        if not self._cache:
            return False

        cache_key = self._query_cache_key(prompt, cache_context)
        return self._cache.invalidate(cache_key)

    def get_cache_stats(self) -> Optional[Dict[str, Any]]:
        """
        Get cache statistics.

        Returns:
            Dictionary with cache stats or None if cache disabled
        """
        if not self._cache:
            return None
        return self._cache.get_stats()
