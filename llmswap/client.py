"""Main LLMClient class for llmswap."""

import hashlib
import json
import logging
import re
import time
from contextlib import suppress
from typing import Any, Callable, Dict, List, Mapping, Optional

from .cache import InMemoryCache
from .capabilities import (
    filter_supported_option_kwargs,
    normalize_reasoning_effort,
)
from .exceptions import (
    AllProvidersFailedError,
    ConfigurationError,
    DataPolicyViolation,
    ProviderError,
)
from .provider_platform.factory import create_provider
from .provider_registry import get_provider_names
from .response import LLMResponse
from .security import DataPolicy, safe_error_string

logger = logging.getLogger(__name__)


class LLMClient:
    """Simple client for any LLM provider."""

    MAX_MCP_DISCOVERED_TOOLS = 512
    MAX_MCP_DISCOVERY_BYTES = 8 * 1024 * 1024
    MAX_MCP_TOOL_BYTES = 256 * 1024

    def __init__(
        self,
        provider: str = "auto",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        fallback: bool = True,
        cache_enabled: bool = False,
        cache_ttl: int = 3600,
        cache_max_size_mb: int = 100,
        analytics_enabled: bool = False,
        workspace_enabled: bool = False,
        data_policy: Optional[str] = None,
    ):
        """Initialize LLM client.

        Args:
            provider: Provider name ("auto", "anthropic", "openai", "gemini", "cohere", "perplexity", "watsonx", "groq", "ollama", "xai", "sarvam")
            model: Model name (optional, uses provider defaults)
            api_key: API key (optional, uses environment variables)
            fallback: Enable fallback to other providers if primary fails
            cache_enabled: Enable response caching (default: False for security)
            cache_ttl: Default cache time-to-live in seconds (default: 3600)
            cache_max_size_mb: Maximum cache size in megabytes (default: 100)
            analytics_enabled: Enable privacy-first usage analytics (default: False)
            workspace_enabled: Enable workspace detection and learning tracking (default: True)
        """
        self.fallback_enabled = fallback
        self.current_provider = None
        self._current_provider_name = "none"
        self._closed = False
        self.data_policy = DataPolicy(data_policy)

        # Provider priority order for auto-detection and fallback
        self.provider_order = get_provider_names()

        # Initialize cache if enabled
        self._cache = (
            InMemoryCache(cache_max_size_mb, cache_ttl) if cache_enabled else None
        )

        # Legacy analytics/workspace flags are retained as no-op parameters
        # for call-site compatibility; v6 uses structured audit logs and OTEL.
        self._analytics_enabled = False
        self._usage_tracker = None
        self._cost_estimator = None
        self.workspace_dir = None
        self.workspace_manager = None
        self.learnings_tracker = None

        # Provider-native conversation management
        # No local conversation storage - providers handle context natively
        self._chat_session_active = False
        self._current_chat_provider = None

        # Session token tracking (reset on provider switch)
        self._session_tokens = 0
        self._session_cost = 0.0
        self._session_start_time = None

        # MCP integration
        self._mcp_servers: Dict[str, Any] = {}  # {server_name: MCPClient}
        self._mcp_tools: Dict[str, Dict[str, Any]] = {}
        self._mcp_enabled = False
        from .execution import ExecutionGuard

        self._execution_guard = ExecutionGuard()

        if provider == "auto":
            self.current_provider = self._detect_available_provider(model=model)
        else:
            self.current_provider = self._initialize_provider(provider, model, api_key)
            self._current_provider_name = str(provider).strip().lower()

    def _detect_available_provider(self, model: Optional[str] = None):
        """Auto-detect first available provider based on environment variables."""
        for provider_name in self.provider_order:
            provider = None
            try:
                provider = self._initialize_provider(provider_name, model)
                if provider.is_available():
                    self._current_provider_name = provider_name
                    return provider
            except (ConfigurationError, ProviderError):
                pass
            except BaseException:
                if provider is not None:
                    close = getattr(provider, "close", None)
                    if callable(close):
                        with suppress(Exception):
                            close()
                raise
            if provider is not None:
                close = getattr(provider, "close", None)
                if callable(close):
                    with suppress(Exception):
                        close()

        raise ConfigurationError(
            "No LLM providers available. Set at least one API key:\n"
            "- ANTHROPIC_API_KEY\n"
            "- OPENAI_API_KEY\n"
            "- GOOGLE_API_KEY or GEMINI_API_KEY\n"
            "- WATSONX_API_KEY and WATSONX_PROJECT_ID\n"
            "Or run Ollama locally"
        )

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
            asynchronous=False,
        )

    def _query_cache_key(
        self,
        prompt: str,
        context: Optional[Dict[str, Any]],
        *,
        use_local_knowledge: bool,
        use_mcp: bool,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        extra_options: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Build a cache key for the complete effective request identity."""
        mcp_active = bool(use_mcp and self._mcp_enabled)
        tools = None
        if mcp_active:
            tools = []
            for registered_name, tool_info in sorted(self._mcp_tools.items()):
                execution_definition = tool_info.get("execution_definition")
                tools.append(
                    {
                        "name": registered_name,
                        "server": tool_info.get("server"),
                        "remote_name": tool_info.get("remote_name"),
                        "definition_digest": getattr(
                            execution_definition, "definition_digest", None
                        ),
                    }
                )
        cache_options: Dict[str, Any] = {
            "use_local_knowledge": bool(use_local_knowledge)
        }
        if extra_options:
            cache_options.update(extra_options)
        return InMemoryCache.create_cache_key(
            prompt,
            context,
            provider=provider or self.get_current_provider(),
            model=model or self.get_current_model(),
            request_kind="mcp_query" if mcp_active else "query",
            tools=tools,
            options=cache_options,
        )

    @staticmethod
    def _chat_tool_cache_identity(tool: Any) -> Any:
        """Return a stable, side-effect-free identity for a chat tool."""

        if isinstance(tool, Mapping):
            return dict(tool)
        if all(hasattr(tool, field) for field in ("name", "description", "parameters")):
            return {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
                "required": getattr(tool, "required", None),
                "input_schema": getattr(tool, "input_schema", None),
            }
        # The cache canonicalizer isolates unsupported objects by runtime
        # identity without calling potentially hostile __repr__ methods.
        return tool

    def _chat_cache_key(
        self,
        messages: List[Any],
        context: Optional[Dict[str, Any]],
        tools: List[Any],
        *,
        use_mcp: bool,
        extra_options: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Build a key for the complete provider-native conversation request."""

        tool_identities = [self._chat_tool_cache_identity(tool) for tool in tools]
        if use_mcp:
            tool_identities.extend(
                {
                    "registered_name": registered_name,
                    "server": tool_info.get("server"),
                    "remote_name": tool_info.get("remote_name"),
                    "definition_digest": getattr(
                        tool_info.get("execution_definition"),
                        "definition_digest",
                        None,
                    ),
                }
                for registered_name, tool_info in sorted(self._mcp_tools.items())
            )
        cache_options: Dict[str, Any] = {"messages": messages}
        if extra_options:
            cache_options.update(extra_options)
        return InMemoryCache.create_cache_key(
            "chat",
            context,
            provider=self.get_current_provider(),
            model=self.get_current_model(),
            request_kind="mcp_chat" if use_mcp else "chat",
            tools=tool_identities,
            options=cache_options,
            policy_mode=getattr(getattr(self, "data_policy", None), "mode", "balanced"),
        )

    @staticmethod
    def _cache_response_data(response: LLMResponse) -> Dict[str, Any]:
        """Snapshot public response fields without retaining raw vendor SDK objects."""

        return {
            "content": response.content,
            "provider": response.provider,
            "model": response.model,
            "latency": response.latency,
            "timestamp": response.timestamp,
            "metadata": response.metadata,
            "usage": response.usage,
            "reasoning_content": response.reasoning_content,
        }

    @staticmethod
    def _response_is_cacheable(response: LLMResponse) -> bool:
        """Never persist an actionable tool proposal for later replay."""

        metadata = response.metadata or {}
        return not metadata.get("tool_calls") and not getattr(
            response, "tool_calls", None
        )

    @staticmethod
    def _response_from_cache(cached_data: Mapping[str, Any]) -> LLMResponse:
        """Reconstruct an isolated response while retaining response metadata."""

        response = LLMResponse(
            content=cached_data["content"],
            provider=cached_data.get("provider"),
            model=cached_data.get("model"),
            latency=cached_data.get("latency", 0.0),
            timestamp=cached_data.get("timestamp"),
            metadata=cached_data.get("metadata"),
            usage=cached_data.get("usage"),
            raw_response=cached_data.get("raw_response"),
            from_cache=True,
            reasoning_content=cached_data.get("reasoning_content"),
        )
        tool_calls = (response.metadata or {}).get("tool_calls")
        if tool_calls:
            setattr(response, "tool_calls", tool_calls)
        return response

    def close(self) -> None:
        """Release the provider and every MCP connection owned by this client."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        for server_name in list(getattr(self, "_mcp_servers", {})):
            try:
                self.remove_mcp_server(server_name)
            except Exception:
                logger.warning("Failed to close MCP server %s", server_name)
        provider = getattr(self, "current_provider", None)
        self._close_provider(provider)
        client_logger = getattr(self, "logger", None)
        if client_logger is not None:
            with suppress(Exception):
                client_logger.close()

    @staticmethod
    def _close_provider(provider) -> None:
        close = getattr(provider, "close", None)
        if close is not None:
            with suppress(Exception):
                close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def query(
        self,
        prompt: str,
        cache_context: Optional[Dict[str, Any]] = None,
        cache_ttl: Optional[int] = None,
        cache_bypass: bool = False,
        use_local_knowledge: bool = False,
        use_mcp: bool = False,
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
            use_local_knowledge: Use local knowledge base for context (future feature)
            use_mcp: Enable MCP tools (uses tools from connected MCP servers)
            reasoning_effort: Portable effort ("none", "minimal", "low", "medium", "high", "max")
            max_tokens: Explicit maximum output tokens override
            temperature: Sampling temperature override
            provider_options: Provider-specific extra parameters (validated, credential-free)

        Returns:
            LLMResponse with content, metadata, and usage info
        """
        if not self.current_provider:
            raise ConfigurationError("No provider initialized")
        if use_mcp and (not self._mcp_enabled or not self._mcp_tools):
            from .mcp.exceptions import MCPError

            raise MCPError("MCP was requested but no MCP tools are registered")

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
                prompt,
                cache_context,
                use_local_knowledge=use_local_knowledge,
                use_mcp=use_mcp,
                extra_options=option_meta or None,
            )
            if self._cache
            else None
        )
        if self._cache and not cache_bypass:
            assert cache_key is not None
            cached_data = self._cache.get(cache_key)

            if cached_data is not None:
                return self._response_from_cache(cached_data)

        try:
            # If MCP is enabled, use chat with tools instead of simple query
            if use_mcp and self._mcp_enabled:
                response = self.chat(
                    prompt,
                    cache_context,
                    cache_ttl,
                    cache_bypass,
                    use_mcp=True,
                    reasoning_effort=normalized_effort,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    provider_options=provider_options,
                )
            else:
                call_opts = filter_supported_option_kwargs(
                    self.current_provider.query,
                    reasoning_effort=normalized_effort,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    provider_options=provider_options,
                )
                response = self.current_provider.query(prompt, **call_opts)

            # Store in cache if enabled
            if self._cache and self._response_is_cacheable(response):
                assert cache_key is not None
                cache_data = self._cache_response_data(response)
                self._cache.set(cache_key, cache_data, cache_ttl)

            return response

        except DataPolicyViolation:
            raise
        except Exception as e:
            if use_mcp:
                # The legacy fallback path calls provider.query() and would
                # silently discard the explicitly requested tool capability.
                raise
            if not self.fallback_enabled:
                raise

            # Try fallback providers
            current_provider_name = self.get_current_provider()
            last_error = e
            for provider_name in self.provider_order:
                if provider_name == current_provider_name:
                    continue  # Skip current provider

                provider = None
                try:
                    provider = self._initialize_provider(provider_name)
                    if provider.is_available():
                        fallback_opts = filter_supported_option_kwargs(
                            provider.query,
                            reasoning_effort=normalized_effort,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            provider_options=provider_options,
                        )
                        response = provider.query(prompt, **fallback_opts)

                        # Store in cache if enabled
                        if self._cache and self._response_is_cacheable(response):
                            fallback_cache_key = self._query_cache_key(
                                prompt,
                                cache_context,
                                use_local_knowledge=use_local_knowledge,
                                use_mcp=False,
                                provider=provider_name,
                                model=provider.model,
                                extra_options=option_meta or None,
                            )
                            cache_data = self._cache_response_data(response)
                            self._cache.set(fallback_cache_key, cache_data, cache_ttl)

                        # Switch to working provider for future queries.
                        self._close_provider(self.current_provider)
                        self.current_provider = provider
                        self._current_provider_name = provider_name
                        self._closed = False

                        return response
                    self._close_provider(provider)
                    provider = None
                except Exception as fallback_error:
                    last_error = fallback_error
                    self._close_provider(provider)
                    continue

            # All providers failed
            raise AllProvidersFailedError(
                "All providers failed. Last error: "
                f"{safe_error_string(last_error, None)}"
            )

    def _record_analytics(
        self,
        response: Optional[LLMResponse],
        start_time: float,
        cache_hit: bool,
        fallback_used: bool,
        retry_count: int,
        success: bool,
        error: Optional[Exception] = None,
    ):
        """Record analytics data (privacy-first - no query content stored)."""
        if not self._analytics_enabled or not self._usage_tracker:
            return

        try:
            response_time_ms = int((time.time() - start_time) * 1000)

            # Extract token counts and costs from response
            input_tokens = None
            output_tokens = None
            actual_cost = None

            if response and response.usage:
                input_tokens = response.usage.get("input_tokens") or response.usage.get(
                    "prompt_tokens"
                )
                output_tokens = response.usage.get(
                    "output_tokens"
                ) or response.usage.get("completion_tokens")

                # Calculate actual cost if we have token counts
                if (
                    input_tokens
                    and output_tokens
                    and self._cost_estimator
                    and isinstance(response.provider, str)
                    and response.provider
                ):
                    cost_info = self._cost_estimator.estimate_cost(
                        input_tokens, output_tokens, response.provider, response.model
                    )
                    actual_cost = cost_info.get("total_cost")

            # Determine error category (general category only, no sensitive details)
            error_category = None
            if error:
                error_type = type(error).__name__
                if "Connection" in error_type or "Timeout" in error_type:
                    error_category = "connection"
                elif "Auth" in error_type or "Permission" in error_type:
                    error_category = "authentication"
                elif "Rate" in error_type or "Quota" in error_type:
                    error_category = "rate_limit"
                else:
                    error_category = "other"

            # Record the usage (NO query content stored)
            analytics_provider = (
                response.provider if response else self.get_current_provider()
            )
            if not isinstance(analytics_provider, str) or not analytics_provider:
                return
            self._usage_tracker.record_usage(
                provider=analytics_provider,
                model=(
                    response.model
                    if response
                    else getattr(self.current_provider, "model", None)
                ),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                actual_cost=actual_cost,
                response_time_ms=response_time_ms,
                cache_hit=cache_hit,
                fallback_used=fallback_used,
                retry_count=retry_count,
                success=success,
                error_category=error_category,
            )
        except Exception:
            # Never let analytics break the main functionality
            pass

    def set_provider(
        self, provider: str, model: Optional[str] = None, api_key: Optional[str] = None
    ):
        """Switch to different provider.

        Args:
            provider: Provider name ("anthropic", "openai", "gemini", "ollama")
            model: Model name (optional)
            api_key: API key (optional)
        """
        was_closed = getattr(self, "_closed", False)
        next_provider = self._initialize_provider(provider, model, api_key)
        previous_provider = self.current_provider
        self.current_provider = next_provider
        self._current_provider_name = str(provider).strip().lower()
        self._closed = False
        if not was_closed:
            self._close_provider(previous_provider)

    def get_current_provider(self) -> str:
        """Get name of current provider."""
        if not self.current_provider:
            return "none"
        return getattr(
            self,
            "_current_provider_name",
            getattr(self.current_provider, "provider_name", "none"),
        )

    def get_current_model(self) -> str:
        """Get current model name."""
        if not self.current_provider:
            return "none"
        return self.current_provider.model

    def is_provider_available(self, provider: str) -> bool:
        """Check if a provider is available and configured."""
        test_provider = None
        try:
            test_provider = self._initialize_provider(provider, None, None)
            return test_provider.is_available()
        except Exception:
            return False
        finally:
            self._close_provider(test_provider)

    def get_available_providers(self) -> List[str]:
        """Get list of available and configured providers."""
        available = []
        for provider_name in self.provider_order:
            if self.is_provider_available(provider_name):
                available.append(provider_name)
        return available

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

        cache_key = self._query_cache_key(
            prompt,
            cache_context,
            use_local_knowledge=False,
            use_mcp=False,
        )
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

    def start_chat_session(self):
        """Start a provider-native chat session.

        No local conversation storage - provider handles all context.
        Session state only tracked for CLI UX purposes.
        """
        import time

        self._chat_session_active = True
        self._session_tokens = 0
        self._session_cost = 0.0
        self._session_start_time = time.time()

        # Get current provider safely
        try:
            self._current_chat_provider = self.get_current_provider()
        except Exception:
            self._current_chat_provider = "none"

        # Initialize provider chat session if supported
        if (
            hasattr(self, "current_provider")
            and self.current_provider
            and hasattr(self.current_provider, "start_chat_session")
        ):
            self.current_provider.start_chat_session()

    def end_chat_session(self):
        """End llmswap chat session.

        Note: Conversation may continue to exist at provider level.
        """
        self._chat_session_active = False

        # End provider chat session if supported
        if (
            hasattr(self, "current_provider")
            and self.current_provider
            and hasattr(self.current_provider, "end_chat_session")
        ):
            self.current_provider.end_chat_session()

        self._current_chat_provider = None

    def is_chat_session_active(self) -> bool:
        """Check if chat session is active."""
        return self._chat_session_active

    def get_chat_session_info(self) -> Dict[str, Any]:
        """Get chat session information for CLI display."""
        import time

        session_id = None
        if hasattr(self, "current_provider") and self.current_provider:
            session_id = id(self.current_provider)

        duration = 0
        if self._session_start_time:
            duration = int(time.time() - self._session_start_time)

        return {
            "active": self._chat_session_active,
            "provider": self._current_chat_provider,
            "session_id": session_id,
            "session_tokens": self._session_tokens,
            "session_cost": self._session_cost,
            "duration_seconds": duration,
        }

    def get_session_cost(self) -> float:
        """Get cost for current chat session only."""
        return self._session_cost

    def get_session_tokens(self) -> int:
        """Get token count for current chat session only."""
        return self._session_tokens

    def switch_provider_safe(self, new_provider: str) -> Dict[str, Any]:
        """Safely switch providers without context transfer.

        LEGAL COMPLIANCE: This method ensures no conversation context
        is transferred between providers to comply with Terms of Service
        and avoid copyright/legal issues.

        Args:
            new_provider: Name of the new provider to switch to

        Returns:
            Dict with switch status and session info
        """
        try:
            # Step 1: Capture final stats from current provider session
            final_stats = None
            if self._chat_session_active and self._analytics_enabled:
                final_stats = {
                    "provider": self._current_chat_provider,
                    "model": self.get_current_model(),
                    "session_cost": (
                        self.get_session_cost()
                        if hasattr(self, "get_session_cost")
                        else 0
                    ),
                    "session_tokens": (
                        self.get_session_tokens()
                        if hasattr(self, "get_session_tokens")
                        else 0
                    ),
                }

            # Step 2: End current chat session cleanly
            if self._chat_session_active:
                self.end_chat_session()

            # Step 3: Reset session-specific analytics
            if hasattr(self, "_session_tokens"):
                self._session_tokens = 0
            if hasattr(self, "_session_cost"):
                self._session_cost = 0

            # Step 4: Switch to new provider
            self.set_provider(new_provider)

            # Step 5: Start fresh chat session with new provider
            # NO context is transferred - completely fresh start
            self.start_chat_session()

            # Step 6: Update analytics with new provider info
            new_model = self.get_current_model()
            new_pricing = None

            return {
                "success": True,
                "previous_session": final_stats,
                "new_provider": new_provider,
                "new_model": new_model,
                "new_pricing": new_pricing,
            }
        except Exception as e:
            return {"success": False, "error": safe_error_string(e, None)}

    def chat(
        self,
        message,  # Can be str or list of messages
        cache_context: Optional[Dict[str, Any]] = None,
        cache_ttl: Optional[int] = None,
        cache_bypass: bool = False,
        tools: Optional[List[Any]] = None,
        use_mcp: bool = False,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> LLMResponse:
        """Send message with provider-native conversation context.

        The provider handles conversation context and history. LLMSwap stores no
        conversation log; an explicitly enabled cache may retain isolated
        responses in memory until their TTL expires.

        Args:
            message: User message string OR list of conversation messages
            cache_context: Optional context dict for cache key
            cache_ttl: Override default cache TTL in seconds
            cache_bypass: Skip cache lookup and force fresh response
            tools: Optional list of Tool objects for function calling
            use_mcp: Enable MCP tools (uses tools from connected MCP servers)

        Returns:
            LLMResponse with content, metadata, and usage info
        """
        provider = self.current_provider
        if provider is None:
            raise ConfigurationError("No provider initialized")

        # Handle both string messages and conversation history
        if isinstance(message, str):
            messages = [{"role": "user", "content": message}]
        elif isinstance(message, list):
            messages = message
        else:
            raise ValueError("message must be either a string or list of messages")

        policy = getattr(self, "data_policy", None) or DataPolicy()
        protected_messages = policy.protect_structured(
            messages, destination=self.get_current_provider()
        )
        messages = protected_messages.value
        if isinstance(message, str):
            message = messages[0]["content"]

        # Merge tools: provided tools + MCP tools (if enabled)
        all_tools = list(tools) if tools else []
        if use_mcp:
            if not self._mcp_enabled or not self._mcp_tools:
                from .mcp.exceptions import MCPError

                raise MCPError("MCP was requested but no MCP tools are registered")
            chat_with_tools = getattr(provider, "chat_with_tools", None)
            if not callable(chat_with_tools):
                from .mcp.exceptions import MCPError

                raise MCPError(
                    "The selected provider does not support MCP tool calling"
                )
            # Add MCP tools to available tools
            for _tool_name, tool_info in self._mcp_tools.items():
                all_tools.append(tool_info["definition"])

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

        cache = getattr(self, "_cache", None)
        cache_key = (
            self._chat_cache_key(
                messages,
                cache_context,
                all_tools,
                use_mcp=use_mcp,
                extra_options=option_meta or None,
            )
            if cache
            else None
        )
        if cache and not cache_bypass:
            cached_data = cache.get(cache_key)
            if cached_data is not None:
                return self._response_from_cache(cached_data)

        # Always use standard chat method with full conversation history
        if hasattr(provider, "chat"):
            # Standard chat method - send full conversation history
            if all_tools and callable(getattr(provider, "chat_with_tools", None)):
                # Provider supports tool calling
                response = provider.chat_with_tools(messages, all_tools)
            else:
                # Standard chat without tools
                chat_opts = filter_supported_option_kwargs(
                    provider.chat,
                    reasoning_effort=normalized_effort,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    provider_options=provider_options,
                )
                response = provider.chat(messages, **chat_opts)
        else:
            # Fallback: single query (no conversation context)
            query_opts = filter_supported_option_kwargs(
                provider.query,
                reasoning_effort=normalized_effort,
                max_tokens=max_tokens,
                temperature=temperature,
                provider_options=provider_options,
            )
            if isinstance(message, str):
                response = provider.query(message, **query_opts)
            else:
                # Extract last user message for query fallback
                last_user_msg = next(
                    (
                        msg["content"]
                        for msg in reversed(messages)
                        if msg["role"] == "user"
                    ),
                    "",
                )
                response = provider.query(last_user_msg, **query_opts)

        # Extract tool calls from metadata and expose as direct attribute
        if hasattr(response, "metadata") and response.metadata:
            tool_calls = response.metadata.get("tool_calls")
            if tool_calls:
                # Move tool calls from metadata to direct attribute for easy access
                response.tool_calls = tool_calls

                # Execution is deliberately separate. Applications and the CLI
                # must approve a tool call before invoking its handler.

        if cache and self._response_is_cacheable(response):
            cache.set(
                cache_key,
                self._cache_response_data(response),
                cache_ttl,
            )

        # Update session-specific analytics
        if self._chat_session_active and hasattr(response, "usage") and response.usage:
            # Track tokens for this session
            input_tokens = response.usage.get("input_tokens") or response.usage.get(
                "prompt_tokens", 0
            )
            output_tokens = response.usage.get("output_tokens") or response.usage.get(
                "completion_tokens", 0
            )
            tokens = response.usage.get("total_tokens") or (
                input_tokens + output_tokens
            )
            self._session_tokens += tokens

            # Calculate and track cost for this session
            if self._analytics_enabled and self._cost_estimator:
                provider = self.get_current_provider()
                model = self.get_current_model()

                if input_tokens and output_tokens:
                    cost_info = self._cost_estimator.estimate_cost(
                        input_tokens, output_tokens, provider, model
                    )
                    if cost_info:
                        self._session_cost += cost_info.get("total_cost", 0)

        # No local conversation storage - provider handles everything
        return response

    def best_answer(
        self,
        prompt: str,
        models: Optional[List[Any]] = None,
        judge: Optional[Any] = None,
        candidate_count: int = 3,
        allow_cross_provider_sharing: bool = False,
        total_timeout_seconds: float = 120.0,
    ):
        """Produce one cross-checked answer from independent candidate responses.

        Candidate outputs never cross provider boundaries unless
        ``allow_cross_provider_sharing`` is explicitly enabled.
        """
        from .best_answer import generate_best_answer

        return generate_best_answer(
            primary_client=self,
            prompt=prompt,
            models=models,
            judge=judge,
            candidate_count=candidate_count,
            allow_cross_provider_sharing=allow_cross_provider_sharing,
            total_timeout_seconds=total_timeout_seconds,
        )

    def get_usage_stats(self) -> Optional[Dict[str, Any]]:
        """
        Get usage analytics and statistics.

        Returns:
            Dict with usage stats or None if analytics disabled
        """
        if not self._analytics_enabled or not self._usage_tracker:
            return None

        try:
            return self._usage_tracker.get_usage_stats()
        except Exception:
            return None

    def get_cost_breakdown(self, days: int = 7) -> Optional[Dict[str, Any]]:
        """
        Get cost breakdown for recent usage.

        Args:
            days: Number of days to analyze

        Returns:
            Dict with cost analysis or None if analytics disabled
        """
        if not self._analytics_enabled or not self._usage_tracker:
            return None

        result = self._usage_tracker.get_cost_analysis(days)
        if isinstance(result, dict) and "error" in result:
            return result
        return result

    def get_provider_comparison(
        self, input_tokens: int = 1000, output_tokens: int = 500
    ) -> Optional[Dict[str, Any]]:
        """
        Compare costs across providers for sample token counts.

        Args:
            input_tokens: Sample input tokens for comparison
            output_tokens: Sample output tokens for comparison

        Returns:
            Dict with provider comparison or None if analytics disabled
        """
        if not self._analytics_enabled or not self._cost_estimator:
            return None

        try:
            return self._cost_estimator.compare_provider_costs(
                input_tokens, output_tokens
            )
        except Exception:
            return None

    def get_pricing_trends(
        self, provider: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Deprecated: legacy local pricing tracker was removed in v6.0.0."""
        return None

    def export_analytics(self, output_file: str, format: str = "json", days: int = 30):
        """
        Export analytics data for external analysis.

        Args:
            output_file: Path to output file
            format: Export format ("json" or "csv")
            days: Number of days to include

        Returns:
            Success message or None if analytics disabled
        """
        if not self._analytics_enabled or not self._usage_tracker:
            return None

        return self._usage_tracker.export_usage_report(output_file, format, days)

    # ========================================================================
    # MCP Integration (v5.3.0)
    # ========================================================================

    def add_mcp_server(
        self,
        name: str,
        url: Optional[str] = None,
        command: Optional[List[str]] = None,
        headers: Optional[Dict[str, str]] = None,
        transport: str = "auto",
        allow_private_network: bool = False,
    ) -> None:
        """
        Add an MCP server for tool discovery and execution.

        Args:
            name: Unique name for this MCP server
            url: URL for remote MCP server (SSE or HTTP)
            command: Command to start local MCP server (stdio)
            headers: Optional HTTP headers (for remote servers)
            transport: Transport type ("auto", "stdio", "sse", "http")

        Raises:
            ValueError: If invalid configuration
            MCPConnectionError: If connection fails

        Example:
            # Remote MCP server
            client.add_mcp_server(
                "github",
                url="https://api.github.com/mcp",
                headers={"Authorization": "Bearer <token>"}
            )

            # Local MCP server
            client.add_mcp_server(
                "database",
                command=["python", "db_mcp_server.py"]
            )
        """
        from .execution import _validate_server_name
        from .mcp import MCPClient
        from .mcp.exceptions import MCPError

        # Validate inputs
        name = _validate_server_name(name)
        if name in self._mcp_servers:
            raise ValueError(f"MCP server '{name}' already exists")

        if not url and not command:
            raise ValueError("Must provide either 'url' or 'command'")

        if url and command:
            raise ValueError("Cannot provide both 'url' and 'command'")

        mcp_client = None
        mcp_transport: Any
        try:
            # Create MCP client
            from ._version import __version__

            mcp_client = MCPClient(client_name="llmswap", client_version=__version__)

            # Connect based on transport type
            if command:
                # stdio transport (local server)
                mcp_client.connect_stdio(command)

            elif url:
                # Determine transport from URL or use specified
                if transport == "auto":
                    if "/events" in url or "sse" in url.lower():
                        transport = "sse"
                    else:
                        transport = "http"

                if transport == "sse":
                    from .mcp.transports import SSETransport

                    mcp_transport = SSETransport(
                        url,
                        headers=headers,
                        allow_private_network=allow_private_network,
                    )
                    mcp_client.transport = mcp_transport
                    mcp_transport.connect()
                    mcp_client._initialize()

                elif transport == "http":
                    from .mcp.transports import HTTPTransport

                    mcp_transport = HTTPTransport(
                        url,
                        headers=headers,
                        allow_private_network=allow_private_network,
                    )
                    mcp_client.transport = mcp_transport
                    mcp_transport.connect()
                    mcp_client._initialize()

                else:
                    raise ValueError(f"Invalid transport: {transport}")

            # Store MCP client
            self._mcp_servers[name] = mcp_client

            # Discover and register tools from this server
            self._discover_mcp_tools(name)

            self._mcp_enabled = True

        except MCPError:
            rejected = self._mcp_servers.pop(name, None) or mcp_client
            if rejected is not None:
                try:
                    rejected.close()
                except Exception as close_error:
                    logger.warning(
                        "Failed to close rejected MCP server %s (%s)",
                        name,
                        type(close_error).__name__,
                    )
            raise
        except Exception:
            rejected = self._mcp_servers.pop(name, None) or mcp_client
            if rejected is not None:
                try:
                    rejected.close()
                except Exception as close_error:
                    logger.warning(
                        "Failed to close rejected MCP server %s (%s)",
                        name,
                        type(close_error).__name__,
                    )
            raise MCPError(f"Failed to add MCP server '{name}'") from None

    def _discover_mcp_tools(self, server_name: str) -> None:
        """
        Discover tools from an MCP server and register them.

        Args:
            server_name: Name of the MCP server
        """
        from .execution import (
            MCPToolDefinition,
            _canonical_json,
            _CanonicalJSONLimitError,
        )
        from .mcp.exceptions import MCPError
        from .tools.schema import Tool

        mcp_client = self._mcp_servers.get(server_name)
        if not mcp_client:
            return

        try:
            mcp_tools = mcp_client.list_tools()
        except Exception:
            raise MCPError(
                f"Failed to discover tools from MCP server '{server_name}'"
            ) from None

        if len(mcp_tools) > self.MAX_MCP_DISCOVERED_TOOLS:
            raise MCPError("MCP discovery exceeded the tool limit")

        occupied_names = set(self._mcp_tools)
        suffix_counters: Dict[str, int] = {}
        pending_tools: Dict[str, Dict[str, Any]] = {}
        discovery_bytes = 0

        for index, mcp_tool in enumerate(mcp_tools):
            try:
                encoded_tool = _canonical_json(
                    mcp_tool,
                    "MCP tool",
                    max_bytes=self.MAX_MCP_TOOL_BYTES,
                ).encode("utf-8")
            except _CanonicalJSONLimitError:
                raise MCPError("MCP discovery contained an oversized tool") from None
            except (TypeError, ValueError, RecursionError):
                raise MCPError("MCP discovery contained an unmeasurable tool") from None
            if discovery_bytes + len(encoded_tool) > self.MAX_MCP_DISCOVERY_BYTES:
                raise MCPError("MCP discovery exceeded the byte limit")
            discovery_bytes += len(encoded_tool)

            try:
                tool_name = mcp_tool.get("name")
                if not isinstance(tool_name, str) or not tool_name.strip():
                    raise ValueError("missing tool name")

                registered_name = self._available_mcp_tool_name(
                    server_name,
                    tool_name,
                    occupied_names=occupied_names,
                    suffix_counters=suffix_counters,
                )
                execution_definition = MCPToolDefinition.from_mcp_tool(
                    server=server_name,
                    registered_name=registered_name,
                    raw_tool=mcp_tool,
                )
                input_schema = execution_definition.input_schema
                parameters = input_schema.get("properties", {})
                required = input_schema.get("required", [])
                if not isinstance(parameters, dict) or not isinstance(required, list):
                    raise ValueError("legacy provider tool shape is unsupported")
                tool = Tool(
                    name=registered_name,
                    description=execution_definition.description,
                    parameters=parameters,
                    required=required,
                    input_schema=input_schema,
                )
                pending_tools[registered_name] = {
                    "server": server_name,
                    "remote_name": tool_name,
                    "definition": tool,
                    "mcp_tool": json.loads(encoded_tool),
                    "execution_definition": execution_definition,
                }
                occupied_names.add(registered_name)
            except Exception as error:
                logger.warning(
                    "Skipped malformed MCP tool from %s at index %d (%s)",
                    server_name,
                    index,
                    type(error).__name__,
                )

        updated_tools = dict(self._mcp_tools)
        updated_tools.update(pending_tools)
        self._mcp_tools = updated_tools

    def _available_mcp_tool_name(
        self,
        server_name: str,
        remote_name: str,
        *,
        occupied_names: Optional[set] = None,
        suffix_counters: Optional[Dict[str, int]] = None,
    ) -> str:
        """Return a deterministic provider-safe alias without shadowing a tool."""
        occupied = set(self._mcp_tools) if occupied_names is None else occupied_names
        counters = {} if suffix_counters is None else suffix_counters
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
        suffix = counters.get(base, 2)
        while candidate in occupied:
            candidate = self._bounded_mcp_tool_name(f"{base}__{suffix}")
            suffix += 1
        counters[base] = suffix
        return candidate

    @staticmethod
    def _bounded_mcp_tool_name(name: str) -> str:
        """Fit an alias into the common 64-character provider limit."""
        if len(name) <= 64:
            return name
        digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]
        return f"{name[:51]}_{digest}"

    def _execute_mcp_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: Dict[str, Any],
        timeout: Optional[float] = None,
        expected_client=None,
    ) -> Any:
        """
        Execute a tool on an MCP server.

        Args:
            server_name: Name of MCP server
            tool_name: Name of tool to execute
            arguments: Tool arguments

        Returns:
            Tool execution result
        """
        from .mcp.exceptions import MCPError, MCPToolDeniedError

        mcp_client = self._mcp_servers.get(server_name)
        if not mcp_client:
            raise MCPError(f"MCP server '{server_name}' not found")
        if expected_client is not None:
            if mcp_client is not expected_client:
                raise MCPToolDeniedError(tool_name, "dispatch_target_changed")
            # Dispatch through the captured connection even if another thread
            # changes the registry after the identity check above.
            mcp_client = expected_client

        try:
            result = mcp_client.call_tool(tool_name, arguments, timeout=timeout)
            return result
        except Exception as error:
            raise MCPError(f"Tool execution failed ({type(error).__name__})") from None

    def prepare_mcp_tool_call(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        invocation_id: Optional[str] = None,
    ):
        """Create and validate an immutable MCP invocation without executing it."""
        from .execution import ExecutionGuard, MCPToolDefinition
        from .mcp.exceptions import MCPError

        if tool_name not in self._mcp_tools:
            raise MCPError(f"MCP tool '{tool_name}' not found")
        tool_info = self._mcp_tools[tool_name]
        server_client = getattr(self, "_mcp_servers", {}).get(tool_info["server"])
        if getattr(server_client, "tools_stale", False):
            from .mcp.exceptions import MCPToolDeniedError

            raise MCPToolDeniedError(tool_name, "tool_definition_stale")
        definition = tool_info.get("execution_definition")
        if definition is None:
            legacy = tool_info["definition"]
            definition = MCPToolDefinition.from_mcp_tool(
                server=tool_info["server"],
                registered_name=tool_name,
                raw_tool={
                    "name": tool_info["remote_name"],
                    "description": legacy.description,
                    "inputSchema": {
                        "type": "object",
                        "properties": legacy.parameters,
                        "required": legacy.required,
                        "additionalProperties": False,
                    },
                },
            )
        guard = getattr(self, "_execution_guard", None)
        if guard is None:
            guard = ExecutionGuard()
            self._execution_guard = guard
        return guard.prepare(definition, arguments, invocation_id=invocation_id)

    def execute_mcp_invocation(
        self,
        invocation,
        *,
        approved: bool = False,
        policy=None,
        approval_handler: Optional[Callable[[Any], bool]] = None,
        event_handler: Optional[Callable[[Any], None]] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        """Authorize and execute one previously prepared immutable invocation."""
        from .execution import ExecutionGuard
        from .mcp.exceptions import MCPToolDeniedError

        def definition_is_current() -> bool:
            current = self._mcp_tools.get(invocation.tool.registered_name)
            server_client = getattr(self, "_mcp_servers", {}).get(
                invocation.tool.server
            )
            current_definition = (
                current.get("execution_definition") if current else None
            )
            return bool(
                current is not None
                and not getattr(server_client, "tools_stale", False)
                and current["server"] == invocation.tool.server
                and current["remote_name"] == invocation.tool.remote_name
                and (
                    current_definition is None
                    or current_definition.definition_digest
                    == invocation.tool.definition_digest
                )
            )

        if not definition_is_current():
            raise MCPToolDeniedError(
                invocation.tool.registered_name, "tool_definition_changed"
            )

        server_registry = getattr(self, "_mcp_servers", None)
        track_server_identity = (
            isinstance(server_registry, dict)
            and invocation.tool.server in server_registry
        )
        expected_server_client = None
        if track_server_identity and isinstance(server_registry, dict):
            expected_server_client = server_registry.get(invocation.tool.server)

        guard = getattr(self, "_execution_guard", None)
        if guard is None:
            guard = ExecutionGuard()
            self._execution_guard = guard

        def dispatch(server, remote_name, args, call_timeout):
            current_servers = getattr(self, "_mcp_servers", None)
            if not definition_is_current() or (
                track_server_identity
                and (
                    not isinstance(current_servers, dict)
                    or current_servers.get(server) is not expected_server_client
                )
            ):
                raise MCPToolDeniedError(
                    invocation.tool.registered_name, "dispatch_target_changed"
                )
            if track_server_identity:
                return self._execute_mcp_tool(
                    server,
                    remote_name,
                    args,
                    timeout=call_timeout,
                    expected_client=expected_server_client,
                )
            return self._execute_mcp_tool(
                server, remote_name, args, timeout=call_timeout
            )

        return guard.execute(
            invocation,
            dispatch,
            policy=policy,
            approval_handler=approval_handler,
            approved=approved,
            event_handler=event_handler,
            timeout=timeout,
        )

    def execute_mcp_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        *,
        approved: bool = False,
        policy=None,
        approval_handler: Optional[Callable[[Any], bool]] = None,
        event_handler: Optional[Callable[[Any], None]] = None,
        invocation_id: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        """Validate, authorize, and execute one discovered MCP tool.

        ``approved=True`` remains as a one-call compatibility path. New code can
        pass an approval callback and deterministic policy; a hard policy denial
        can never be overridden by either approval mechanism.
        """
        invocation = self.prepare_mcp_tool_call(
            tool_name, arguments, invocation_id=invocation_id
        )
        return self.execute_mcp_invocation(
            invocation,
            approved=approved,
            policy=policy,
            approval_handler=approval_handler,
            event_handler=event_handler,
            timeout=timeout,
        )

    def list_mcp_servers(self) -> List[str]:
        """
        List all connected MCP servers.

        Returns:
            List of MCP server names
        """
        return list(self._mcp_servers.keys())

    def list_mcp_tools(self, server_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        List available MCP tools.

        Args:
            server_name: Optional server name to filter by

        Returns:
            List of tool definitions
        """
        tools = []

        for _tool_name, tool_info in self._mcp_tools.items():
            if server_name and tool_info["server"] != server_name:
                continue

            tool = tool_info["definition"]
            record = {
                "name": tool.name,
                "description": tool.description,
                "server": tool_info["server"],
                "parameters": tool.parameters,
                "required": tool.required,
            }
            execution_definition = tool_info.get("execution_definition")
            if execution_definition is not None:
                complete = execution_definition.to_dict()
                record.update(
                    {
                        "remoteName": complete["remoteName"],
                        "inputSchema": complete["inputSchema"],
                        "annotations": complete["annotations"],
                        "definitionDigest": complete["definitionDigest"],
                    }
                )
                if "outputSchema" in complete:
                    record["outputSchema"] = complete["outputSchema"]
                for key in ("title", "icons", "_meta"):
                    if key in complete:
                        record[key] = complete[key]
            tools.append(record)

        return tools

    def remove_mcp_server(self, name: str) -> None:
        """
        Remove an MCP server and its tools.

        Args:
            name: Name of MCP server to remove
        """
        if name not in self._mcp_servers:
            raise ValueError(f"MCP server '{name}' not found")

        # Close connection
        mcp_client = self._mcp_servers[name]
        try:
            mcp_client.close()
        except Exception as error:
            logger.warning(
                "Failed to close MCP server %s (%s)", name, type(error).__name__
            )

        # Remove server
        del self._mcp_servers[name]

        # Remove associated tools
        tools_to_remove = [
            tool_name
            for tool_name, tool_info in self._mcp_tools.items()
            if tool_info["server"] == name
        ]

        for tool_name in tools_to_remove:
            del self._mcp_tools[tool_name]

        # Disable MCP if no servers left
        if not self._mcp_servers:
            self._mcp_enabled = False

    def format_tool_results(
        self,
        tool_calls: List[Any],
        tool_results: List[Dict[str, Any]],
        original_response: Optional[LLMResponse] = None,
    ) -> List[Dict[str, Any]]:
        """
        Format tool results for conversation history based on current provider.

        Different providers require different message formats for tool results.
        This method handles the provider-specific formatting automatically.

        Args:
            tool_calls: Original tool calls from LLM response
            tool_results: Executed tool results as list of dicts with 'content' key
            original_response: Original LLM response (optional, used for some providers)

        Returns:
            List of messages to append to conversation history

        Example:
            tool_calls = response.tool_calls
            results = [{"content": execute_tool(tc)} for tc in tool_calls]
            messages = client.format_tool_results(tool_calls, results, response)
            conversation_history.extend(messages)
        """
        provider = self.get_current_provider()
        messages = []

        if provider == "anthropic":
            # Anthropic requires content blocks format
            # 1. Add assistant message with tool_use blocks
            raw_response = None
            if original_response:
                # Try to get raw_response from attribute or metadata
                if (
                    hasattr(original_response, "raw_response")
                    and original_response.raw_response
                ):
                    raw_response = original_response.raw_response
                elif (
                    hasattr(original_response, "metadata")
                    and original_response.metadata
                ):
                    raw_response = original_response.metadata.get("raw_response")

            if raw_response and hasattr(raw_response, "content"):
                messages.append({"role": "assistant", "content": raw_response.content})
            else:
                # Fallback: construct tool_use blocks manually
                tool_use_blocks = []
                for i, tool_call in enumerate(tool_calls):
                    if isinstance(tool_call, dict):
                        tool_use_blocks.append(
                            {
                                "type": "tool_use",
                                "id": tool_call.get("id", f"tool_{i}"),
                                "name": tool_call.get("name", "unknown"),
                                "input": tool_call.get("arguments", {}),
                            }
                        )
                    else:
                        tool_use_blocks.append(
                            {
                                "type": "tool_use",
                                "id": getattr(tool_call, "id", f"tool_{i}"),
                                "name": getattr(tool_call, "name", "unknown"),
                                "input": getattr(tool_call, "arguments", {}),
                            }
                        )

                messages.append({"role": "assistant", "content": tool_use_blocks})

            # 2. Add user message with tool_result blocks
            tool_result_blocks = []
            for i, (tool_call, result) in enumerate(zip(tool_calls, tool_results)):
                if isinstance(tool_call, dict):
                    tool_id = tool_call.get("id", f"tool_{i}")
                else:
                    tool_id = getattr(tool_call, "id", f"tool_{i}")

                result_content = (
                    result.get("content", result)
                    if isinstance(result, dict)
                    else result
                )

                tool_result_blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_id,
                        "content": str(result_content),
                    }
                )

            messages.append({"role": "user", "content": tool_result_blocks})

        elif provider in ["openai", "groq", "xai"]:
            # OpenAI-compatible format: tool role messages
            # 1. Add assistant message with tool_calls
            openai_tool_calls = []
            for i, tool_call in enumerate(tool_calls):
                if isinstance(tool_call, dict):
                    openai_tool_calls.append(tool_call)
                else:
                    # Convert ToolCall object to dict
                    import json

                    args_str = json.dumps(getattr(tool_call, "arguments", {}))
                    openai_tool_calls.append(
                        {
                            "id": getattr(tool_call, "id", f"call_{i}"),
                            "type": "function",
                            "function": {
                                "name": getattr(tool_call, "name", "unknown"),
                                "arguments": args_str,
                            },
                        }
                    )

            messages.append(
                {"role": "assistant", "content": None, "tool_calls": openai_tool_calls}
            )

            # 2. Add tool messages with results
            for i, (tool_call, result) in enumerate(zip(tool_calls, tool_results)):
                if isinstance(tool_call, dict):
                    tool_id = tool_call.get("id", f"call_{i}")
                else:
                    tool_id = getattr(tool_call, "id", f"call_{i}")

                result_content = (
                    result.get("content", result)
                    if isinstance(result, dict)
                    else result
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_id,
                        "content": str(result_content),
                    }
                )

        elif provider == "gemini":
            # Preserve the SDK response parts. Gemini 3 thought signatures are
            # attached to these parts and must survive a tool round-trip.
            raw_response = None
            metadata = getattr(original_response, "metadata", None)
            if isinstance(metadata, dict):
                raw_response = metadata.get("raw_response")
            if (
                raw_response
                and getattr(raw_response, "candidates", None)
                and getattr(raw_response.candidates[0], "content", None)
            ):
                messages.append(
                    {
                        "role": "model",
                        "parts": raw_response.candidates[0].content.parts,
                    }
                )
            else:
                function_calls = []
                for tool_call in tool_calls:
                    if isinstance(tool_call, dict):
                        name = tool_call.get("name", "unknown")
                        arguments = tool_call.get("arguments", {})
                        call_id = tool_call.get("id")
                    else:
                        name = getattr(tool_call, "name", "unknown")
                        arguments = getattr(tool_call, "arguments", {})
                        call_id = getattr(tool_call, "id", None)
                    function_call = {"name": name, "args": arguments}
                    if call_id:
                        function_call["id"] = call_id
                    function_calls.append({"function_call": function_call})
                messages.append({"role": "model", "parts": function_calls})

            # 2. Add function messages with results
            for tool_call, result in zip(tool_calls, tool_results):
                if isinstance(tool_call, dict):
                    tool_name = tool_call.get("name", "unknown")
                    tool_id = tool_call.get("id")
                else:
                    tool_name = getattr(tool_call, "name", "unknown")
                    tool_id = getattr(tool_call, "id", None)

                result_content = (
                    result.get("content", result)
                    if isinstance(result, dict)
                    else result
                )

                # Gemini expects object, not string
                if isinstance(result_content, str):
                    try:
                        import json

                        result_obj = json.loads(result_content)
                    except Exception:
                        result_obj = {"result": result_content}
                else:
                    result_obj = result_content

                function_response = {"name": tool_name, "response": result_obj}
                if tool_id:
                    function_response["id"] = tool_id
                messages.append(
                    {
                        "role": "user",
                        "parts": [{"function_response": function_response}],
                    }
                )

        else:
            # Unknown provider - use OpenAI format as fallback
            import json

            openai_tool_calls = []
            for i, tool_call in enumerate(tool_calls):
                if isinstance(tool_call, dict):
                    openai_tool_calls.append(tool_call)
                else:
                    args_str = json.dumps(getattr(tool_call, "arguments", {}))
                    openai_tool_calls.append(
                        {
                            "id": getattr(tool_call, "id", f"call_{i}"),
                            "type": "function",
                            "function": {
                                "name": getattr(tool_call, "name", "unknown"),
                                "arguments": args_str,
                            },
                        }
                    )

            messages.append(
                {"role": "assistant", "content": None, "tool_calls": openai_tool_calls}
            )

            for i, (tool_call, result) in enumerate(zip(tool_calls, tool_results)):
                if isinstance(tool_call, dict):
                    tool_id = tool_call.get("id", f"call_{i}")
                else:
                    tool_id = getattr(tool_call, "id", f"call_{i}")

                result_content = (
                    result.get("content", result)
                    if isinstance(result, dict)
                    else result
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_id,
                        "content": str(result_content),
                    }
                )

        return messages
