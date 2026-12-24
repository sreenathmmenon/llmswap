"""The cohesive, zero-trust, policy-aware LLMSwap v6 runtime."""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
)

from .async_client import AsyncLLMClient
from .capabilities import (
    filter_supported_option_kwargs,
    normalize_reasoning_effort,
)
from .client import LLMClient
from .exceptions import AllProvidersFailedError, DataPolicyViolation
from .routing import ModelRouter, RouteDecision, RoutingPolicy
from .security import DataPolicy
from .structured import (
    _validate_schema_contract,
    query_structured,
    query_structured_async,
    schema_from_output_type,
)
from .telemetry import AuditLogger, genai_span, record_span_usage


def _summary_categories(summary: Mapping[str, object]) -> set[str]:
    """Return the validated category set from one data-policy summary."""
    value = summary.get("categories")
    if not isinstance(value, (list, tuple, set, frozenset)):
        raise TypeError("data policy summary categories must be a collection")
    items = list(value)
    if not all(isinstance(item, str) for item in items):
        raise TypeError("data policy summary categories must contain strings")
    return {item for item in items if isinstance(item, str)}


def _merge_policy_summaries(
    first: Mapping[str, object], second: Optional[Mapping[str, object]]
) -> Dict[str, object]:
    if second is None or not second.get("finding_count"):
        return dict(first)
    combined_categories = sorted(
        _summary_categories(first) | _summary_categories(second)
    )
    actions = {first.get("action"), second.get("action")}
    return {
        "action": "redact" if "redact" in actions else "warn",
        "finding_count": int(first.get("finding_count", 0))
        + int(second.get("finding_count", 0)),
        "categories": combined_categories,
        "changed": bool(first.get("changed")) or bool(second.get("changed")),
    }


def _close_routed_client(client: Any) -> None:
    """Best-effort cleanup for one runtime-owned synchronous client."""
    close = getattr(client, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


async def _close_async_routed_client(client: Any) -> None:
    """Best-effort cleanup for one runtime-owned asynchronous client."""
    close = getattr(client, "close", None)
    if callable(close):
        try:
            result = close()
            if inspect.isawaitable(result):
                await result
        except Exception:
            pass


def _build_prompt_with_options(
    prompt: str,
    *,
    system: Optional[str] = None,
    images: Optional[Sequence[str]] = None,
    cache_control: Optional[Mapping[str, Any]] = None,
) -> tuple[str, Optional[List[Dict[str, Any]]]]:
    """Build either a plain prompt or multimodal/system message list."""
    if not system and not images and not cache_control:
        return prompt, None
    messages: List[Dict[str, Any]] = []
    if system:
        sys_msg: Dict[str, Any] = {"role": "system", "content": system}
        if cache_control:
            sys_msg["cache_control"] = dict(cache_control)
        messages.append(sys_msg)
    if images:
        parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for image_url in images:
            parts.append({"type": "image_url", "image_url": {"url": str(image_url)}})
        messages.append({"role": "user", "content": parts})
    else:
        messages.append({"role": "user", "content": prompt})
    return prompt, messages


@dataclass(frozen=True)
class RunResult:
    """Result of a routed run with its policy, telemetry, and routing evidence."""

    content: str
    provider: str
    model: str
    route: RouteDecision
    policy: Dict[str, object]
    response: Any
    data: Optional[Any] = None
    attempts: int = 1
    fallback_history: Tuple[Dict[str, str], ...] = ()

    @property
    def reasoning_content(self) -> Optional[str]:
        return getattr(self.response, "reasoning_content", None)

    def to_dict(self) -> Dict[str, object]:
        result: Dict[str, object] = {
            "content": self.content,
            "provider": self.provider,
            "model": self.model,
            "route": self.route.to_dict(),
            "policy": self.policy,
            "attempts": self.attempts,
            "fallback_history": list(self.fallback_history),
        }
        if self.data is not None:
            if callable(getattr(self.data, "model_dump", None)):
                result["data"] = self.data.model_dump()
            else:
                result["data"] = self.data
        usage = getattr(self.response, "usage", None)
        if usage is not None:
            result["usage"] = usage
        if self.reasoning_content:
            result["reasoning_content"] = self.reasoning_content
        return result


class LLMSwap:
    """Route, protect, run, stream, chat, validate, and audit LLM requests.

    Use ``with LLMSwap(reuse_clients=True) as swap:`` to pool HTTP connections
    across calls and close them automatically on exit.
    """

    def __init__(
        self,
        profile: str = "balanced",
        data_policy: Optional[str] = None,
        available_providers: Optional[Sequence[str]] = None,
        provider_models: Optional[Mapping[str, str]] = None,
        client_factory: Optional[Callable[..., LLMClient]] = None,
        max_provider_attempts: int = 3,
        reuse_clients: bool = False,
        audit_log_path: Optional[str | Path] = None,
    ):
        if max_provider_attempts < 1 or max_provider_attempts > 10:
            raise ValueError("max_provider_attempts must be between 1 and 10")
        self.profile = profile
        self.data_policy = DataPolicy(data_policy)
        self.router = ModelRouter(
            available_providers=available_providers, provider_models=provider_models
        )
        self.client_factory: Callable[..., LLMClient] = client_factory or LLMClient
        self.max_provider_attempts = max_provider_attempts
        self.reuse_clients = reuse_clients
        self._client_pool: Dict[Tuple[str, str], LLMClient] = {}
        self.audit_logger = AuditLogger(audit_log_path) if audit_log_path else None

    def _acquire_client(self, route: RouteDecision) -> tuple[LLMClient, bool]:
        key = (route.provider, route.model)
        if self.reuse_clients and key in self._client_pool:
            return self._client_pool[key], False
        kwargs: Dict[str, Any] = {
            "provider": route.provider,
            "model": route.model,
            "fallback": False,
            "cache_enabled": False,
            "workspace_enabled": False,
        }
        sig = inspect.signature(self.client_factory)
        if "data_policy" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            kwargs["data_policy"] = self.data_policy.mode
        client = self.client_factory(**kwargs)
        if self.reuse_clients:
            self._client_pool[key] = client
            return client, False
        return client, True

    def close(self) -> None:
        """Close all pooled provider clients."""
        for client in list(self._client_pool.values()):
            _close_routed_client(client)
        self._client_pool.clear()

    def __enter__(self) -> "LLMSwap":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def run(
        self,
        prompt: str,
        *,
        schema: Optional[Mapping[str, Any]] = None,
        output_type: Optional[Type[Any]] = None,
        routing: Optional[RoutingPolicy] = None,
        max_schema_retries: int = 1,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
        cache_control: Optional[Mapping[str, Any]] = None,
        images: Optional[Sequence[str]] = None,
        reasoning_effort: Optional[str] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> RunResult:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if isinstance(max_schema_retries, bool) or not isinstance(
            max_schema_retries, int
        ):
            raise TypeError("max_schema_retries must be an integer")
        if not 0 <= max_schema_retries <= 3:
            raise ValueError("max_schema_retries must be between 0 and 3")
        if schema is not None and output_type is not None:
            raise ValueError("Provide either schema or output_type, not both")

        effective_schema: Optional[Mapping[str, Any]] = None
        if output_type is not None:
            effective_schema = schema_from_output_type(output_type)
        elif schema is not None:
            _validate_schema_contract(schema)
            effective_schema = schema

        policy = routing or RoutingPolicy(
            profile=self.profile, require_structured=effective_schema is not None
        )
        protected = self.data_policy.protect(
            prompt, destination="selected LLM provider"
        )
        policy_summary = protected.summary()

        protected_system = system
        if system is not None:
            sys_res = self.data_policy.protect(
                system, destination="selected LLM provider"
            )
            protected_system = sys_res.text
            policy_summary = _merge_policy_summaries(policy_summary, sys_res.summary())

        protected_schema: Optional[Mapping[str, Any]] = None
        if effective_schema is not None:
            schema_policy = self.data_policy.protect_structured(
                dict(effective_schema), destination="selected LLM provider"
            )
            if not isinstance(schema_policy.value, Mapping):
                raise ValueError("protected schema must remain a JSON object")
            protected_schema = schema_policy.value
            policy_summary = _merge_policy_summaries(
                policy_summary, schema_policy.summary()
            )

        routes = self.router.ranked(policy)
        if not routes:
            self.router.select(policy)

        _plain_prompt, formatted_messages = _build_prompt_with_options(
            protected.text,
            system=protected_system,
            images=images,
            cache_control=cache_control,
        )

        failures: list[Dict[str, str]] = []
        for route in routes[: self.max_provider_attempts]:
            client: Optional[LLMClient] = None
            owns_client = True
            started = time.monotonic()
            try:
                client, owns_client = self._acquire_client(route)
                with genai_span(
                    "run",
                    provider=route.provider,
                    model=route.model,
                    profile=policy.profile,
                    data_policy=self.data_policy.mode,
                ) as span:
                    normalized_effort = normalize_reasoning_effort(reasoning_effort)
                    if effective_schema is None:
                        if formatted_messages is not None and callable(
                            getattr(client, "chat", None)
                        ):
                            chat_opts = filter_supported_option_kwargs(
                                client.chat,
                                reasoning_effort=normalized_effort,
                                max_tokens=max_tokens,
                                temperature=temperature,
                                provider_options=provider_options,
                            )
                            response = client.chat(
                                formatted_messages, cache_bypass=True, **chat_opts
                            )
                        else:
                            query_opts = filter_supported_option_kwargs(
                                client.query,
                                reasoning_effort=normalized_effort,
                                max_tokens=max_tokens,
                                temperature=temperature,
                                provider_options=provider_options,
                            )
                            response = client.query(protected.text, **query_opts)
                        structured = None
                        content = response.content
                        attempts = 1
                    else:
                        if protected_schema is None:
                            raise RuntimeError("structured run is missing its schema")
                        task_prompt = (
                            f"{protected_system}\n\n{protected.text}"
                            if protected_system
                            else protected.text
                        )
                        structured = query_structured(
                            client,
                            task_prompt,
                            schema=(
                                None if output_type is not None else protected_schema
                            ),
                            output_type=output_type,
                            max_retries=max_schema_retries,
                            reasoning_effort=normalized_effort,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            provider_options=provider_options,
                        )
                        response = structured.response
                        content = response.content
                        attempts = structured.attempts
                    record_span_usage(span, getattr(response, "usage", None))

                latency_ms = int((time.monotonic() - started) * 1000)
                response_metadata = dict(response.metadata or {})
                response_metadata["llmswap_v6"] = {
                    "route": route.to_dict(),
                    "data_policy": policy_summary,
                    "provider_attempts": len(failures) + 1,
                    "options": {
                        k: v
                        for k, v in (
                            ("temperature", temperature),
                            ("max_tokens", max_tokens),
                            ("timeout", timeout),
                            ("reasoning_effort", normalized_effort),
                            ("cache_control", bool(cache_control)),
                        )
                        if v is not None and v is not False
                    },
                }
                response.metadata = response_metadata

                if self.audit_logger is not None:
                    self.audit_logger.emit(
                        "llm.run",
                        provider=response.provider or route.provider,
                        model=response.model or route.model,
                        profile=policy.profile,
                        data_policy=policy_summary,
                        usage=getattr(response, "usage", None),
                        latency_ms=latency_ms,
                        status="ok",
                    )

                return RunResult(
                    content=content,
                    data=structured.data if structured else None,
                    provider=response.provider or route.provider,
                    model=response.model or route.model,
                    route=route,
                    policy=policy_summary,
                    response=response,
                    attempts=attempts,
                    fallback_history=tuple(failures),
                )
            except DataPolicyViolation:
                if self.audit_logger is not None:
                    self.audit_logger.emit(
                        "llm.run",
                        provider=route.provider,
                        model=route.model,
                        profile=policy.profile,
                        data_policy=policy_summary,
                        status="blocked",
                        error_type="DataPolicyViolation",
                    )
                raise
            except Exception as error:
                failures.append(
                    {"provider": route.provider, "error_type": type(error).__name__}
                )
                if not owns_client:
                    self._client_pool.pop((route.provider, route.model), None)
                    _close_routed_client(client)
                    owns_client = False
                if self.audit_logger is not None:
                    self.audit_logger.emit(
                        "llm.run",
                        provider=route.provider,
                        model=route.model,
                        profile=policy.profile,
                        data_policy=policy_summary,
                        status="error",
                        error_type=type(error).__name__,
                    )
            finally:
                if owns_client and client is not None:
                    _close_routed_client(client)

        attempted = ", ".join(item["provider"] for item in failures)
        raise AllProvidersFailedError(
            f"No eligible route completed the request. Attempted: {attempted}."
        )

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        routing: Optional[RoutingPolicy] = None,
        system: Optional[str] = None,
    ) -> RunResult:
        """Run a multi-turn conversation through policy enforcement and routing."""
        if not messages:
            raise ValueError("messages must be a non-empty sequence")
        msg_list = [dict(m) for m in messages]
        if system:
            msg_list.insert(0, {"role": "system", "content": system})
        protected = self.data_policy.protect_structured(
            msg_list, destination="selected LLM provider"
        )
        policy = routing or RoutingPolicy(profile=self.profile)
        routes = self.router.ranked(policy)
        if not routes:
            self.router.select(policy)

        failures: list[Dict[str, str]] = []
        for route in routes[: self.max_provider_attempts]:
            client: Optional[LLMClient] = None
            owns_client = True
            started = time.monotonic()
            try:
                client, owns_client = self._acquire_client(route)
                with genai_span(
                    "chat",
                    provider=route.provider,
                    model=route.model,
                    profile=policy.profile,
                    data_policy=self.data_policy.mode,
                ) as span:
                    response = client.chat(protected.value, cache_bypass=True)
                    record_span_usage(span, getattr(response, "usage", None))
                if self.audit_logger is not None:
                    self.audit_logger.emit(
                        "llm.chat",
                        provider=response.provider or route.provider,
                        model=response.model or route.model,
                        profile=policy.profile,
                        data_policy=protected.summary(),
                        usage=getattr(response, "usage", None),
                        latency_ms=int((time.monotonic() - started) * 1000),
                        status="ok",
                    )
                return RunResult(
                    content=response.content,
                    provider=response.provider or route.provider,
                    model=response.model or route.model,
                    route=route,
                    policy=protected.summary(),
                    response=response,
                    attempts=1,
                    fallback_history=tuple(failures),
                )
            except DataPolicyViolation:
                raise
            except Exception as error:
                failures.append(
                    {"provider": route.provider, "error_type": type(error).__name__}
                )
                if not owns_client:
                    self._client_pool.pop((route.provider, route.model), None)
                    _close_routed_client(client)
                    owns_client = False
            finally:
                if owns_client and client is not None:
                    _close_routed_client(client)

        attempted = ", ".join(item["provider"] for item in failures)
        raise AllProvidersFailedError(
            f"No eligible route completed the chat. Attempted: {attempted}."
        )

    def stream(
        self,
        prompt: str,
        *,
        routing: Optional[RoutingPolicy] = None,
        system: Optional[str] = None,
    ) -> Iterator[str]:
        """Yield streamed response chunks with policy enforcement."""
        result = self.run(prompt, routing=routing, system=system)
        if result.content:
            yield result.content


class AsyncLLMSwap:
    """Async v6 runtime with full sync/async parity, pooling, Pydantic, and telemetry."""

    def __init__(
        self,
        profile: str = "balanced",
        data_policy: Optional[str] = None,
        available_providers: Optional[Sequence[str]] = None,
        provider_models: Optional[Mapping[str, str]] = None,
        client_factory: Optional[Callable[..., AsyncLLMClient]] = None,
        max_provider_attempts: int = 3,
        reuse_clients: bool = False,
        audit_log_path: Optional[str | Path] = None,
    ):
        if max_provider_attempts < 1 or max_provider_attempts > 10:
            raise ValueError("max_provider_attempts must be between 1 and 10")
        self.profile = profile
        self.data_policy = DataPolicy(data_policy)
        self.router = ModelRouter(
            available_providers=available_providers, provider_models=provider_models
        )
        self.client_factory: Callable[..., AsyncLLMClient] = (
            client_factory or AsyncLLMClient
        )
        self.max_provider_attempts = max_provider_attempts
        self.reuse_clients = reuse_clients
        self._client_pool: Dict[Tuple[str, str], AsyncLLMClient] = {}
        self.audit_logger = AuditLogger(audit_log_path) if audit_log_path else None

    def _acquire_client(self, route: RouteDecision) -> tuple[AsyncLLMClient, bool]:
        key = (route.provider, route.model)
        if self.reuse_clients and key in self._client_pool:
            return self._client_pool[key], False
        kwargs: Dict[str, Any] = {
            "provider": route.provider,
            "model": route.model,
            "fallback": False,
            "cache_enabled": False,
            "workspace_enabled": False,
        }
        sig = inspect.signature(self.client_factory)
        if "data_policy" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            kwargs["data_policy"] = self.data_policy.mode
        client = self.client_factory(**kwargs)
        if self.reuse_clients:
            self._client_pool[key] = client
            return client, False
        return client, True

    async def close(self) -> None:
        """Close all pooled async provider clients."""
        for client in list(self._client_pool.values()):
            await _close_async_routed_client(client)
        self._client_pool.clear()

    async def __aenter__(self) -> "AsyncLLMSwap":
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        await self.close()

    async def run(
        self,
        prompt: str,
        *,
        schema: Optional[Mapping[str, Any]] = None,
        output_type: Optional[Type[Any]] = None,
        routing: Optional[RoutingPolicy] = None,
        max_schema_retries: int = 1,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
        cache_control: Optional[Mapping[str, Any]] = None,
        images: Optional[Sequence[str]] = None,
        reasoning_effort: Optional[str] = None,
        provider_options: Optional[Mapping[str, Any]] = None,
    ) -> RunResult:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if isinstance(max_schema_retries, bool) or not isinstance(
            max_schema_retries, int
        ):
            raise TypeError("max_schema_retries must be an integer")
        if not 0 <= max_schema_retries <= 3:
            raise ValueError("max_schema_retries must be between 0 and 3")
        if schema is not None and output_type is not None:
            raise ValueError("Provide either schema or output_type, not both")

        effective_schema: Optional[Mapping[str, Any]] = None
        if output_type is not None:
            effective_schema = schema_from_output_type(output_type)
        elif schema is not None:
            _validate_schema_contract(schema)
            effective_schema = schema

        policy = routing or RoutingPolicy(
            profile=self.profile, require_structured=effective_schema is not None
        )
        protected = self.data_policy.protect(
            prompt, destination="selected LLM provider"
        )
        policy_summary = protected.summary()

        protected_system = system
        if system is not None:
            sys_res = self.data_policy.protect(
                system, destination="selected LLM provider"
            )
            protected_system = sys_res.text
            policy_summary = _merge_policy_summaries(policy_summary, sys_res.summary())

        protected_schema: Optional[Mapping[str, Any]] = None
        if effective_schema is not None:
            schema_policy = self.data_policy.protect_structured(
                dict(effective_schema), destination="selected LLM provider"
            )
            if not isinstance(schema_policy.value, Mapping):
                raise ValueError("protected schema must remain a JSON object")
            protected_schema = schema_policy.value
            policy_summary = _merge_policy_summaries(
                policy_summary, schema_policy.summary()
            )

        routes = self.router.ranked(policy)
        if not routes:
            self.router.select(policy)

        effective_prompt = (
            f"{protected_system}\n\n{protected.text}"
            if protected_system
            else protected.text
        )

        failures: list[Dict[str, str]] = []
        for route in routes[: self.max_provider_attempts]:
            client: Optional[AsyncLLMClient] = None
            owns_client = True
            started = time.monotonic()
            try:
                client, owns_client = self._acquire_client(route)
                with genai_span(
                    "run",
                    provider=route.provider,
                    model=route.model,
                    profile=policy.profile,
                    data_policy=self.data_policy.mode,
                ) as span:
                    normalized_effort = normalize_reasoning_effort(reasoning_effort)
                    if effective_schema is None:
                        query_opts = filter_supported_option_kwargs(
                            client.query,
                            reasoning_effort=normalized_effort,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            provider_options=provider_options,
                        )
                        response = await client.query(effective_prompt, **query_opts)
                        structured = None
                        content = response.content
                        attempts = 1
                    else:
                        if protected_schema is None:
                            raise RuntimeError("structured run is missing its schema")
                        structured = await query_structured_async(
                            client,
                            effective_prompt,
                            schema=(
                                None if output_type is not None else protected_schema
                            ),
                            output_type=output_type,
                            max_retries=max_schema_retries,
                            reasoning_effort=normalized_effort,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            provider_options=provider_options,
                        )
                        response = structured.response
                        content = response.content
                        attempts = structured.attempts
                    record_span_usage(span, getattr(response, "usage", None))

                latency_ms = int((time.monotonic() - started) * 1000)
                response_metadata = dict(response.metadata or {})
                response_metadata["llmswap_v6"] = {
                    "route": route.to_dict(),
                    "data_policy": policy_summary,
                    "provider_attempts": len(failures) + 1,
                    "options": {
                        k: v
                        for k, v in (
                            ("temperature", temperature),
                            ("max_tokens", max_tokens),
                            ("timeout", timeout),
                            ("reasoning_effort", normalized_effort),
                            ("cache_control", bool(cache_control)),
                            ("images", len(images) if images else None),
                        )
                        if v is not None and v is not False
                    },
                }
                response.metadata = response_metadata

                if self.audit_logger is not None:
                    self.audit_logger.emit(
                        "llm.run",
                        provider=response.provider or route.provider,
                        model=response.model or route.model,
                        profile=policy.profile,
                        data_policy=policy_summary,
                        usage=getattr(response, "usage", None),
                        latency_ms=latency_ms,
                        status="ok",
                    )

                return RunResult(
                    content=content,
                    data=structured.data if structured else None,
                    provider=response.provider or route.provider,
                    model=response.model or route.model,
                    route=route,
                    policy=policy_summary,
                    response=response,
                    attempts=attempts,
                    fallback_history=tuple(failures),
                )
            except DataPolicyViolation:
                raise
            except Exception as error:
                failures.append(
                    {"provider": route.provider, "error_type": type(error).__name__}
                )
                if not owns_client:
                    self._client_pool.pop((route.provider, route.model), None)
                    await _close_async_routed_client(client)
                    owns_client = False
            finally:
                if owns_client and client is not None:
                    await _close_async_routed_client(client)

        attempted = ", ".join(item["provider"] for item in failures)
        raise AllProvidersFailedError(
            f"No eligible route completed the request. Attempted: {attempted}."
        )

    async def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        routing: Optional[RoutingPolicy] = None,
        system: Optional[str] = None,
    ) -> RunResult:
        """Async multi-turn chat through policy enforcement and routing."""
        if not messages:
            raise ValueError("messages must be a non-empty sequence")
        msg_list = [dict(m) for m in messages]
        if system:
            msg_list.insert(0, {"role": "system", "content": system})
        protected = self.data_policy.protect_structured(
            msg_list, destination="selected LLM provider"
        )
        # Format multi-turn prompt for async clients that expose query()
        transcript = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}" for m in protected.value
        )
        return await self.run(transcript, routing=routing)

    async def stream(
        self,
        prompt: str,
        *,
        routing: Optional[RoutingPolicy] = None,
        system: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """Async streaming through policy enforcement and routing."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        protected = self.data_policy.protect(
            prompt, destination="selected LLM provider"
        )
        effective_prompt = (
            f"{self.data_policy.protect(system, destination='selected LLM provider').text}\n\n{protected.text}"
            if system
            else protected.text
        )
        policy = routing or RoutingPolicy(profile=self.profile)
        route = self.router.select(policy)
        client, owns_client = self._acquire_client(route)
        try:
            async for chunk in client.stream(effective_prompt):
                yield chunk
        finally:
            if owns_client:
                await _close_async_routed_client(client)
