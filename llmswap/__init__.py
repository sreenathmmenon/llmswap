"""
llmswap: Simple interface for any LLM provider

Use any LLM provider with one simple interface.
Perfect for chatbots, applications, and scripts.

Basic usage:
    from llmswap import LLMClient

    client = LLMClient()  # Auto-detects provider
    response = client.query("Hello, world!")
    print(response.content)

Advanced usage:
    # Specify provider
    client = LLMClient(provider="anthropic")

    # Switch providers
    client.set_provider("openai")

    # With custom model or logical tier alias
    client = LLMClient(provider="anthropic", model="claude-sonnet-5-6")
"""

from ._version import __version__ as __version__

__author__ = "Sreenath Menon"
__description__ = "Lightweight Python SDK and CLI to call, swap, compare, and secure 15+ LLM providers and MCP tools in-process (no proxy)."

from .async_client import AsyncLLMClient
from .best_answer import (
    BestAnswerResult,
    CandidateAnswer,
    ModelTarget,
    synthesize_best_answer,
)
from .cache import InMemoryCache
from .capabilities import (
    RequestOptions,
    normalize_reasoning_effort,
)
from .catalog import (
    ModelCapabilities,
    ModelLifecycleInfo,
    check_model_lifecycle,
    discover_provider_models,
    list_catalog_models,
    resolve_model_alias,
    resolve_model_capabilities,
    sync_catalog,
)
from .client import LLMClient
from .exceptions import (
    AllProvidersFailedError,
    AuthenticationError,
    BestAnswerError,
    ConfigurationError,
    CrossProviderSharingError,
    DataPolicyViolation,
    InvalidRequestError,
    LLMSwapError,
    ProviderError,
    QuotaExceededError,
    RateLimitError,
    RoutingError,
    StructuredOutputError,
    TimeoutError,
)
from .execution import (
    ExecutionAction,
    ExecutionDecision,
    ExecutionEvent,
    ExecutionEventType,
    ExecutionGuard,
    ExecutionLimits,
    MCPToolDefinition,
    RequireApprovalPolicy,
    RuleBasedExecutionPolicy,
    ToolInvocation,
)
from .mcp.guard import GuardedMCPSession, guard_mcp_session
from .mcp.sandbox import SandboxPolicy
from .mcp.streamable_http import connect_streamable_http
from .response import LLMResponse
from .routing import ModelRouter, RouteDecision, RoutingPolicy
from .runtime import AsyncLLMSwap, LLMSwap, RunResult
from .security import (
    DataPolicy,
    DataPolicyWarning,
    ProtectionResult,
    SensitiveFinding,
    StructuredProtectionResult,
    wrap_untrusted_tool_output,
)
from .shadow import (
    ShadowCaseResult,
    ShadowEvalReport,
    ShadowSample,
    load_shadow_dataset,
    run_shadow_eval,
)
from .structured import (
    StructuredResult,
    query_structured,
    query_structured_async,
    validate_json,
)
from .telemetry import AuditLogger, genai_span
from .tools import EnhancedResponse, Tool, ToolCall

__all__ = [
    "AllProvidersFailedError",
    "AsyncLLMClient",
    "AsyncLLMSwap",
    "AuditLogger",
    "AuthenticationError",
    "BestAnswerError",
    "BestAnswerResult",
    "CandidateAnswer",
    "ConfigurationError",
    "CrossProviderSharingError",
    "DataPolicy",
    "DataPolicyViolation",
    "DataPolicyWarning",
    "EnhancedResponse",
    "ExecutionAction",
    "ExecutionDecision",
    "ExecutionEvent",
    "ExecutionEventType",
    "ExecutionGuard",
    "ExecutionLimits",
    "GuardedMCPSession",
    "InMemoryCache",
    "InvalidRequestError",
    "LLMClient",
    "LLMResponse",
    "LLMSwap",
    "LLMSwapError",
    "MCPToolDefinition",
    "ModelCapabilities",
    "ModelLifecycleInfo",
    "ModelRouter",
    "ModelTarget",
    "ProtectionResult",
    "ProviderError",
    "QuotaExceededError",
    "RateLimitError",
    "RequestOptions",
    "RequireApprovalPolicy",
    "RouteDecision",
    "RoutingError",
    "RoutingPolicy",
    "RuleBasedExecutionPolicy",
    "RunResult",
    "SandboxPolicy",
    "SensitiveFinding",
    "ShadowCaseResult",
    "ShadowEvalReport",
    "ShadowSample",
    "StructuredOutputError",
    "StructuredProtectionResult",
    "StructuredResult",
    "TimeoutError",
    "Tool",
    "ToolCall",
    "ToolInvocation",
    "check_model_lifecycle",
    "connect_streamable_http",
    "discover_provider_models",
    "genai_span",
    "guard_mcp_session",
    "list_catalog_models",
    "load_shadow_dataset",
    "normalize_reasoning_effort",
    "query_structured",
    "query_structured_async",
    "resolve_model_alias",
    "resolve_model_capabilities",
    "run_shadow_eval",
    "sync_catalog",
    "synthesize_best_answer",
    "validate_json",
    "wrap_untrusted_tool_output",
]
