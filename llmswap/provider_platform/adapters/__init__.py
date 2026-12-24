"""Protocol adapters for the provider platform.

The adapters remain an internal v6 platform surface until existing-provider
compatibility migration is complete.
"""

from .base import (
    AdapterError,
    AsyncProtocolAdapter,
    AsyncRequestTransport,
    AsyncStreamingTransport,
    AsyncStreamResponse,
    SyncProtocolAdapter,
    SyncRequestTransport,
    SyncStreamingTransport,
    SyncStreamResponse,
)
from .openai_compatible import (
    AsyncOpenAICompatibleAdapter,
    OpenAICompatibleConfig,
    SyncOpenAICompatibleAdapter,
)

__all__ = [
    "AdapterError",
    "AsyncOpenAICompatibleAdapter",
    "AsyncProtocolAdapter",
    "AsyncRequestTransport",
    "AsyncStreamResponse",
    "AsyncStreamingTransport",
    "OpenAICompatibleConfig",
    "SyncOpenAICompatibleAdapter",
    "SyncProtocolAdapter",
    "SyncRequestTransport",
    "SyncStreamResponse",
    "SyncStreamingTransport",
]
