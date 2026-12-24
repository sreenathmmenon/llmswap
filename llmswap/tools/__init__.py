"""
Universal tool calling support for llmswap.

This module provides tool/function calling capabilities that work across
all LLM providers.
"""

from .response import EnhancedResponse, ToolCall, create_enhanced_response
from .schema import Tool

__all__ = ["EnhancedResponse", "Tool", "ToolCall", "create_enhanced_response"]
