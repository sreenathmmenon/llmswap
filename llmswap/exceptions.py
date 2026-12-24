"""Exception classes for llmswap."""

from typing import Any, Dict, Optional


class LLMSwapError(Exception):
    """Base exception for llmswap."""


class ProviderError(LLMSwapError):
    """Exception raised when a provider fails."""

    def __init__(
        self,
        provider: str,
        message: str,
        error_type: str = "unknown",
        status_code: Optional[int] = None,
        context: Optional[Dict[str, Any]] = None,
    ):
        self.provider = provider
        self.error_type = error_type
        self.safe_message = message
        self.status_code = status_code
        self.context = context or {}
        super().__init__(f"Provider '{provider}' error: {message}")

    def __str__(self):
        """Enhanced error message with helpful context."""
        msg = f"\n❌ {self.error_type.replace('_', ' ').title()} ({self.provider})\n"
        msg += f"   {self.safe_message}\n"

        # Add helpful hints based on error type
        if self.error_type == "rate_limit":
            msg += "\n💡 Quick fixes:\n"
            msg += "   • Wait a few seconds and retry\n"
            msg += "   • Switch provider: client.set_provider('openai')\n"
            msg += "   • Enable fallback: LLMClient(fallback=True)\n"
        elif self.error_type == "authentication":
            try:
                from .provider_registry import get_provider_credential_env_keys

                credential_keys = get_provider_credential_env_keys(self.provider)
            except (ImportError, KeyError):
                credential_keys = (f"{self.provider.upper()}_API_KEY",)
            alternate = (
                f" (or {', '.join(credential_keys[1:])})"
                if len(credential_keys) > 1
                else ""
            )
            msg += "\n💡 Fix authentication:\n"
            msg += (
                f"   • Set API key: export {credential_keys[0]}=your-key{alternate}\n"
            )
            msg += (
                f"   • Or: LLMClient(provider='{self.provider}', api_key='your-key')\n"
            )
        elif self.error_type == "timeout":
            msg += "\n💡 Try:\n"
            msg += "   • Retry the request\n"
            msg += "   • Use a different model\n"
            msg += "   • Reduce prompt length\n"

        return msg


class RateLimitError(ProviderError):
    """Exception raised when rate limit is exceeded."""

    def __init__(
        self,
        provider: str,
        message: Optional[str] = None,
        retry_after: Optional[int] = None,
    ):
        msg = message or "Rate limit exceeded"
        if retry_after:
            msg += f". Retry after {retry_after} seconds"
        super().__init__(provider, msg, error_type="rate_limit")
        self.retry_after = retry_after


class AuthenticationError(ProviderError):
    """Exception raised for authentication failures."""

    def __init__(
        self,
        provider: str,
        message: Optional[str] = None,
        status_code: Optional[int] = None,
    ):
        msg = message or "Authentication failed. Check your API key"
        super().__init__(
            provider,
            msg,
            error_type="authentication",
            status_code=status_code,
        )


class TimeoutError(ProviderError):
    """Exception raised when request times out."""

    def __init__(self, provider: str, message: Optional[str] = None):
        msg = message or "Request timed out"
        super().__init__(provider, msg, error_type="timeout")


class InvalidRequestError(ProviderError):
    """Exception raised for invalid requests."""

    def __init__(self, provider: str, message: str):
        super().__init__(provider, message, error_type="invalid_request")


class QuotaExceededError(ProviderError):
    """Exception raised when quota is exceeded."""

    def __init__(self, provider: str, message: Optional[str] = None):
        msg = message or "API quota exceeded"
        super().__init__(provider, msg, error_type="quota_exceeded")


class ConfigurationError(LLMSwapError):
    """Exception raised for configuration errors."""


class AllProvidersFailedError(LLMSwapError):
    """Exception raised when all providers fail."""


class BestAnswerError(LLMSwapError):
    """Exception raised when a Best Answer cannot be produced."""


class CrossProviderSharingError(BestAnswerError):
    """Raised when synthesis would share output without explicit consent."""


class DataPolicyViolation(LLMSwapError):
    """Raised before a request when outbound data violates its policy."""

    def __init__(self, categories, destination: str = "provider"):
        self.categories = tuple(sorted(set(categories)))
        self.destination = destination
        summary = ", ".join(self.categories) or "sensitive data"
        super().__init__(
            f"Outbound request blocked by data policy: {summary} detected "
            f"before sending to {destination}."
        )


class StructuredOutputError(LLMSwapError):
    """Raised when a provider result cannot satisfy a requested JSON schema."""

    def __init__(self, message: str, errors=None):
        self.errors = list(errors or [])
        super().__init__(message)


class RoutingError(LLMSwapError):
    """Raised when no configured model satisfies a routing policy."""
