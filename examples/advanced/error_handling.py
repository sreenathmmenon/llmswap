"""Handle LLMSwap provider failures without leaking or orphaning clients.

The example uses whichever provider credentials are already configured. It does
not manufacture a failed request or silently switch to a provider with no key.
"""

import time
from typing import Optional

from llmswap import (
    AllProvidersFailedError,
    AuthenticationError,
    LLMClient,
    ProviderError,
    RateLimitError,
    TimeoutError,
)
from llmswap.environment import load_customer_env


def query_with_retry(
    client: LLMClient, prompt: str, *, max_attempts: int = 3
) -> Optional[object]:
    """Retry only rate limits; authentication and request errors are not retried."""
    for attempt in range(max_attempts):
        try:
            return client.query(prompt)
        except RateLimitError as error:
            if attempt + 1 == max_attempts:
                raise
            delay = error.retry_after or min(2**attempt, 8)
            print(f"Rate limited; retrying in {delay} seconds...")
            time.sleep(delay)
    return None


def main() -> int:
    """Run one real request and demonstrate the public exception categories."""
    load_customer_env()
    try:
        # Auto-detection chooses only a configured provider. The context manager
        # closes every transport, including when a request raises.
        with LLMClient(fallback=True, workspace_enabled=False) as client:
            response = query_with_retry(
                client, "Reply with one short sentence describing graceful failure."
            )
            if response is None:
                print("No response was returned.")
                return 1
            print(response.content)
            print(f"Provider: {response.provider}; model: {response.model}")
            return 0
    except AuthenticationError:
        print("Authentication failed. Check the configured provider API key.")
    except RateLimitError as error:
        suffix = (
            f" Retry after {error.retry_after} seconds." if error.retry_after else ""
        )
        print(f"The provider remained rate limited after bounded retries.{suffix}")
    except TimeoutError:
        print("The provider request timed out.")
    except AllProvidersFailedError:
        print("Every configured fallback provider failed.")
    except ProviderError as error:
        # Public LLMSwap exceptions expose a category-safe message, not the
        # provider's raw response body, prompt, key, or exception chain.
        print(f"Provider request failed ({error.error_type}): {error.safe_message}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
