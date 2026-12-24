"""Stream one response with the asynchronous LLMSwap client.

Streaming support is provider-specific. This example uses Anthropic, whose
async provider implements LLMSwap's streaming contract.

Before running:
    export ANTHROPIC_API_KEY=sk-ant-...
"""

import asyncio

from llmswap import AsyncLLMClient


async def main() -> None:
    prompt = "Write a short story about a robot learning to paint."
    print(f"Prompt: {prompt}\n")
    print("Response: ", end="", flush=True)

    async with AsyncLLMClient(
        provider="anthropic",
        fallback=False,
        workspace_enabled=False,
    ) as client:
        async for chunk in client.stream(prompt):
            print(chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
