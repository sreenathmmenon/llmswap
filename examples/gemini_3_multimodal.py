"""Current Gemini text workflows through LLMSwap.

The historical filename is retained for existing links. This example makes
only claims it demonstrates: text analysis and text-to-JSON prompting. Native
media uploads and provider batch jobs are not part of this script.
"""

from llmswap import LLMClient

MODEL = "gemini-3.6-flash"


def run(prompt):
    with LLMClient(provider="gemini", model=MODEL, fallback=False) as client:
        response = client.chat(prompt)
        print(f"{response.provider}:{response.model}\n{response.content}\n")


def main():
    run("Summarize the trade-offs between optimistic and pessimistic locking.")
    run(
        "Return JSON only with keys name and category for this item: "
        "Wireless keyboard, computer accessory."
    )


if __name__ == "__main__":
    main()
