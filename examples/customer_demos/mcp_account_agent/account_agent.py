"""Use OpenAI and LLMSwap MCP to inspect files and create an account brief."""

from pathlib import Path

import llmswap
from llmswap import LLMClient, RuleBasedExecutionPolicy
from llmswap.environment import load_customer_env
from llmswap.private_storage import atomic_write_text, ensure_private_dir

PROJECT_DIR = Path(__file__).resolve().parent

FILESYSTEM_READ_POLICY = RuleBasedExecutionPolicy(
    allow=frozenset(
        {
            "filesystem:directory_tree",
            "filesystem:get_file_info",
            "filesystem:list_allowed_directories",
            "filesystem:list_directory",
            "filesystem:list_directory_with_sizes",
            "filesystem:read_file",
            "filesystem:read_media_file",
            "filesystem:read_multiple_files",
            "filesystem:read_text_file",
            "filesystem:search_files",
        }
    ),
    deny=frozenset(
        {
            "filesystem:create_directory",
            "filesystem:delete_file",
            "filesystem:edit_file",
            "filesystem:move_file",
            "filesystem:remove_directory",
            "filesystem:remove_file",
            "filesystem:write_file",
        }
    ),
)


def main() -> None:
    load_customer_env()
    client = LLMClient(
        provider="openai",
        model="gpt-5.6",
        fallback=False,
        workspace_enabled=False,
    )

    try:
        client.add_mcp_server(
            "filesystem",
            command=[
                "npx",
                "-y",
                "@modelcontextprotocol/server-filesystem@2026.7.10",
                str(PROJECT_DIR / "sample_data"),
            ],
        )
        tools = client.list_mcp_tools("filesystem")
        history = [
            {
                "role": "user",
                "content": (
                    "Inspect every file using MCP tools. Write a Markdown account "
                    "brief with Customer, Current Situation, Risks, and exactly "
                    "three Recommended Actions. Ground every claim in the files."
                ),
            }
        ]
        response = client.chat(history, use_mcp=True)
        called_tools = []

        for _ in range(8):
            tool_calls = getattr(response, "tool_calls", None) or []
            if not tool_calls:
                break
            results = []
            for tool_call in tool_calls:
                called_tools.append(tool_call.name)
                result = client.execute_mcp_tool(
                    tool_call.name,
                    tool_call.arguments,
                    invocation_id=tool_call.id,
                    policy=FILESYSTEM_READ_POLICY,
                )
                results.append({"content": result})
            history.extend(client.format_tool_results(tool_calls, results, response))
            response = client.chat(history, use_mcp=True)

        output = PROJECT_DIR / "outputs" / "account_brief.md"
        ensure_private_dir(output.parent)
        atomic_write_text(output, response.content.strip() + "\n")

        print(
            f"LLMSwap {llmswap.__version__} | {client.get_current_provider()} | "
            f"{client.get_current_model()}"
        )
        print(f"MCP tools discovered: {len(tools)}")
        print(f"Tools called: {', '.join(called_tools)}\n")
        print(response.content.strip())
        print(f"\nSaved: {output}")
    finally:
        try:
            for server_name in list(client.list_mcp_servers()):
                client.remove_mcp_server(server_name)
        finally:
            client.close()


if __name__ == "__main__":
    main()
