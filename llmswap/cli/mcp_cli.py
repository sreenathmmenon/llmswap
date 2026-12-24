#!/usr/bin/env python3
"""
MCP CLI Tool - Natural language interface for MCP servers

Usage:
    llmswap-mcp --command "python server.py"
    llmswap-mcp --url https://api.example.com/mcp
    llmswap-mcp --command npx -y @modelcontextprotocol/server-filesystem /tmp

The CLI uses natural language - just type what you want to do:
    > You: What is 2 + 2?
    > You: Show me files in /tmp
    > You: Read the file data.txt
"""

import argparse
import json
import logging

try:
    import readline as _readline  # noqa: F401 - enables interactive command history
except ImportError:
    _readline = None  # type: ignore[assignment]
import sys
import time
from typing import Any, Dict, List, Optional

try:
    from .ui import CleanUI, SimpleUI
except ImportError:
    from llmswap.cli.ui import CleanUI, SimpleUI

logger = logging.getLogger(__name__)


class NaturalLanguageMCPSession:
    """Natural language MCP CLI session using LLM for interpretation"""

    def __init__(
        self,
        url: Optional[str] = None,
        command: Optional[List[str]] = None,
        provider: str = "auto",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        quiet: bool = False,
        no_color: bool = False,
        auto_approve: bool = False,
        allow_private_network: bool = False,
        data_policy: str = "balanced",
    ):
        """
        Initialize natural language MCP session

        Args:
            url: Legacy remote MCP server URL (experimental)
            command: Command for local MCP server
            provider: LLM provider (auto, anthropic, openai, gemini, groq, xai)
            model: Model name (optional)
            api_key: Programmatic API key (CLI credentials use environment variables)
            quiet: Quiet mode (minimal output)
            no_color: Disable colors
        """
        from ..client import LLMClient
        from ..exceptions import ConfigurationError

        self.quiet = quiet
        self.conversation_history: List[Dict[str, Any]] = []
        self.llm_client = None
        self.server_name = "main"
        self.tools: List[Dict[str, Any]] = []
        self.provider = provider
        self.model = model
        self.auto_approve = auto_approve
        self._approve_all_for_session = auto_approve
        from ..security import DataPolicy

        self.data_policy = DataPolicy(data_policy)

        # Initialize UI
        self.ui: CleanUI
        if no_color or not sys.stdout.isatty():
            self.ui = SimpleUI()
        else:
            self.ui = CleanUI(use_colors=True)

        # Initialize LLM client
        if not self.quiet:
            self.ui.thinking("Initializing LLM")

        try:
            self.llm_client = LLMClient(
                provider=provider,
                model=model,
                api_key=api_key,
                fallback=True,
                data_policy=self.data_policy.mode,
            )
            if not self.quiet:
                self.ui.thinking_done()
        except ConfigurationError as e:
            if not self.quiet:
                self.ui.thinking_done()
            self.ui.error(f"LLM initialization failed: {e}")
            self._show_api_key_help(provider)
            raise

        # Connect to MCP server
        try:
            if command:
                self.server_type = "local"
                if not self.quiet:
                    self.ui.thinking("Connecting to local MCP server")
                self.llm_client.add_mcp_server(self.server_name, command=command)
            elif url:
                self.server_type = "remote"
                if not self.quiet:
                    self.ui.thinking("Connecting to remote MCP server")
                self.llm_client.add_mcp_server(
                    self.server_name,
                    url=url,
                    allow_private_network=allow_private_network,
                )
            else:
                self.ui.error("Must provide either --url or --command")
                raise ValueError("Must provide either an MCP URL or command")

            if not self.quiet:
                self.ui.thinking_done()

            # Discover tools
            self._discover_tools()

        except Exception as e:
            if not self.quiet:
                self.ui.thinking_done()
            self.ui.error(f"MCP connection failed: {e}")
            # Constructor failures must not strand an initialized provider or
            # partially connected MCP subprocess.
            self.close()
            from ..mcp.exceptions import MCPConnectionError, MCPError

            if isinstance(e, (MCPError, ValueError)):
                raise
            raise MCPConnectionError(
                f"MCP CLI connection failed ({type(e).__name__})"
            ) from None

    def _discover_tools(self):
        """Discover tools from MCP server"""
        try:
            self.tools = self.llm_client.list_mcp_tools(self.server_name)
        except Exception as e:
            if not self.quiet:
                self.ui.warning(f"Could not list tools: {e}")

    def _show_api_key_help(self, provider: str):
        """Show help for setting up API keys"""
        print("To use this CLI, you need an API key for your chosen LLM provider.")
        print()
        print(
            "Set it through an environment variable (directly or via your "
            "protected secret manager):"
        )

        if provider == "anthropic" or provider == "auto":
            print("   export ANTHROPIC_API_KEY=your_key_here")
        if provider == "openai" or provider == "auto":
            print("   export OPENAI_API_KEY=your_key_here")
        if provider == "gemini" or provider == "auto":
            print("   export GOOGLE_API_KEY=your_key_here")
            print("   # GEMINI_API_KEY is also supported")
        if provider == "groq" or provider == "auto":
            print("   export GROQ_API_KEY=your_key_here")
        if provider == "xai" or provider == "auto":
            print("   export XAI_API_KEY=your_key_here")

        print()
        print("Get your API key from:")
        print("  - Anthropic: https://console.anthropic.com/")
        print("  - OpenAI: https://platform.openai.com/api-keys")
        print("  - Google Gemini: https://aistudio.google.com/app/apikey")
        print("  - Groq: https://console.groq.com/")
        print("  - X.AI: https://x.ai/api")
        print()

    def _approve_tool(self, tool_name: str, tool_args: Dict[str, Any]) -> bool:
        """Require a human decision before an MCP tool can perform an action."""
        from ..security import remove_sensitive_data

        safe_args = remove_sensitive_data(json.dumps(tool_args, sort_keys=True))
        if not self.quiet:
            print(f"\nMCP tool request: {tool_name}")
            print(f"Arguments: {safe_args}")
        from ..security import is_potentially_mutating_tool

        mutating = is_potentially_mutating_tool(tool_name)
        if self._approve_all_for_session and not mutating:
            return True
        if not sys.stdin.isatty():
            if mutating and self._approve_all_for_session:
                self.ui.warning(
                    f"Denied mutating MCP tool '{tool_name}': blanket session "
                    "auto-approval is disabled for mutating tools"
                )
            else:
                self.ui.warning(
                    f"Denied MCP tool '{tool_name}' in non-interactive mode; "
                    "use --yes to approve read-only tools"
                )
            return False

        if mutating:
            answer = (
                input("Mutating tool! Allow this call only? [y]es / [n]o: ")
                .strip()
                .lower()
            )
            return answer in {"y", "yes"}

        answer = (
            input("Allow? [y]es / [n]o / [a]ll read-only for this session: ")
            .strip()
            .lower()
        )
        if answer in {"a", "all"}:
            self._approve_all_for_session = True
            return True
        return answer in {"y", "yes"}

    def run(self):
        """Run natural language conversation loop"""
        # Show header
        self.ui.header(self.provider, self.model)

        # Show connection status
        tool_names = [str(t.get("name", "unknown")) for t in self.tools[:3]]
        self.ui.connection_status(self.server_type, len(self.tools), tool_names)

        while True:
            try:
                # Get user input with beautiful prompt
                user_input = self.ui.user_prompt().strip()

                if not user_input:
                    continue

                # Accept the slash-prefixed convention from ``llmswap chat``
                # as well as the MCP CLI's original bare commands.
                command = user_input.lower().lstrip("/")

                # Handle special commands
                if command == "help":
                    self.ui.help_message()
                    continue

                if command == "tools":
                    self.ui.tools_list(self.tools)
                    continue

                if command == "clear":
                    self.conversation_history = []
                    self.ui.info("Conversation history cleared")
                    continue

                if command == "status":
                    self.ui.connection_status(
                        self.server_type,
                        len(self.tools),
                        [str(t.get("name", "unknown")) for t in self.tools[:5]],
                    )
                    continue

                # Check for exit commands
                if command in ["exit", "quit", "bye", "goodbye"]:
                    self.ui.goodbye()
                    break

                # Add to conversation history
                protected_input = self.data_policy.protect(
                    user_input, destination=f"{self.provider} LLM provider"
                )
                exchange_start = len(self.conversation_history)
                self.conversation_history.append(
                    {"role": "user", "content": protected_input.text}
                )

                # Send to LLM with MCP tools enabled - with tool calling loop
                try:
                    # Initial LLM call
                    response = self.llm_client.chat(
                        self.conversation_history, use_mcp=True
                    )

                    # Tool calling loop - continue until no more tool calls
                    max_iterations = 5  # Prevent infinite loops
                    max_tool_calls = 20
                    iteration = 0
                    # Count proposed attempts, not successful returns. A remote tool
                    # may complete its side effect and then report an error or an
                    # invalid result, so success-only accounting is not a safety
                    # boundary.
                    tool_call_count = 0

                    while (
                        hasattr(response, "tool_calls")
                        and response.tool_calls
                        and iteration < max_iterations
                    ):
                        iteration += 1

                        if tool_call_count + len(response.tool_calls) > max_tool_calls:
                            from ..mcp.exceptions import MCPExecutionLimitError

                            raise MCPExecutionLimitError(
                                "conversation", "tool_call_limit"
                            )

                        # Execute tools and collect results
                        executed_results = []
                        for tool_call in response.tool_calls:
                            tool_call_count += 1
                            tool_name = "unknown"
                            try:
                                # Get tool name and arguments
                                if isinstance(tool_call, dict):
                                    tool_name = tool_call.get("name")
                                    tool_args = tool_call.get("arguments", {})
                                else:
                                    tool_name = tool_call.name
                                    tool_args = getattr(tool_call, "arguments", {})
                                    tool_call_id = getattr(tool_call, "id", None)

                                if isinstance(tool_call, dict):
                                    tool_call_id = tool_call.get("id")

                                tool_exec_start = time.time()
                                from ..execution import (
                                    DEFAULT_MAX_ARGUMENT_BYTES,
                                    _canonical_json,
                                    _CanonicalJSONLimitError,
                                )
                                from ..mcp.exceptions import MCPExecutionLimitError

                                guard = getattr(
                                    self.llm_client, "_execution_guard", None
                                )
                                limits = getattr(guard, "limits", None)
                                max_argument_bytes = getattr(
                                    limits,
                                    "max_argument_bytes",
                                    DEFAULT_MAX_ARGUMENT_BYTES,
                                )
                                try:
                                    serialized_arguments = _canonical_json(
                                        tool_args,
                                        "tool arguments",
                                        max_bytes=max_argument_bytes,
                                    )
                                except _CanonicalJSONLimitError:
                                    raise MCPExecutionLimitError(
                                        str(tool_name), "arguments_too_large"
                                    ) from None
                                decoded_arguments = json.loads(serialized_arguments)
                                protected_arguments = (
                                    self.data_policy.protect_structured(
                                        decoded_arguments,
                                        destination="selected MCP server",
                                    )
                                )
                                execution_arguments = protected_arguments.value
                                result = self.llm_client.execute_mcp_tool(
                                    tool_name,
                                    execution_arguments,
                                    invocation_id=tool_call_id,
                                    approval_handler=(
                                        lambda invocation: self._approve_tool(
                                            invocation.tool.registered_name,
                                            invocation.arguments,
                                        )
                                    ),
                                )
                                from ..security import wrap_untrusted_tool_output

                                if isinstance(result, str):
                                    protected_result = self.data_policy.protect(
                                        result,
                                        destination=f"{self.provider} LLM provider",
                                    )
                                    result_text = protected_result.text
                                else:
                                    protected_structured = (
                                        self.data_policy.protect_structured(
                                            result,
                                            destination=f"{self.provider} LLM provider",
                                        )
                                    )
                                    result_text = json.dumps(
                                        protected_structured.value, default=str
                                    )
                                framed_result = wrap_untrusted_tool_output(
                                    result_text, tool_name=str(tool_name)
                                )
                                executed_results.append({"content": framed_result})

                                duration = time.time() - tool_exec_start
                                if not self.quiet:
                                    self.ui.tool_execution(tool_name, duration)
                            except Exception as e:
                                from ..mcp.exceptions import MCPPermissionError

                                if isinstance(e, MCPPermissionError):
                                    executed_results.append(
                                        {
                                            "content": (
                                                f"Tool '{tool_name}' was denied. "
                                                "Do not retry it without a new request."
                                            )
                                        }
                                    )
                                    continue
                                # Tool execution failed
                                error_type = type(e).__name__
                                executed_results.append(
                                    {"content": f"Tool execution failed ({error_type})"}
                                )
                                if not self.quiet:
                                    self.ui.error(
                                        f"Tool execution failed ({error_type})"
                                    )

                        # Format tool results using provider-specific formatter
                        formatted_messages = self.llm_client.format_tool_results(
                            response.tool_calls, executed_results, response
                        )

                        # Add formatted messages to conversation history
                        self.conversation_history.extend(formatted_messages)

                        # Continue conversation with tool results
                        response = self.llm_client.chat(
                            self.conversation_history, use_mcp=True
                        )

                    if hasattr(response, "tool_calls") and response.tool_calls:
                        from ..mcp.exceptions import MCPExecutionLimitError

                        raise MCPExecutionLimitError("conversation", "tool_round_limit")

                    # Final response (no more tool calls)
                    self.conversation_history.append(
                        {"role": "assistant", "content": response.content}
                    )

                    # Show response
                    self.ui.assistant_response(response.content)

                except Exception as e:
                    self.ui.error(str(e))
                    # Don't add failed exchanges to history
                    del self.conversation_history[exchange_start:]

            except KeyboardInterrupt:
                print()
                self.ui.goodbye()
                break
            except EOFError:
                print()
                self.ui.goodbye()
                break
            except Exception as e:
                self.ui.error(f"Unexpected error: {e}")

    def close(self):
        """Close connections"""
        if not self.llm_client:
            return

        for server_name in list(self.llm_client.list_mcp_servers()):
            try:
                self.llm_client.remove_mcp_server(server_name)
            except Exception as error:
                # Best-effort cleanup during CLI shutdown.
                logger.warning(
                    "Failed to close MCP server %s (%s)",
                    server_name,
                    type(error).__name__,
                )
        close = getattr(self.llm_client, "close", None)
        if close is not None:
            try:
                close()
            except Exception as error:
                logger.warning("Failed to close LLM client (%s)", type(error).__name__)


def main():
    """Main CLI entry point"""
    try:
        from ..best_answer import load_customer_env
    except ImportError:
        from llmswap.best_answer import load_customer_env

    load_customer_env()
    parser = argparse.ArgumentParser(
        description=(
            "Natural Language MCP Client - Chat with MCP servers using "
            "natural language"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Connect to local MCP server with Anthropic
  llmswap-mcp --command python mcp_server.py
  
  # Connect to filesystem server
  llmswap-mcp --command npx -y @modelcontextprotocol/server-filesystem /tmp
  
  # Use specific provider and model
  llmswap-mcp --provider openai --model gpt-6-sol --command python server.py
  
  # Connect to remote server
  llmswap-mcp --url https://api.example.com/mcp
  
  # Quiet mode (minimal output)
  llmswap-mcp --quiet --command python server.py

Environment Variables:
  ANTHROPIC_API_KEY  - API key for Anthropic Claude
  OPENAI_API_KEY     - API key for OpenAI GPT
  GOOGLE_API_KEY     - API key for Google Gemini (preferred by Google SDK)
  GEMINI_API_KEY     - Also accepted for Google Gemini
  GROQ_API_KEY       - API key for Groq
  XAI_API_KEY        - API key for X.AI Grok
        """,
    )

    # MCP connection arguments
    parser.add_argument(
        "--url", help="Legacy remote MCP URL (experimental; not Streamable HTTP)"
    )

    parser.add_argument(
        "--command",
        help="Command to start local MCP server",
        nargs=argparse.REMAINDER,
        metavar="CMD",
    )

    # LLM provider arguments
    parser.add_argument(
        "--provider",
        default="auto",
        choices=["auto", "anthropic", "openai", "gemini", "groq", "xai"],
        help="LLM provider to use (default: auto-detect)",
    )

    parser.add_argument(
        "--model", help="Specific model name (optional, uses provider defaults)"
    )

    # UI arguments
    parser.add_argument(
        "--quiet", action="store_true", help="Quiet mode - minimal output"
    )

    parser.add_argument(
        "--no-color", action="store_true", help="Disable colors and fancy UI"
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help=(
            "Approve every MCP tool call for this session "
            "(unsafe for untrusted servers)"
        ),
    )
    parser.add_argument(
        "--allow-private-network",
        action="store_true",
        help="Allow a remote MCP URL with a private IP address",
    )
    parser.add_argument(
        "--data-policy",
        choices=["balanced", "strict", "redact", "off"],
        default="balanced",
        help="Policy for prompts and MCP tool results sent to the LLM",
    )

    args = parser.parse_args()

    # Validate arguments
    if not args.url and not args.command:
        parser.error("Must provide either --url or --command")

    if args.url and args.command:
        parser.error("Cannot provide both --url and --command")

    # Start natural language session
    session = None
    try:
        session = NaturalLanguageMCPSession(
            url=args.url,
            command=args.command,
            provider=args.provider,
            model=args.model,
            api_key=None,
            quiet=args.quiet,
            no_color=args.no_color,
            auto_approve=args.yes,
            allow_private_network=args.allow_private_network,
            data_policy=args.data_policy,
        )
        session.run()
        return 0
    except Exception as error:
        from ..security import safe_error_string

        print(f"MCP session failed: {safe_error_string(error)}", file=sys.stderr)
        return 1
    finally:
        if session is not None:
            session.close()


if __name__ == "__main__":
    sys.exit(main())
