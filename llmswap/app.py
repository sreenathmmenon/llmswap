#!/usr/bin/env python3
"""
llmswap CLI - Lightweight CLI to call, swap, compare, and secure 15+ LLM providers and MCP tools in-process

Usage:
    llmswap run "Summarize this decision" --profile balanced
    llmswap run "Keep this local" --profile private
    llmswap ask "What is Python?"
    llmswap chat
    llmswap best "Explain this decision"
    llmswap mcp --command python server.py
    llmswap providers
    llmswap doctor
    llmswap config show
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

from .client import LLMClient
from .config import get_config
from .exceptions import LLMSwapError
from .provider_registry import PROVIDER_SPECS as PROVIDER_SPECS
from .provider_registry import (
    get_provider_credential_env_keys,
    get_provider_names,
    resolve_provider_api_key,
)


def cmd_run(args):
    """Run one request through v6 routing, data policy, and validation."""
    from .best_answer import load_customer_env
    from .routing import ModelRouter, RoutingPolicy
    from .runtime import LLMSwap

    load_customer_env()
    try:
        allowed = tuple(args.allow_provider or ())
        if args.provider:
            allowed = (args.provider,)
        if args.model and not args.provider:
            raise ValueError("--model requires the global --provider option")
        provider_models = {args.provider: args.model} if args.model else None
        routing = RoutingPolicy(
            profile=args.profile,
            require_tools=args.require_tools,
            require_reasoning=args.require_reasoning,
            require_structured=bool(args.schema),
            local_only=args.local_only,
            allowed_providers=allowed,
            excluded_providers=tuple(args.exclude_provider or ()),
        )

        if args.dry_run:
            route = ModelRouter(provider_models=provider_models).select(routing)
            output = route.to_dict()
            if args.format == "json":
                print(json.dumps(output, indent=2))
            else:
                print(f"{route.provider}:{route.model}")
                for reason in route.reasons:
                    print(f"- {reason}")
            return 0

        schema = None
        if args.schema:
            schema_path = Path(args.schema).expanduser()
            if not schema_path.is_file():
                raise ValueError(f"Schema file not found: {schema_path}")
            if schema_path.stat().st_size > 1024 * 1024:
                raise ValueError("Schema file exceeds the 1 MiB safety limit")
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            if not isinstance(schema, dict):
                raise ValueError("Schema file must contain a JSON object")

        runtime = LLMSwap(
            profile=args.profile,
            data_policy=args.data_policy,
            provider_models=provider_models,
            max_provider_attempts=args.max_provider_attempts,
        )
        result = runtime.run(
            args.prompt,
            schema=schema,
            routing=routing,
            max_schema_retries=args.schema_retries,
            reasoning_effort=getattr(args, "reasoning_effort", None),
            max_tokens=getattr(args, "max_tokens", None),
            temperature=getattr(args, "temperature", None),
        )

        if args.format == "json":
            print(json.dumps(result.to_dict(), indent=2))
        elif result.data is not None:
            print(json.dumps(result.data, indent=2))
        else:
            print(result.content)

        if args.explain_route and args.format != "json":
            print(f"\nRoute: {result.provider}:{result.model}")
            print(f"Data policy: {result.policy['action']}")
            for reason in result.route.reasons:
                print(f"- {reason}")
            if result.fallback_history:
                print(f"Fallbacks before success: {len(result.fallback_history)}")
        return 0
    except (LLMSwapError, ValueError, OSError, json.JSONDecodeError) as error:
        if args.format == "json":
            print(
                json.dumps(
                    {"error": type(error).__name__, "message": str(error)}, indent=2
                )
            )
        else:
            print(f"Error: {error}")
        return 1


def cmd_ask(args):
    """Handle one direct question."""
    if not args.question:
        print("Error: Question is required")
        return 1

    client = None
    try:
        client = LLMClient(
            provider=args.provider or "auto",
            model=getattr(args, "model", None),
            cache_enabled=not args.no_cache,
            data_policy=getattr(args, "data_policy", None),
        )
        from .capabilities import filter_supported_option_kwargs

        ask_opts = filter_supported_option_kwargs(
            client.query,
            reasoning_effort=getattr(args, "reasoning_effort", None),
            max_tokens=getattr(args, "max_tokens", None),
            temperature=getattr(args, "temperature", None),
        )
        response = client.query(args.question, **ask_opts)
        print(response.content)
        return 0
    except LLMSwapError as e:
        print(f"Error: {e}")
        return 1
    finally:
        if client is not None:
            client.close()


def cmd_best(args):
    """Produce one cross-checked answer from independent LLM responses."""
    from .best_answer import load_customer_env

    load_customer_env()
    client = None
    try:
        client = LLMClient(
            provider=args.provider or "auto",
            model=args.best_model,
            fallback=False,
            cache_enabled=False,
            data_policy=getattr(args, "data_policy", None),
        )
        if args.format != "json" and not args.quiet:
            source = (
                f"{len(args.models)} selected models"
                if args.models
                else f"{args.candidates} independent candidates"
            )
            print(f"Consulting {source} and synthesizing the Best Answer...\n")

        result = client.best_answer(
            args.question,
            models=args.models,
            judge=args.judge,
            candidate_count=args.candidates,
            allow_cross_provider_sharing=args.allow_cross_provider_sharing,
            total_timeout_seconds=getattr(args, "timeout", 120.0),
        )

        if args.format == "json":
            print(json.dumps(result.to_dict(), indent=2))
            return 0

        print("BEST ANSWER")
        print("=" * 72)
        print(result.best_answer)

        if result.agreement:
            print("\nAGREEMENT")
            print("-" * 72)
            for item in result.agreement:
                print(f"- {item}")

        if result.disagreements:
            print("\nDISAGREEMENTS")
            print("-" * 72)
            for item in result.disagreements:
                print(f"- {item}")

        if result.cautions:
            print("\nCAUTIONS")
            print("-" * 72)
            for item in result.cautions:
                print(f"- {item}")

        if args.show_candidates:
            print("\nCANDIDATE ANSWERS")
            print("-" * 72)
            for candidate in result.candidates:
                print(
                    f"[{candidate.label}] {candidate.provider}:{candidate.model} "
                    f"({candidate.latency:.2f}s)"
                )
                print(candidate.content or f"ERROR: {candidate.error}")
                print()

        print("\nRUN SUMMARY")
        print("-" * 72)
        print(f"Agreement level: {result.agreement_level}")
        print(f"Candidates: {len(result.candidates)}")
        print(f"Judge: {result.judge_provider}:{result.judge_model}")
        print(f"Total tokens: {result.total_usage['total_tokens']}")
        print(f"Total time: {result.latency:.2f}s")
        print(
            "Cross-provider sharing: "
            f"{'yes (explicitly allowed)' if result.cross_provider_sharing else 'no'}"
        )
        return 0
    except LLMSwapError as error:
        print(f"Best Answer error: {error}")
        return 1
    finally:
        if client is not None:
            client.close()


def cmd_chat(args):
    """Handle 'llmswap chat' command - Enhanced conversational interface"""
    client = None
    try:
        client = LLMClient(
            provider=args.provider or "auto",
            model=getattr(args, "model", None),
            cache_enabled=not args.no_cache,
            data_policy=getattr(args, "data_policy", None),
        )

        # Start provider-native chat session
        client.start_chat_session()

        # Display welcome message
        current_provider = client.get_current_provider()
        print(f"llmswap Interactive Chat v{__import__('llmswap').__version__}")
        print(f"Provider: {current_provider}")
        print("Conversational mode: ON (context maintained)")

        print("\nCommands: /help, /provider, /switch, /clear, /stats, /quit")
        print("─" * 50)

        message_count = 0
        conversation_history = []  # In-memory conversation history for this session

        while True:
            try:
                user_input = input(f"\n[{message_count}] > ").strip()

                if not user_input:
                    continue

                # Handle commands
                if user_input.startswith("/"):
                    command = user_input[1:].lower()

                    if command in ["quit", "exit", "q"]:
                        # End provider-native chat session
                        client.end_chat_session()
                        stats = client.get_usage_stats()
                        if stats:
                            total_cost = stats.get("totals", {}).get("cost", 0)
                            print(f"\n💰 Session cost: ~${total_cost:.4f} (estimated)")
                        print("👋 Chat session ended.")
                        break

                    elif command == "help":
                        print("\n🔧 Chat Commands:")
                        print("  /help     - Show this help")
                        print("  /provider - Show current provider")
                        print("  /switch   - Switch to different provider")
                        print("  /clear    - Clear conversation history")
                        print("  /stats    - Show session statistics")
                        print("  /quit     - Exit chat")
                        print("\n💡 Tips:")
                        print("  • Conversation context is maintained automatically")
                        print(
                            "  • Switch providers mid-conversation to compare responses"
                        )
                        print(
                            "  • Provider switching starts fresh conversations (privacy protection)"
                        )
                        continue

                    elif command == "provider":
                        current = client.get_current_provider()
                        available = client.get_available_providers()
                        print(f"\n📡 Current: {current}")
                        print(f"📋 Available: {', '.join(available)}")
                        continue

                    elif command == "switch":
                        available = client.get_available_providers()
                        print(f"\n📋 Available providers: {', '.join(available)}")
                        new_provider = input("Enter provider name: ").strip()
                        if new_provider in available:
                            try:
                                # LEGAL COMPLIANCE: No context transfer between providers
                                print(
                                    f"\n🔒 PRIVACY NOTICE: Switching to {new_provider}"
                                )
                                print(
                                    "   ✅ NO conversation history will be shared with the new provider"
                                )
                                print(
                                    "   ✅ This protects your privacy and complies with provider Terms of Service"
                                )
                                print(
                                    "   ⚠️  You'll start a completely fresh conversation"
                                )
                                confirm = input("Continue? (y/n): ").strip().lower()
                                if confirm in ["y", "yes"]:
                                    # Use safe provider switching method
                                    result = client.switch_provider_safe(new_provider)
                                    if result["success"]:
                                        # Show previous session stats if available
                                        if result.get("previous_session"):
                                            prev = result["previous_session"]
                                            if (
                                                prev["session_cost"] > 0
                                                or prev["session_tokens"] > 0
                                            ):
                                                print(
                                                    f"\n📊 Previous session ({prev['provider']}):"
                                                )
                                                print(f"   Model: {prev['model']}")
                                                print(
                                                    f"   Tokens: {prev['session_tokens']}"
                                                )
                                                print(
                                                    f"   Cost: ~${prev['session_cost']:.4f} (est.)"
                                                )

                                        # Show new provider info
                                        print(
                                            f"\n✅ Switched to {result['new_provider']}"
                                        )
                                        print(f"   Model: {result['new_model']}")
                                        if result.get("new_pricing"):
                                            pricing = result["new_pricing"]
                                            print(
                                                f"   Pricing: ${pricing.get('input', 0):.6f}/1K input, ${pricing.get('output', 0):.6f}/1K output"
                                            )
                                        print(
                                            f"💬 Starting fresh conversation with {new_provider}"
                                        )
                                        conversation_history.clear()  # Clear conversation history for new provider
                                        message_count = 0  # Reset message counter
                                    else:
                                        print(
                                            f"❌ Failed to switch: {result.get('error', 'Unknown error')}"
                                        )
                                else:
                                    print("❌ Switch cancelled")
                            except Exception as e:
                                print(f"❌ Failed to switch: {e}")
                        else:
                            print(
                                f"❌ Invalid provider. Choose from: {', '.join(available)}"
                            )
                        continue

                    elif command == "clear":
                        # End current session and start new one (provider-native reset)
                        client.end_chat_session()
                        client.start_chat_session()
                        conversation_history.clear()  # Clear our conversation history
                        message_count = 0
                        print("🧹 Chat session reset (starting fresh conversation)")
                        continue

                    elif command == "stats":
                        session_info = client.get_chat_session_info()
                        print("\n📊 Current Session Statistics:")
                        print(f"  Provider: {session_info['provider']}")
                        print(f"  Model: {client.get_current_model()}")
                        print(f"  Messages: {message_count} exchanges")
                        print(f"  Session Tokens: {session_info['session_tokens']}")
                        print(
                            f"  Session Cost: ~${session_info['session_cost']:.6f} (estimated)"
                        )

                        # Show duration
                        duration = session_info["duration_seconds"]
                        if duration > 0:
                            mins = duration // 60
                            secs = duration % 60
                            print(f"  Duration: {mins}m {secs}s")
                        continue

                    else:
                        print(f"❌ Unknown command: /{command}")
                        print("Type /help for available commands")
                        continue

                conversation_history.append({"role": "user", "content": user_input})

                # Send conversation history to maintain context
                # Always bypass cache for conversations (each conversation is unique)
                response = client.chat(conversation_history, cache_bypass=True)
                message_count += 1

                # Add assistant response to conversation history
                conversation_history.append(
                    {"role": "assistant", "content": response.content}
                )

                # Display response with provider info
                provider_info = f"[{client.get_current_provider()}]"
                print(f"\n{provider_info} {response.content}")

                # Show token usage if available
                if hasattr(response, "usage") and response.usage:
                    tokens = response.usage.get("total_tokens", 0)
                    if tokens > 0:
                        print(f"📊 {tokens} tokens")

            except KeyboardInterrupt:
                print("\n\n👋 Chat interrupted. Use /quit to exit properly.")
                continue

    except LLMSwapError as e:
        if not args.quiet:
            print(f"❌ Error: {e}")
        return 1
    finally:
        if client is not None:
            client.close()


def cmd_providers(args):
    """Handle 'llmswap providers' command"""
    import json
    import os

    from .best_answer import load_customer_env

    load_customer_env()

    # If --verify flag is set, use verification module
    if hasattr(args, "verify") and args.verify:
        from .verification import verify_all_providers

        print("🔍 Verifying Providers (this may take 10-15 seconds)...")

        verification_result = verify_all_providers(
            provider_filter=args.provider if hasattr(args, "provider") else None,
            timeout=args.timeout if hasattr(args, "timeout") else 10,
        )

        # Check for errors
        if "error" in verification_result:
            print(f"❌ {verification_result['error']}")
            if "available_providers" in verification_result:
                print(
                    f"Available providers: {', '.join(verification_result['available_providers'])}"
                )
            return 1

        # Format output
        if args.format == "json":
            print(json.dumps(verification_result, indent=2))
            return 0

        # Table format
        providers = verification_result["providers"]
        summary = verification_result["summary"]
        recommendations = verification_result["recommendations"]

        # Build table data
        table_data = []
        for p in providers:
            status_icon = {
                "verified": "✅ OK",
                "invalid_key": "❌ Invalid",
                "not_configured": "⚠️  Not Set",
                "error": "❌ Error",
                "slow": "⚠️  Slow",
                "not_running": "❌ Down",
                "rate_limited": "⚠️  Limited",
            }.get(p["status"], "❓ Unknown")

            latency = f"{p['latency_ms']}ms" if p["latency_ms"] else "-"
            api_key = "Configured" if p["api_key_configured"] else "Not Set"
            error_msg = p["error"]["message"] if p["error"] else "-"

            table_data.append(
                [
                    p["name"].capitalize(),
                    status_icon,
                    latency,
                    api_key,
                    error_msg[:40] + "..." if len(error_msg) > 40 else error_msg,
                ]
            )

        # Print table
        try:
            from tabulate import tabulate

            print("\n🔍 Provider Verification Results")
            print("=" * 80)
            headers = ["Provider", "Status", "Latency", "API Key", "Details"]
            print(tabulate(table_data, headers=headers, tablefmt="grid"))
        except ImportError:
            print("\n🔍 Provider Verification Results")
            print("=" * 80)
            for row in table_data:
                print(f"{row[0]:<12} {row[1]:<12} {row[2]:<10} {row[3]:<15} {row[4]}")

        # Print summary
        print("\n📊 Summary:")
        print(f"  • Total: {summary['total']}")
        print(f"  • Verified: {summary['verified']}")
        print(f"  • Invalid Keys: {summary['invalid']}")
        print(f"  • Not Configured: {summary['not_configured']}")
        print(f"  • Errors: {summary['errors']}")

        # Print recommendations
        if recommendations:
            print("\n💡 Recommendations:")
            for rec in recommendations:
                print(f"  • {rec['provider']}: {rec['action']}")

        # Print fastest/cheapest
        if verification_result.get("fastest"):
            fastest = verification_result["fastest"]
            print(
                f"\n⚡ Fastest provider: {fastest['name']} ({fastest['latency_ms']}ms)"
            )

        if verification_result.get("cheapest"):
            cheapest_names = [p["name"] for p in verification_result["cheapest"]]
            print(f"💰 Cheapest providers: {', '.join(cheapest_names)}")

        return 0

    # Original behavior (no verification, just show configured status)
    try:
        config = get_config()
        # A status report covers every implemented provider, independently of
        # the user's customized fallback order.
        provider_order = get_provider_names()
        provider_models = config.get("provider.models", {})

        # Check each provider status
        providers_data = []
        available_count = 0

        for provider in provider_order:
            default_model = provider_models.get(provider, "NOT CONFIGURED")

            # Check if provider has required credentials
            status = "❌ NOT CONFIGURED"
            status_detail = ""

            if provider == "watsonx":
                if os.getenv("WATSONX_API_KEY") and os.getenv("WATSONX_PROJECT_ID"):
                    status = "✅ CONFIGURED"
                    available_count += 1
                else:
                    missing = []
                    if not os.getenv("WATSONX_API_KEY"):
                        missing.append("WATSONX_API_KEY")
                    if not os.getenv("WATSONX_PROJECT_ID"):
                        missing.append("WATSONX_PROJECT_ID")
                    status_detail = f"{', '.join(missing)} missing"

            elif provider == "ollama":
                # Check if Ollama is running via hardened DNS-pinned transport
                try:
                    from .provider_platform.transport import (
                        HTTPTransportConfig,
                        SyncHTTPTransport,
                    )

                    base_url = (
                        os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
                        or "http://localhost:11434"
                    )
                    transport_cfg = HTTPTransportConfig(
                        base_url, timeout_seconds=2.0, connect_timeout_seconds=2.0
                    )
                    with SyncHTTPTransport(transport_cfg) as transport:
                        response = transport.request("GET", "/api/tags")
                    if response.status_code == 200:
                        installed_models = {
                            model_id
                            for item in response.json().get("models", [])
                            for model_id in (item.get("name"), item.get("model"))
                            if model_id
                        }
                        configured_names = {
                            default_model,
                            f"{default_model}:latest",
                        }
                        if default_model.endswith(":latest"):
                            configured_names.add(default_model.removesuffix(":latest"))

                        if installed_models.intersection(configured_names):
                            status = "✅ AVAILABLE"
                            available_count += 1
                        else:
                            status = "⚠️ MODEL MISSING"
                            status_detail = f"Run: ollama pull {default_model}"
                    else:
                        status = "⚠️ NOT RUNNING"
                        status_detail = "Local server not responding"
                except Exception:
                    status = "⚠️ NOT RUNNING"
                    status_detail = "Local server not running"

            else:
                env_keys = get_provider_credential_env_keys(provider)
                if env_keys and resolve_provider_api_key(provider):
                    status = "✅ CONFIGURED"
                    available_count += 1
                else:
                    status_detail = f"{' or '.join(env_keys)} missing"

            providers_data.append(
                [provider.upper(), default_model, status, status_detail]
            )

        if args.format == "json":
            import json

            result = {
                "providers": providers_data,
                "summary": {
                    "total": len(provider_order),
                    "available": available_count,
                    "configured": available_count,
                },
            }
            print(json.dumps(result, indent=2))
        else:
            try:
                from tabulate import tabulate

                print("🤖 llmswap Provider Status Report")
                print(f"{'='*60}")

                headers = ["Provider", "Default Model", "Status", "Issue"]
                table = tabulate(providers_data, headers=headers, tablefmt="grid")
                print(table)
            except ImportError:
                # Fallback to simple formatting if tabulate not available
                print("🤖 llmswap Provider Status Report")
                print(f"{'='*60}")
                print(
                    f"{'Provider':<12} {'Default Model':<25} {'Status':<15} {'Issue'}"
                )
                print("-" * 60)
                for row in providers_data:
                    print(f"{row[0]:<12} {row[1]:<25} {row[2]:<15} {row[3]}")

            print(
                f"\n📊 Summary: {available_count}/{len(provider_order)} providers available"
            )
            print(
                "💡 Use: llmswap config set provider.models.<provider> <model> to change defaults"
            )
            print("💡 Use: export <PROVIDER>_API_KEY=<key> to configure providers")

        return 0

    except Exception as e:
        print(f"❌ Error checking providers: {e}")
        return 1


def cmd_doctor(args):
    """Diagnose installation, provider, model, and MCP readiness."""
    from .doctor import diagnose

    report = diagnose(
        live=args.live,
        provider=args.provider,
        timeout=args.timeout,
    )

    if args.format == "json":
        print(json.dumps(report, indent=2))
        return 0 if report["healthy"] else 1

    health = "READY" if report["healthy"] else "ATTENTION NEEDED"
    print(f"LLMSwap Doctor: {health}")
    print("=" * 72)
    print(
        f"LLMSwap {report['llmswap_version']} | "
        f"Python {report['python']['version']}"
    )
    print(f"Python: {report['python']['executable']}")
    print(f"CLI: {report['installation']['cli_path'] or 'not found'}")
    print(
        "Environment match: "
        f"{'yes' if report['installation']['cli_matches_python'] else 'no'}"
    )
    loaded_files = report["environment"]["loaded_files"]
    print(f"Env files: {', '.join(loaded_files) if loaded_files else 'none found'}")
    print(
        f"Config: {'valid' if report['configuration']['valid'] else 'invalid'} "
        f"({report['configuration']['path']})"
    )
    print(f"MCP npx: {report['mcp']['npx_path'] or 'not found'}")

    print("\nProviders")
    print("-" * 72)
    for item in report["providers"]:
        credentials = (
            "local"
            if item["credentials_configured"] is None
            else ("configured" if item["credentials_configured"] else "missing")
        )
        print(
            f"{item['name']:<11} {item['status']:<20} "
            f"{credentials:<11} {item['model']}"
        )

    if report["recommendations"]:
        print("\nRecommended fixes")
        print("-" * 72)
        for recommendation in report["recommendations"]:
            print(f"- {recommendation}")

    if not args.live:
        print("\nTip: add --live to verify configured credentials with real API calls.")
    return 0 if report["healthy"] else 1


def cmd_config(args):
    """Handle 'llmswap config' command - Configuration management"""
    try:
        config = get_config()

        if args.config_action == "set":
            if not args.key or args.value is None:
                print("Error: Both key and value required for 'set'")
                return 1

            # Handle different value types
            value = args.value
            if value.lower() in ["true", "false"]:
                value = value.lower() == "true"
            elif value.isdigit():
                value = int(value)
            elif value.replace(".", "").isdigit():
                value = float(value)

            config.set(args.key, value)
            print(f"✅ Set {args.key} = {value}")

        elif args.config_action == "get":
            if args.key:
                value = config.get(args.key)
                if value is not None:
                    print(value)
                else:
                    print(f"Key '{args.key}' not found")
                    return 1
            else:
                print("Error: Key required for 'get'")
                return 1

        elif args.config_action == "unset":
            if not args.key:
                print("Error: Key required for 'unset'")
                return 1
            config.unset(args.key)
            print(f"✅ Unset {args.key}")

        elif args.config_action == "show" or args.config_action == "list":
            if args.key:
                # Show specific section
                section = config.get_section(args.key)
                if section:
                    print(yaml.dump({args.key: section}, default_flow_style=False))
                else:
                    print(f"Section '{args.key}' not found")
                    return 1
            else:
                # Show all config
                all_config = config.list_all()
                print(yaml.dump(all_config, default_flow_style=False))

        elif args.config_action == "reset":
            if args.key:
                config.reset(args.key)
                print(f"✅ Reset section '{args.key}' to defaults")
            else:
                if not args.confirm:
                    confirm = input("Reset all configuration to defaults? (y/N): ")
                    if confirm.lower() not in ["y", "yes"]:
                        print("Reset cancelled")
                        return 0
                config.reset()
                print("✅ Reset all configuration to defaults")

        elif args.config_action == "export":
            file_path = args.file or "llmswap-config.yaml"
            config.export_config(file_path)
            print(f"✅ Exported configuration to {file_path}")

        elif args.config_action == "import":
            if not args.file:
                print("Error: File path required for 'import'")
                return 1
            config.import_config(args.file, merge=args.merge)
            action = "Merged" if args.merge else "Imported"
            print(f"✅ {action} configuration from {args.file}")

        elif args.config_action == "validate":
            issues = config.validate()
            if issues:
                print("❌ Configuration issues found:")
                for issue in issues:
                    print(f"  • {issue}")
                return 1
            else:
                print("✅ Configuration is valid")

        elif args.config_action == "doctor":
            diagnosis = config.doctor()
            print("🔍 Configuration Health Check")
            print("=" * 40)
            print(f"Config file: {diagnosis['config_path']}")
            print(f"Config exists: {'✅' if diagnosis['config_exists'] else '❌'}")
            print()

            if diagnosis["issues"]:
                print("❌ Issues found:")
                for issue in diagnosis["issues"]:
                    print(f"  • {issue}")
                print()

            if diagnosis["suggestions"]:
                print("💡 Suggestions:")
                for suggestion in diagnosis["suggestions"]:
                    print(f"  • {suggestion}")
            else:
                print("✅ No issues found")

    except Exception as e:
        print(f"Config error: {e}")
        return 1


def cmd_web(args):
    """Handle 'llmswap web' command"""
    # Check if Flask is available
    try:
        from llmswap.web import WEB_AVAILABLE
    except ImportError:
        WEB_AVAILABLE = False

    if not WEB_AVAILABLE:
        print("❌ Web UI requires additional dependencies")
        print("\nInstall with:")
        print("  pip install llmswap[web]")
        print("\nOr use Homebrew:")
        print("  brew install llmswap")
        return 1

    # Import server
    from llmswap.web import start_server

    # Start server with provided options
    try:
        start_server(
            host=args.host,
            port=args.port,
            debug=False,
            open_browser=not args.no_browser,
        )
    except KeyboardInterrupt:
        print("\n\n👋 Web UI stopped")
        return 0
    except Exception as e:
        print(f"❌ Error starting web UI: {e}")
        return 1


def cmd_shadow(args):
    """Replay a sample dataset against baseline and candidate models to verify swap parity."""
    from .best_answer import load_customer_env
    from .shadow import load_shadow_dataset, run_shadow_eval

    load_customer_env()
    try:
        samples = load_shadow_dataset(args.dataset)
        report = run_shadow_eval(
            samples,
            baseline=args.baseline,
            candidate=args.candidate,
            data_policy=args.data_policy,
            min_parity=args.min_parity,
        )
        if args.format == "json":
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(f"Shadow Eval: {report.baseline} vs {report.candidate}")
            print(
                f"Passed: {report.passed_count}/{report.sample_count} "
                f"({report.parity_rate * 100:.1f}%) | "
                f"Schema pass: {report.schema_pass_rate * 100:.1f}% | "
                f"Recommendation: {report.recommendation}"
            )
            for case in report.cases:
                mark = "PASS" if case.passed else "FAIL"
                print(
                    f"  [{mark}] {case.sample_id}: score={case.parity_score:.2f} "
                    f"({'; '.join(case.reasons)})"
                )
        return 0 if report.recommendation == "swap_safe" else 1
    except (LLMSwapError, ValueError, OSError, json.JSONDecodeError) as error:
        if getattr(args, "format", "text") == "json":
            print(
                json.dumps(
                    {"error": type(error).__name__, "message": str(error)}, indent=2
                )
            )
        else:
            print(f"Error: {error}")
        return 1


def cmd_mcp(args):
    """Connect to an MCP server using the natural-language MCP client."""
    from .cli.mcp_cli import NaturalLanguageMCPSession
    from .security import safe_error_string

    session = None
    try:
        session = NaturalLanguageMCPSession(
            url=args.url,
            command=args.mcp_server_command,
            provider=args.mcp_provider or args.provider or "auto",
            model=args.model,
            api_key=None,
            quiet=args.mcp_quiet or args.quiet,
            no_color=args.no_color,
            auto_approve=args.yes,
            allow_private_network=args.allow_private_network,
            data_policy=args.data_policy,
        )
        session.run()
        return 0
    except Exception as error:
        print(f"MCP session failed: {safe_error_string(error)}", file=sys.stderr)
        return 1
    finally:
        if session is not None:
            session.close()


def cmd_models(args):
    """List, sync, or check model lifecycle and capabilities."""
    from .catalog import (
        BUILTIN_TIER_ALIASES,
        check_model_lifecycle,
        list_catalog_models,
        sync_catalog,
    )
    from .routing import configured_models

    action = args.models_action
    try:
        if action == "sync":
            summary = sync_catalog(
                providers=[args.provider] if args.provider else None,
                include_remote=bool(args.remote or args.remote_url),
                remote_url=args.remote_url,
                timeout_seconds=float(args.timeout),
            )
            if args.format == "json":
                print(json.dumps(summary, indent=2))
            else:
                print(f"Synced catalog cache: {summary['cache_path']}")
                print(f"Total cached models: {summary['total_models']}")
                for source, count in sorted(summary["synced_counts"].items()):
                    print(f"  - {source}: {count} models")
                for source, err in sorted(summary["errors"].items()):
                    print(f"  ! {source}: {err}")
            return 0 if not summary["errors"] or summary["synced_counts"] else 1

        if action == "check":
            models_map = configured_models()
            selected = [args.provider] if args.provider else list(models_map.keys())
            report = []
            has_warnings = False
            for prov in selected:
                model_id = models_map.get(prov)
                if not model_id:
                    continue
                lifecycle = check_model_lifecycle(prov, model_id)
                entry = lifecycle.to_dict()
                report.append(entry)
                if lifecycle.is_deprecated_or_retired:
                    has_warnings = True
            if args.format == "json":
                print(
                    json.dumps(
                        {"has_warnings": has_warnings, "models": report}, indent=2
                    )
                )
            else:
                for entry in report:
                    status = entry["status"].upper()
                    extra = ""
                    if entry.get("sunset_date"):
                        extra += f" (sunset: {entry['sunset_date']})"
                    if entry.get("replacement"):
                        extra += f" -> {entry['replacement']}"
                    print(
                        f"{entry['provider']:12} {entry['model']:32} [{status}]{extra}"
                    )
            return 0

        # Default action: list
        catalog = list_catalog_models(provider=args.provider)
        if args.format == "json":
            print(
                json.dumps(
                    {
                        "models": catalog,
                        "tier_aliases": (
                            {args.provider: BUILTIN_TIER_ALIASES.get(args.provider, {})}
                            if args.provider
                            else BUILTIN_TIER_ALIASES
                        ),
                    },
                    indent=2,
                )
            )
        else:
            for prov, items in catalog.items():
                aliases = BUILTIN_TIER_ALIASES.get(prov, {})
                alias_str = ", ".join(f"{k}={v}" for k, v in sorted(aliases.items()))
                print(f"\n[{prov}] aliases: {alias_str}")
                for item in items:
                    caps = item.get("capabilities", {})
                    flags = [
                        label
                        for flag, label in (
                            (caps.get("reasoning"), "reasoning"),
                            (caps.get("tools"), "tools"),
                            (caps.get("structured_outputs"), "json"),
                            (caps.get("vision"), "vision"),
                        )
                        if flag
                    ]
                    print(f"  {item['id']:32} {item['status']:10} ({', '.join(flags)})")
        return 0
    except Exception as exc:
        if args.format == "json":
            print(json.dumps({"error": type(exc).__name__, "message": str(exc)}))
        else:
            print(f"Error: {exc}")
        return 1


def main():
    """Main CLI entry point"""
    # CLI commands consistently discover project/home credentials while
    # preserving explicitly exported environment variables.
    from .best_answer import load_customer_env

    load_customer_env()
    parser = argparse.ArgumentParser(
        prog="llmswap",
        description="Lightweight CLI to call, swap, compare, and secure 15+ LLM providers and MCP tools in-process.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  llmswap run "Summarize this decision" --profile balanced
  llmswap run "Extract the invoice" --schema invoice.schema.json
  llmswap run "Keep this local" --profile private
  llmswap ask "What is Python?"
  llmswap --provider openai best "Explain this decision"
  llmswap chat
  llmswap mcp --command npx -y @modelcontextprotocol/server-filesystem /tmp
  llmswap providers
  llmswap doctor
  llmswap config show
        """,
    )

    # Global options
    parser.add_argument(
        "--provider",
        "-p",
        choices=[
            "anthropic",
            "openai",
            "gemini",
            "cohere",
            "perplexity",
            "watsonx",
            "groq",
            "ollama",
            "xai",
            "sarvam",
        ],
        help="LLM provider to use",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="Disable response caching"
    )
    parser.add_argument(
        "--quiet", "-q", action="store_true", help="Suppress tips and extra output"
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f'llmswap {__import__("llmswap").__version__}',
    )

    # Subcommands
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # v6 run command - policy-aware routing and structured results
    run_parser = subparsers.add_parser(
        "run", help="Route, protect, and run a request using the v6 runtime"
    )
    run_parser.add_argument("prompt", help="Prompt or task to run")
    run_parser.add_argument(
        "--profile",
        choices=["balanced", "quality", "speed", "cost", "private", "research"],
        default="balanced",
        help="Routing goal (default: balanced)",
    )
    run_parser.add_argument(
        "--data-policy",
        choices=["balanced", "strict", "redact", "off"],
        default="balanced",
        help="Outbound sensitive-data policy (default: balanced)",
    )
    run_parser.add_argument("--schema", help="Path to a JSON Schema output contract")
    run_parser.add_argument(
        "--model",
        help="Exact model for the provider selected with the global --provider option",
    )
    run_parser.add_argument(
        "--schema-retries",
        type=int,
        choices=range(0, 4),
        default=1,
        help="Bounded repairs for invalid structured output (default: 1)",
    )
    run_parser.add_argument(
        "--reasoning-effort",
        choices=["none", "minimal", "low", "medium", "high", "max"],
        help="Portable reasoning effort translated per provider",
    )
    run_parser.add_argument("--max-tokens", type=int, help="Max output tokens override")
    run_parser.add_argument("--temperature", type=float, help="Sampling temperature")
    run_parser.add_argument("--require-tools", action="store_true")
    run_parser.add_argument("--require-reasoning", action="store_true")
    run_parser.add_argument("--local-only", action="store_true")
    run_parser.add_argument(
        "--allow-provider", action="append", choices=get_provider_names()
    )
    run_parser.add_argument(
        "--exclude-provider", action="append", choices=get_provider_names()
    )
    run_parser.add_argument(
        "--max-provider-attempts", type=int, choices=range(1, 11), default=3
    )
    run_parser.add_argument(
        "--dry-run", action="store_true", help="Explain without calling a model"
    )
    run_parser.add_argument("--explain-route", action="store_true")
    run_parser.add_argument("--format", choices=["text", "json"], default="text")

    # ask command
    ask_parser = subparsers.add_parser("ask", help="Ask a quick question")
    ask_parser.add_argument("question", help="Question to ask")
    ask_parser.add_argument(
        "--model",
        help="Model name or logical tier alias (e.g. @fast, @flagship)",
    )
    ask_parser.add_argument(
        "--reasoning-effort",
        choices=["none", "minimal", "low", "medium", "high", "max"],
        help="Portable reasoning effort translated per provider",
    )
    ask_parser.add_argument("--max-tokens", type=int, help="Max output tokens override")
    ask_parser.add_argument("--temperature", type=float, help="Sampling temperature")
    ask_parser.add_argument(
        "--data-policy",
        choices=["balanced", "strict", "redact", "off"],
        default="balanced",
        help="Outbound sensitive-data policy (default: balanced)",
    )

    # best command - synthesize independent candidate answers
    best_parser = subparsers.add_parser(
        "best", help="Produce one cross-checked answer from independent responses"
    )
    best_parser.add_argument("question", help="Question or task to solve")
    best_parser.add_argument(
        "--models",
        nargs="+",
        metavar="PROVIDER:MODEL",
        help="Candidate models; defaults to independent drafts from the primary model",
    )
    best_parser.add_argument(
        "--judge",
        metavar="PROVIDER:MODEL",
        help="Synthesis model; defaults to the primary provider and model",
    )
    best_parser.add_argument(
        "--model",
        dest="best_model",
        help="Primary model override for automatic same-provider mode",
    )
    best_parser.add_argument(
        "--candidates",
        type=int,
        choices=range(2, 6),
        default=3,
        metavar="2-5",
        help="Number of automatic candidates (default: 3)",
    )
    best_parser.add_argument(
        "--allow-cross-provider-sharing",
        action="store_true",
        help="Consent to send candidate outputs to a judge on another provider",
    )
    best_parser.add_argument(
        "--show-candidates",
        action="store_true",
        help="Display the independent responses after the synthesized answer",
    )
    best_parser.add_argument(
        "--format", choices=["text", "json"], default="text", help="Output format"
    )
    best_parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Total Best Answer deadline in seconds (default: 120, maximum: 600)",
    )
    best_parser.add_argument(
        "--data-policy",
        choices=["balanced", "strict", "redact", "off"],
        default="balanced",
        help="Outbound sensitive-data policy (default: balanced)",
    )

    # chat command
    chat_parser = subparsers.add_parser("chat", help="Start interactive chat")
    chat_parser.add_argument(
        "--data-policy",
        choices=["balanced", "strict", "redact", "off"],
        default="balanced",
        help="Outbound sensitive-data policy (default: balanced)",
    )

    # config command - Configuration management (consolidated single block)
    config_parser = subparsers.add_parser("config", help="Manage llmswap configuration")
    config_parser.add_argument(
        "config_action",
        choices=[
            "set",
            "get",
            "unset",
            "show",
            "list",
            "reset",
            "export",
            "import",
            "validate",
            "doctor",
        ],
        help="Configuration action to perform",
    )
    config_parser.add_argument(
        "key", nargs="?", help="Configuration key (e.g., provider.default)"
    )
    config_parser.add_argument(
        "value", nargs="?", help="Configuration value for set action"
    )
    config_parser.add_argument(
        "--file", "-f", help="File path for import/export operations"
    )
    config_parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge imported config instead of replacing",
    )
    config_parser.add_argument(
        "--confirm", action="store_true", help="Skip confirmation prompts"
    )

    # providers command - Show provider status table
    providers_parser = subparsers.add_parser(
        "providers", help="Show all providers and their status"
    )
    providers_parser.add_argument(
        "--format", choices=["table", "json"], default="table", help="Output format"
    )
    providers_parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify providers with real API calls (health check)",
    )
    providers_parser.add_argument(
        "--provider", type=str, help="Verify specific provider only"
    )
    providers_parser.add_argument(
        "--timeout",
        type=int,
        default=10,
        help="Timeout for verification in seconds (default: 10)",
    )

    # doctor command - installation and provider readiness diagnostics
    doctor_parser = subparsers.add_parser(
        "doctor", help="Diagnose installation, providers, models, and MCP readiness"
    )
    doctor_parser.add_argument(
        "--live",
        action="store_true",
        help="Verify configured credentials with real provider calls",
    )
    doctor_parser.add_argument(
        "--provider",
        choices=get_provider_names(),
        help="Limit diagnostics to one provider",
    )
    doctor_parser.add_argument(
        "--format", choices=["table", "json"], default="table", help="Output format"
    )
    doctor_parser.add_argument(
        "--timeout", type=int, default=10, help="Live-check timeout in seconds"
    )

    # web command
    web_parser = subparsers.add_parser(
        "web", help="Start local web UI for comparing models"
    )
    web_parser.add_argument(
        "--host", default="127.0.0.1", help="Host to bind to (default: 127.0.0.1)"
    )
    web_parser.add_argument(
        "--port", type=int, default=5005, help="Port to listen on (default: 5005)"
    )
    web_parser.add_argument(
        "--no-browser", action="store_true", help="Do not automatically open browser"
    )

    # mcp command - natural-language client for local or remote MCP servers
    mcp_parser = subparsers.add_parser(
        "mcp", help="Chat with an MCP server using natural language"
    )
    mcp_connection = mcp_parser.add_mutually_exclusive_group(required=True)
    mcp_connection.add_argument("--url", help="Remote MCP Streamable HTTP URL")
    mcp_connection.add_argument(
        "--command",
        dest="mcp_server_command",
        nargs=argparse.REMAINDER,
        metavar="CMD",
        help="Command used to start a local MCP server",
    )
    mcp_parser.add_argument(
        "--provider",
        dest="mcp_provider",
        choices=["auto", "anthropic", "openai", "gemini", "groq", "xai"],
        help="Reasoning provider (default: auto-detect)",
    )
    mcp_parser.add_argument("--model", help="Specific model ID")
    mcp_parser.add_argument(
        "--quiet", dest="mcp_quiet", action="store_true", help="Minimal output"
    )
    mcp_parser.add_argument(
        "--no-color", action="store_true", help="Disable colors and rich UI"
    )
    mcp_parser.add_argument(
        "--yes",
        action="store_true",
        help="Approve read-only MCP tool calls for this session",
    )
    mcp_parser.add_argument(
        "--allow-private-network",
        action="store_true",
        help="Allow a remote MCP URL with a private IP address",
    )
    mcp_parser.add_argument(
        "--data-policy",
        choices=["balanced", "strict", "redact", "off"],
        default="balanced",
        help="Policy for prompts and MCP tool results sent to the LLM",
    )

    # shadow / verify command - eval-verified model swapping
    shadow_parser = subparsers.add_parser(
        "shadow",
        aliases=["verify"],
        help="Replay samples against baseline and candidate models to prove swap parity",
    )
    shadow_parser.add_argument(
        "--baseline", required=True, metavar="PROVIDER:MODEL", help="Baseline target"
    )
    shadow_parser.add_argument(
        "--candidate", required=True, metavar="PROVIDER:MODEL", help="Candidate target"
    )
    shadow_parser.add_argument(
        "--dataset", required=True, help="Path to JSONL or JSON array of replay samples"
    )
    shadow_parser.add_argument(
        "--min-parity",
        type=float,
        default=0.85,
        help="Minimum pass ratio required for swap_safe recommendation (default: 0.85)",
    )
    shadow_parser.add_argument(
        "--data-policy",
        choices=["balanced", "strict", "redact", "off"],
        default="balanced",
        help="Outbound sensitive-data policy (default: balanced)",
    )
    shadow_parser.add_argument("--format", choices=["text", "json"], default="text")

    # models command - list, sync, and check model lifecycle/capabilities
    models_parser = subparsers.add_parser(
        "models",
        help="List known models, sync live provider catalogs, or check deprecations",
    )
    models_parser.add_argument(
        "models_action",
        nargs="?",
        choices=["list", "sync", "check"],
        default="list",
        help="Action: list (default), sync (opt-in live discovery), or check (deprecations)",
    )
    models_parser.add_argument(
        "--provider",
        choices=get_provider_names(),
        help="Limit to one provider",
    )
    models_parser.add_argument(
        "--remote",
        action="store_true",
        help="Also fetch community/remote HTTPS JSON catalog (e.g. models.dev)",
    )
    models_parser.add_argument(
        "--remote-url",
        help="Custom HTTPS catalog JSON URL (overrides LLMSWAP_CATALOG_URL)",
    )
    models_parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="Discovery timeout in seconds (default: 10)",
    )
    models_parser.add_argument(
        "--format", choices=["table", "json"], default="table", help="Output format"
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    # Route to command handlers
    commands = {
        "run": cmd_run,
        "ask": cmd_ask,
        "best": cmd_best,
        "chat": cmd_chat,
        "config": cmd_config,
        "providers": cmd_providers,
        "doctor": cmd_doctor,
        "models": cmd_models,
        "web": cmd_web,
        "mcp": cmd_mcp,
        "shadow": cmd_shadow,
        "verify": cmd_shadow,
    }

    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
