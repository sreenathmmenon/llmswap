#!/usr/bin/env python3
"""
Agentic RAG: Compare Company Revenues from Quarterly Reports
==============================================================

This example demonstrates governed agentic RAG with tool calling:
- LLM decides which documents to search
- Multi-hop reasoning (search → extract → compare)
- Provider-neutral result formatting for Anthropic, OpenAI, Gemini, Groq, and xAI
- LLMSwap Execution Guard validation and explicit approval before local dispatch

Use Case:
    Compare financial metrics from multiple company quarterly reports.
    Example: "Which company had higher revenue in Q3 2024: Tesla or Ford?"

Dependencies:
    pip install chromadb pypdf2 llmswap

Usage:
    # Download quarterly reports first:
    # Tesla Q3 2024: https://ir.tesla.com/sec-filings
    # Ford Q3 2024: https://shareholder.ford.com/Investors/financials/quarterly-results/default.aspx

    python pdf_revenue_comparison.py tesla_q3_2024.pdf ford_q3_2024.pdf \
        --provider openai

Example Questions:
    - "Which company had higher revenue?"
    - "What was Tesla's operating income?"
    - "Compare the gross profit margins"
    - "What are the year-over-year growth rates?"
"""

import argparse
import ast
import json
import math
import operator
from pathlib import Path

from llmswap import ExecutionGuard, LLMClient, MCPToolDefinition, Tool
from llmswap.environment import load_customer_env
from llmswap.mcp import MCPError

# Global storage for vector databases
DOCUMENT_COLLECTIONS = {}

_MAX_EXPRESSION_LENGTH = 256
_MAX_EXPRESSION_NODES = 64
_MAX_EXPRESSION_DEPTH = 16
_MAX_ABSOLUTE_VALUE = 1e18
_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _bounded_number(value):
    """Return a finite, reasonably sized real number or reject it."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("only real numbers are supported")
    if not math.isfinite(value) or abs(value) > _MAX_ABSOLUTE_VALUE:
        raise ValueError("number is outside the supported range")
    return value


def _evaluate_node(node, depth=0):
    """Evaluate one node from the calculator's restricted expression grammar."""
    if depth > _MAX_EXPRESSION_DEPTH:
        raise ValueError("expression is too deeply nested")
    if isinstance(node, ast.Expression):
        return _evaluate_node(node.body, depth + 1)
    if isinstance(node, ast.Constant):
        return _bounded_number(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        operand = _evaluate_node(node.operand, depth + 1)
        return _bounded_number(_UNARY_OPERATORS[type(node.op)](operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_node(node.left, depth + 1)
        right = _evaluate_node(node.right, depth + 1)
        if isinstance(node.op, ast.Pow) and abs(right) > 12:
            raise ValueError("exponent is outside the supported range")
        result = _BINARY_OPERATORS[type(node.op)](left, right)
        return _bounded_number(result)
    raise ValueError("expression contains an unsupported operation")


def evaluate_arithmetic(expression: str):
    """Evaluate bounded arithmetic without names, calls, or attribute access."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("expression must be a non-empty string")
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        raise ValueError("expression is too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("expression is not valid arithmetic") from exc
    if sum(1 for _ in ast.walk(tree)) > _MAX_EXPRESSION_NODES:
        raise ValueError("expression is too complex")
    return _evaluate_node(tree)


def load_pdf_to_vectordb(pdf_path: str, company_name: str):
    """Load PDF and create vector database for searching."""
    import chromadb
    from chromadb.utils import embedding_functions
    from PyPDF2 import PdfReader

    reader = PdfReader(pdf_path)

    chunks = []
    for page_num, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

        for para in paragraphs:
            chunks.append(f"[{company_name} - Page {page_num + 1}] {para}")

    # Create ChromaDB collection
    client = chromadb.Client()
    embedding_fn = embedding_functions.DefaultEmbeddingFunction()

    collection = client.get_or_create_collection(
        name=f"{company_name.lower()}_docs", embedding_function=embedding_fn
    )

    collection.add(
        documents=chunks, ids=[f"{company_name}_chunk_{i}" for i in range(len(chunks))]
    )

    DOCUMENT_COLLECTIONS[company_name] = collection
    print(f"✅ Loaded {len(chunks)} chunks from {company_name} report")


def search_company_document(company: str, query: str) -> str:
    """
    Tool function: Search a specific company's quarterly report.

    Args:
        company: Company name (e.g., "Tesla", "Ford")
        query: Search query (e.g., "revenue", "operating income")

    Returns:
        Relevant excerpts from the company's report
    """
    if company not in DOCUMENT_COLLECTIONS:
        return f"Error: No document loaded for {company}. Available: {list(DOCUMENT_COLLECTIONS.keys())}"

    collection = DOCUMENT_COLLECTIONS[company]
    results = collection.query(query_texts=[query], n_results=3)

    # Return top results
    excerpts = "\n\n".join(results["documents"][0])
    return f"Results from {company} report:\n{excerpts}"


def calculate(expression: str) -> str:
    """
    Tool function: Perform mathematical calculations.

    Args:
        expression: Math expression (e.g., "125.6 - 112.3")

    Returns:
        Calculation result
    """
    try:
        result = evaluate_arithmetic(expression)
        return f"{expression} = {result}"
    except (ArithmeticError, TypeError, ValueError) as e:
        return f"Error calculating: {e!s}"


def _execution_definition(tool: Tool) -> MCPToolDefinition:
    """Snapshot a local tool so Execution Guard can validate every proposal."""
    return MCPToolDefinition.from_mcp_tool(
        server="local_reports",
        registered_name=tool.name,
        raw_tool={
            "name": tool.name,
            "description": tool.description,
            "inputSchema": tool.input_schema,
        },
    )


def _approve_tool_call(invocation) -> bool:
    """Require a human to approve the exact validated argument snapshot."""
    print(f"\nProposed tool: {invocation.tool.registered_name}")
    print(json.dumps(invocation.arguments, indent=2, sort_keys=True))
    return input("Approve this call? [y/N]: ").strip().lower() in {"y", "yes"}


def _dispatch_local_tool(_server, tool_name, arguments, _timeout):
    """Dispatch only the two explicitly registered, side-effect-free tools."""
    if tool_name == "search_company_document":
        return search_company_document(arguments["company"], arguments["query"])
    if tool_name == "calculate":
        return calculate(arguments["expression"])
    raise ValueError("unregistered local tool")


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("company1_pdf", help="first quarterly-report PDF")
    parser.add_argument("company2_pdf", help="second quarterly-report PDF")
    parser.add_argument(
        "--provider",
        choices=("anthropic", "openai", "gemini", "groq", "xai"),
        default="openai",
        help="configured tool-calling provider (default: openai)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    load_customer_env()

    # Parse command line
    company1_pdf = args.company1_pdf
    company2_pdf = args.company2_pdf

    # Extract company names from filenames
    company1 = Path(company1_pdf).stem.split("_")[0].title()
    company2 = Path(company2_pdf).stem.split("_")[0].title()

    print("📊 Company Revenue Comparison Agent")
    print("=" * 50)
    print(f"Company A: {company1}")
    print(f"Company B: {company2}")
    print()

    # Load both PDFs into vector databases
    print("📄 Loading quarterly reports...")
    load_pdf_to_vectordb(company1_pdf, company1)
    load_pdf_to_vectordb(company2_pdf, company2)
    print()

    # Define tools for the LLM
    search_tool = Tool(
        name="search_company_document",
        description=f"Search quarterly reports. Available companies: {company1}, {company2}. Use this to find financial metrics like revenue, income, expenses, etc.",
        parameters={
            "company": {
                "type": "string",
                "description": f"Company name: either '{company1}' or '{company2}'",
            },
            "query": {
                "type": "string",
                "description": "What to search for (e.g., 'total revenue', 'operating income', 'gross profit')",
            },
        },
        required=["company", "query"],
        input_schema={
            "type": "object",
            "properties": {
                "company": {"type": "string", "enum": [company1, company2]},
                "query": {"type": "string", "minLength": 1, "maxLength": 500},
            },
            "required": ["company", "query"],
            "additionalProperties": False,
        },
    )

    calculator_tool = Tool(
        name="calculate",
        description="Perform mathematical calculations for comparing numbers or computing percentages",
        parameters={
            "expression": {
                "type": "string",
                "description": "Math expression to evaluate (e.g., '(125.6 - 112.3) / 112.3 * 100' for percentage change)",
            }
        },
        required=["expression"],
        input_schema={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": _MAX_EXPRESSION_LENGTH,
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    )

    definitions = {
        tool.name: _execution_definition(tool)
        for tool in (search_tool, calculator_tool)
    }
    guard = ExecutionGuard()

    # Interactive loop
    print("🤖 Agent ready! Ask questions about the reports.")
    print("Examples:")
    print('  - "Which company had higher revenue?"')
    print(f'  - "What was {company1}\'s operating income?"')
    print('  - "Compare their gross profit margins"')
    print()
    print("Type 'exit' to quit\n")

    with LLMClient(
        provider=args.provider, fallback=False, workspace_enabled=False
    ) as client:
        while True:
            question = input("❓ Your question: ").strip()

            if question.lower() in ["exit", "quit", "q"]:
                break

            if not question:
                continue

            print("\n🔄 Agent thinking...\n")

            # Build conversation
            messages = [{"role": "user", "content": question}]

            # Agent loop: LLM can call tools multiple times
            max_iterations = 5
            for _iteration in range(max_iterations):
                response = client.chat(messages, tools=[search_tool, calculator_tool])

                tool_calls = getattr(response, "tool_calls", None) or []

                if not tool_calls:
                    print(f"✨ Answer:\n{response.content}\n")
                    print("-" * 50 + "\n")
                    break

                results = []
                for tool_call in tool_calls:
                    definition = definitions.get(tool_call.name)
                    if definition is None:
                        result = "Tool rejected: it is not registered locally."
                    else:
                        try:
                            invocation = guard.prepare(definition, tool_call.arguments)
                            result = guard.execute(
                                invocation,
                                _dispatch_local_tool,
                                approval_handler=_approve_tool_call,
                            )
                        except MCPError as error:
                            result = f"Tool rejected by Execution Guard: {error}"

                    print(f"Tool result: {str(result)[:200]}")
                    results.append({"content": result})

                messages.extend(
                    client.format_tool_results(tool_calls, results, response)
                )
            else:
                print("⚠️  Max iterations reached. Agent might need more steps.\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
