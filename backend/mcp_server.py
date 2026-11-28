"""MCP server exposing IntelliDesk's 4 specialized agents over stdio and Streamable HTTP."""

import argparse
from typing import Any

import uvicorn
from mcp.server.mcpserver import MCPServer

from backend.agents.specialists import run_specialist_agent
from backend.config import HOST
from backend.observability.logging import configure_logging, get_logger
from backend.observability.tracing import GraphTracer

configure_logging()
logger = get_logger("mcp_server")

mcp_server = MCPServer(
    name="intellidesk",
    instructions=(
        "IntelliDesk multi-agent MCP server exposing four specialized agents: "
        "pdf_qa, code_review, data_analysis, and debate."
    ),
)


async def _invoke_agent_tool(agent_name: str, query: str) -> dict[str, Any]:
    tracer = GraphTracer(query=query)
    tracer.routed_agent = agent_name
    result = await tracer.trace_node(
        agent_name,
        {"query": query, "transport": "mcp"},
        lambda: run_specialist_agent(agent_name, query),
    )
    tracer.finish(output=result["response"])
    return {
        "agent": agent_name,
        "provider": result["provider"],
        "model": result["model"],
        "response": result["response"],
        "trace_id": tracer.trace_id,
    }


@mcp_server.tool()
async def pdf_qa(query: str) -> dict[str, Any]:
    """Answer questions over uploaded/indexed PDFs using IntelliDesk's PDF QA agent."""
    return await _invoke_agent_tool("pdf_qa", query)


@mcp_server.tool()
async def code_review(query: str) -> dict[str, Any]:
    """Review, audit, debug, or refactor code using IntelliDesk's Code Review agent."""
    return await _invoke_agent_tool("code_review", query)


@mcp_server.tool()
async def data_analysis(query: str) -> dict[str, Any]:
    """Analyze datasets, metrics, SQL, or statistics using IntelliDesk's Data Analysis agent."""
    return await _invoke_agent_tool("data_analysis", query)


@mcp_server.tool()
async def debate(query: str) -> dict[str, Any]:
    """Compare pros, cons, and architectural trade-offs using IntelliDesk's Debate agent."""
    return await _invoke_agent_tool("debate", query)


def create_mcp_http_app(*, stateless_http: bool = True, json_response: bool = True):
    """Build the Starlette ASGI app serving MCP over Streamable HTTP (/mcp)."""
    return mcp_server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=stateless_http,
        json_response=json_response,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IntelliDesk MCP server.")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport mode (stdio or streamable-http).",
    )
    parser.add_argument("--host", default=HOST, help="Bind host for HTTP transport.")
    parser.add_argument("--port", type=int, default=8001, help="Bind port for HTTP transport.")
    args = parser.parse_args()

    if args.transport == "stdio":
        logger.info(
            "Starting IntelliDesk MCP server",
            extra={"event": "mcp_start", "mode": "stdio"},
        )
        mcp_server.run(transport="stdio")
        return

    logger.info(
        "Starting IntelliDesk MCP HTTP server",
        extra={
            "event": "mcp_start",
            "mode": "streamable-http",
            "host": args.host,
            "port": args.port,
        },
    )
    uvicorn.run(create_mcp_http_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
