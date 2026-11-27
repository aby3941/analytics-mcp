"""MCP adapter over AnalyticsTools (SPEC §7).

Run as `analytics-mcp` (stdio, for Claude Code and Claude Desktop) or
`analytics-mcp --http --port 8765` (streamable HTTP on 127.0.0.1). Logs go to stderr only:
on stdio, stdout is the MCP channel.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable
from typing import Any, TypeVar

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as McpToolError
from mcp.types import ToolAnnotations

from analytics_mcp import __version__
from analytics_mcp.config import Settings
from analytics_mcp.metrics import MAX_MONTHS
from analytics_mcp.seed import TABLES
from analytics_mcp.tools import AnalyticsTools, ToolError, open_tools

logger = logging.getLogger(__name__)

DEFAULT_PORT = 8765

_T = TypeVar("_T")

INSTRUCTIONS = (
    "Answers business questions about Brightdesk, a B2B helpdesk SaaS company, from its "
    "database (2024-01 to 2025-12). Prefer get_metric for anything a listed metric covers "
    "(call list_metrics to see them): each metric has one agreed definition. Use run_sql "
    "only for questions the metrics cannot answer. run_sql is read-only PostgreSQL over the "
    "tables in schema saas; check describe_table before writing SQL. Months are written "
    "YYYY-MM. Money is in EUR; ratios are decimal shares."
)

_READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)


def build_server(tools: AnalyticsTools) -> MCPServer:
    """An MCP server named `analytics` exposing the five tools."""
    server = MCPServer(name="analytics", instructions=INSTRUCTIONS, version=__version__)

    @server.tool(
        description="List the tables in schema saas with what each holds and its exact row count.",
        annotations=_READ_ONLY,
    )
    def list_tables() -> list[dict[str, Any]]:
        return _as_mcp_error(tools.list_tables)

    @server.tool(
        description="Describe one table: its columns with their PostgreSQL types and "
        f"meanings. `table` is one of: {', '.join(TABLES)}. Call this before writing SQL.",
        annotations=_READ_ONLY,
    )
    def describe_table(table: str) -> dict[str, Any]:
        return _as_mcp_error(lambda: tools.describe_table(table))

    @server.tool(
        description="List the semantic-layer metrics: name, agreed definition, unit and the "
        "dimensions each can be grouped by.",
        annotations=_READ_ONLY,
    )
    def list_metrics() -> list[dict[str, Any]]:
        return _as_mcp_error(tools.list_metrics)

    @server.tool(
        description="Compute a metric for each calendar month from start_month to end_month "
        f"(inclusive, YYYY-MM, at most {MAX_MONTHS} months), optionally grouped by one of the "
        "metric's dimensions (group_by). Returns rows of [month, value] or "
        "[month, group, value]. Use this for any question a listed metric answers.",
        annotations=_READ_ONLY,
    )
    def get_metric(
        metric: str, start_month: str, end_month: str, group_by: str | None = None
    ) -> dict[str, Any]:
        return _as_mcp_error(lambda: tools.get_metric(metric, start_month, end_month, group_by))

    @server.tool(
        description="Run one read-only PostgreSQL SELECT (WITH, UNION, INTERSECT and EXCEPT "
        "allowed) over the tables in schema saas, for questions no metric answers. Writes, "
        "DDL, system catalogs and uncommon functions are rejected; rows are capped by an "
        "added LIMIT and the query is cancelled if it runs too long. Returns columns, rows "
        "and the SQL that was executed.",
        annotations=_READ_ONLY,
    )
    def run_sql(sql: str) -> dict[str, Any]:
        return _as_mcp_error(lambda: tools.run_sql(sql))

    return server


def _as_mcp_error(call: Callable[[], _T]) -> _T:
    """Turn a ToolError into the SDK's ToolError, which the client gets as an error result
    with this message (any other exception reaches the client only as a generic error)."""
    try:
        return call()
    except ToolError as exc:
        raise McpToolError(str(exc)) from exc


def serve(settings: Settings, *, http: bool = False, port: int = DEFAULT_PORT) -> None:
    """Connect as the read-only role and serve over stdio or streamable HTTP."""
    _configure_logging()
    with open_tools(settings) as tools:
        server = build_server(tools)
        if http:
            logger.info("serving streamable HTTP on http://127.0.0.1:%d/mcp", port)
            server.run("streamable-http", port=port)
        else:
            logger.info("serving on stdio")
            server.run("stdio")


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def main() -> None:
    """The `analytics-mcp` console script."""
    parser = argparse.ArgumentParser(
        prog="analytics-mcp", description="MCP server for Brightdesk business analytics."
    )
    parser.add_argument("--http", action="store_true", help="serve streamable HTTP")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="HTTP port")
    args = parser.parse_args()
    serve(Settings.from_env(), http=args.http, port=args.port)
