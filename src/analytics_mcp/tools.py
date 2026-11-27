"""The five analytics tools, independent of any transport (SPEC §6).

The MCP server only adapts these methods. Every call, successful or not, is written to the
audit log exactly once. `open_tools()` builds them from the settings for both the server
and the CLI.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, TypeVar

from analytics_mcp import metrics
from analytics_mcp.audit import AuditLog
from analytics_mcp.config import Settings
from analytics_mcp.db import Database, QueryError, QueryResult
from analytics_mcp.guard import check_sql
from analytics_mcp.seed import SCHEMA, TABLES

logger = logging.getLogger(__name__)

ALLOWED_TABLES: frozenset[str] = frozenset(TABLES)

_T = TypeVar("_T")

# Comments and exact row counts of the six tables, in a fixed order. Built only from the
# constant table names.
_LIST_TABLES_SQL = (
    "\nUNION ALL\n".join(
        f"SELECT {position} AS position, '{table}' AS table_name, "
        f"obj_description('{SCHEMA}.{table}'::regclass, 'pg_class') AS description, "
        f"(SELECT count(*) FROM {SCHEMA}.{table}) AS row_count"
        for position, table in enumerate(TABLES)
    )
    + "\nORDER BY position"
)

_DESCRIBE_TABLE_SQL = """
SELECT a.attname, format_type(a.atttypid, a.atttypmod), col_description(a.attrelid, a.attnum),
       obj_description(a.attrelid, 'pg_class')
FROM pg_attribute a
WHERE a.attrelid = %(relation)s::regclass AND a.attnum > 0 AND NOT a.attisdropped
ORDER BY a.attnum"""


class ToolError(Exception):
    """A tool call failed. The message is shown to the AI and never contains internals."""


class AnalyticsTools:
    def __init__(self, db: Database, audit: AuditLog, max_rows: int = 1000):
        self._db = db
        self._audit = audit
        self._max_rows = max_rows

    def list_tables(self) -> list[dict]:
        """[{"table", "description", "row_count"}] for the six tables."""

        def action() -> tuple[list[dict], int]:
            result = self._query(_LIST_TABLES_SQL)
            tables = [
                {"table": table, "description": description, "row_count": row_count}
                for _, table, description, row_count in result.rows
            ]
            return tables, len(tables)

        return self._audited("list_tables", {}, action)

    def describe_table(self, table: str) -> dict:
        """{"table", "description", "columns": [{"name", "type", "description"}]}."""

        def action() -> tuple[dict, int]:
            name = _table_name(table)
            result = self._query(_DESCRIBE_TABLE_SQL, {"relation": f"{SCHEMA}.{name}"})
            columns = [
                {"name": column, "type": type_, "description": description}
                for column, type_, description, _ in result.rows
            ]
            description = result.rows[0][3] if result.rows else None
            return {"table": name, "description": description, "columns": columns}, len(columns)

        return self._audited("describe_table", {"table": table}, action)

    def list_metrics(self) -> list[dict]:
        """[{"name", "description", "unit", "dimensions"}] for every metric."""

        def action() -> tuple[list[dict], int]:
            catalogue = [
                {
                    "name": metric.name,
                    "description": metric.description,
                    "unit": metric.unit,
                    "dimensions": list(metric.dimensions),
                }
                for metric in metrics.METRICS.values()
            ]
            return catalogue, len(catalogue)

        return self._audited("list_metrics", {}, action)

    def get_metric(
        self, metric: str, start_month: str, end_month: str, group_by: str | None = None
    ) -> dict:
        """One row per month (and group): {"metric", "unit", "columns", "rows", ...}."""

        def action() -> tuple[dict, int]:
            try:
                result = metrics.get_metric(self._db, metric, start_month, end_month, group_by)
            except ValueError as exc:
                raise ToolError(str(exc)) from None
            except QueryError as exc:
                raise ToolError(str(exc)) from exc
            unit = metrics.METRICS[metric].unit
            return {"metric": metric, "unit": unit, **_result_dict(result)}, result.row_count

        arguments = {
            "metric": metric,
            "start_month": start_month,
            "end_month": end_month,
            "group_by": group_by,
        }
        return self._audited("get_metric", arguments, action)

    def run_sql(self, sql: str) -> dict:
        """Run one guarded read-only query: {"columns", "rows", "row_count", "truncated",
        "truncated_reason", "sql_executed"}."""

        def action() -> tuple[dict, int]:
            guarded = check_sql(sql, ALLOWED_TABLES, max_rows=self._max_rows)
            if not guarded.ok:
                raise ToolError(f"Query rejected: {guarded.reason}")
            result = self._query(guarded.sql)
            return {**_result_dict(result), "sql_executed": guarded.sql}, result.row_count

        return self._audited("run_sql", {"sql": sql}, action)

    # -- internals -------------------------------------------------------------------

    def _query(self, sql: str, params: dict | None = None) -> QueryResult:
        try:
            return self._db.query(sql, params)
        except QueryError as exc:  # chained, so callers can tell an unreachable database
            raise ToolError(str(exc)) from exc

    def _audited(
        self, tool: str, arguments: dict[str, Any], action: Callable[[], tuple[_T, int]]
    ) -> _T:
        """Run `action` (which returns the payload and its row count) and audit it once."""
        started = time.monotonic()
        try:
            payload, row_count = action()
        except ToolError as exc:
            self._record(tool, arguments, started, None, str(exc))
            raise
        except Exception as exc:
            logger.exception("tool %s failed unexpectedly", tool)
            self._record(tool, arguments, started, None, f"internal error ({type(exc).__name__})")
            raise
        self._record(tool, arguments, started, row_count, None)
        return payload

    def _record(
        self,
        tool: str,
        arguments: dict[str, Any],
        started: float,
        row_count: int | None,
        error: str | None,
    ) -> None:
        duration_ms = round((time.monotonic() - started) * 1000)
        self._audit.record(tool, arguments, error is None, row_count, duration_ms, error)


def _table_name(table: str) -> str:
    """One of the six tables, written with or without the `saas.` prefix."""
    name = table.strip().lower() if isinstance(table, str) else ""
    name = name.removeprefix(f"{SCHEMA}.")
    if name not in ALLOWED_TABLES:
        raise ToolError(f"Unknown table {table!r}. Tables: {', '.join(TABLES)}.")
    return name


def _result_dict(result: QueryResult) -> dict:
    return {
        "columns": result.columns,
        "rows": result.rows,
        "row_count": result.row_count,
        "truncated": result.truncated,
        "truncated_reason": result.truncated_reason,
    }


@contextmanager
def open_tools(settings: Settings) -> Iterator[AnalyticsTools]:
    """The tools as the server and the CLI use them: connected as the read-only role,
    audited to AUDIT_LOG, with one row limit for the guard and the database. The database
    connection is closed on exit."""
    db = Database(
        settings.analytics_dsn,
        statement_timeout_ms=settings.statement_timeout_ms,
        max_rows=settings.max_rows,
    )
    try:
        yield AnalyticsTools(db, AuditLog(settings.audit_log), max_rows=settings.max_rows)
    finally:
        db.close()
