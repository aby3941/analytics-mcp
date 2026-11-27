"""Read-only query execution against Postgres (SPEC §2).

Every query runs in its own read-only transaction with a statement timeout and
`search_path = saas`, and is always rolled back. Together with the SQL guard and the
read-only database role this gives three independent layers against writes.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from datetime import time as time_of_day
from decimal import Decimal
from typing import Any

import psycopg

from analytics_mcp.seed import SCHEMA

logger = logging.getLogger(__name__)

_CONNECT_TIMEOUT_S = 10
_JSON_NATIVE = (str, int, float, bool)


@dataclass(frozen=True)
class QueryResult:
    columns: list[str]
    rows: list[list]  # JSON-safe: Decimal -> str, date/datetime -> ISO string
    row_count: int  # rows returned (<= max_rows)
    truncated: bool  # True if more rows were available than were returned
    truncated_reason: str | None  # "rows" (max_rows) or "size" (max_result_bytes) or None
    duration_ms: int


class QueryError(Exception):
    """A query failed. The message is safe to show: no stack trace, no connection string."""


class DatabaseUnavailable(QueryError):
    """The database could not be reached."""


class Database:
    """One lazily opened connection, reopened when it is closed or broken.

    Queries are serialised by a lock, so an instance can be shared between threads.
    """

    def __init__(
        self,
        dsn: str,
        statement_timeout_ms: int = 5000,
        max_rows: int = 1000,
        max_result_bytes: int = 2_000_000,
    ):
        if statement_timeout_ms <= 0 or max_rows <= 0 or max_result_bytes <= 0:
            raise ValueError("statement_timeout_ms, max_rows and max_result_bytes must be positive")
        self._dsn = dsn
        self._statement_timeout_ms = int(statement_timeout_ms)
        self._max_rows = int(max_rows)
        self._max_result_bytes = int(max_result_bytes)
        self._lock = threading.Lock()
        self._conn: psycopg.Connection | None = None

    def query(self, sql: str, params: Sequence | Mapping | None = None) -> QueryResult:
        """Run one statement read-only and return at most `max_rows` rows whose JSON form
        fits in `max_result_bytes`."""
        with self._lock:
            conn = self._connection()
            started = time.monotonic()
            try:
                columns, rows, truncated_reason = self._run(conn, sql, params)
            except psycopg.Error as exc:
                raise self._query_error(conn, exc) from None
        duration_ms = round((time.monotonic() - started) * 1000)
        logger.debug("query returned %d rows in %d ms", len(rows), duration_ms)
        return QueryResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated_reason is not None,
            truncated_reason=truncated_reason,
            duration_ms=duration_ms,
        )

    def close(self) -> None:
        with self._lock:
            self._discard()

    # -- internals -------------------------------------------------------------------

    def _connection(self) -> psycopg.Connection:
        if self._conn is not None and (self._conn.closed or self._conn.broken):
            self._discard()
        if self._conn is None:
            self._conn = self._open()
        return self._conn

    def _open(self) -> psycopg.Connection:
        try:
            conn = psycopg.connect(
                self._dsn,
                autocommit=True,
                connect_timeout=_CONNECT_TIMEOUT_S,
                application_name="analytics-mcp",
            )
        except psycopg.Error as exc:
            # DEBUG only: the caller reports DatabaseUnavailable (the CLI as its one error
            # line, the MCP server as a logged tool error), so a log line here repeats it.
            logger.debug("database connection failed: %s", type(exc).__name__)
            raise DatabaseUnavailable("could not connect to the database") from None
        try:
            # Timestamps in and out are UTC, like the data and the metric definitions.
            conn.execute("SET TIME ZONE 'UTC'")
        except psycopg.Error as exc:
            conn.close()
            logger.info("database session setup failed: %s", type(exc).__name__)
            raise QueryError("could not set up the database session") from None
        return conn

    def _run(
        self, conn: psycopg.Connection, sql: str, params: Sequence | Mapping | None
    ) -> tuple[list[str], list[list], str | None]:
        with conn.cursor() as cursor:
            cursor.execute("BEGIN READ ONLY")
            try:
                cursor.execute(f"SET LOCAL statement_timeout = {self._statement_timeout_ms}")
                cursor.execute(f"SET LOCAL search_path = {SCHEMA}")
                columns, rows, truncated_reason = self._fetch(cursor, sql, params)
                if columns is None:  # no rows came back to carry the column names
                    columns = _describe(conn, sql, params)
                return columns, rows, truncated_reason
            finally:
                _rollback(conn, cursor)

    def _fetch(
        self, cursor: psycopg.Cursor, sql: str, params: Sequence | Mapping | None
    ) -> tuple[list[str] | None, list[list], str | None]:
        """Stream the rows from the server one at a time, JSON-safe, until the row or the
        size cap would be passed. Returns the column names (None when no row came), the
        rows and the reason they were cut short, if they were.

        Stopping early cancels the rest of the query, so only one row at a time is held in
        memory, never the whole result. stream() uses the extended protocol (as
        binary=True does), which refuses to run more than one statement.
        """
        columns: list[str] | None = None
        rows: list[list] = []
        size = len("[]")  # the JSON size of `rows` so far
        for record in cursor.stream(sql, params, binary=True):
            if columns is None:
                columns = [column.name for column in cursor.description or ()]
            if len(rows) == self._max_rows:
                return columns, rows, "rows"
            row = [_json_safe(value) for value in record]
            added = len(json.dumps(row)) + (len(", ") if rows else 0)
            if size + added > self._max_result_bytes:
                return columns, rows, "size"
            rows.append(row)
            size += added
        return columns, rows, None

    def _query_error(self, conn: psycopg.Connection, exc: psycopg.Error) -> QueryError:
        lost = conn.broken or conn.closed
        if lost:
            self._discard()
        if isinstance(exc, psycopg.errors.QueryCanceled):
            seconds = _seconds(self._statement_timeout_ms)
            return QueryError(f"query took longer than {seconds} s and was cancelled")
        if lost and isinstance(exc, psycopg.OperationalError):
            logger.warning("database connection lost: %s", type(exc).__name__)
            return QueryError("the database connection was lost; please retry")
        # The server's primary message ("relation ... does not exist") helps fix the SQL
        # and never contains the connection string.
        message = exc.diag.message_primary or next(iter(str(exc).splitlines()), "")
        message = message or type(exc).__name__
        return QueryError(f"database error: {message}")

    def _discard(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


def _describe(conn: psycopg.Connection, sql: str, params: Sequence | Mapping | None) -> list[str]:
    """The column names of a query that returned no rows. Declaring a cursor plans the
    query without running it. A statement that is not a query has no columns."""
    try:
        with conn.cursor(name="amcp_describe") as cursor:
            cursor.execute(sql, params)
            return [column.name for column in cursor.description or ()]
    except psycopg.Error:
        return []


def _rollback(conn: psycopg.Connection, cursor: psycopg.Cursor) -> None:
    """End the read-only transaction. A connection that cannot roll back (for example one
    a COPY left busy) is closed, so the next query opens a fresh one instead of failing
    on it for ever."""
    if conn.broken:
        return
    try:
        cursor.execute("ROLLBACK")
    except psycopg.Error as exc:
        logger.warning("rollback failed, closing the connection: %s", type(exc).__name__)
        conn.close()


def _seconds(milliseconds: int) -> str:
    """500 -> '0.5', 5000 -> '5.0', 1250 -> '1.25'."""
    text = f"{milliseconds / 1000:.3f}".rstrip("0")
    return text + "0" if text.endswith(".") else text


def _interval_text(delta: timedelta) -> str:
    """An interval as [-]HH:MM:SS with total hours and one sign: 50 hours is '50:00:00' and
    -18 hours '-18:00:00' (str(timedelta) would say '2 days, 2:00:00' and
    '-1 day, 6:00:00')."""
    sign = "-" if delta < timedelta(0) else ""
    delta = abs(delta)
    minutes, seconds = divmod(delta.days * 86_400 + delta.seconds, 60)
    hours, minutes = divmod(minutes, 60)
    text = f"{sign}{hours:02d}:{minutes:02d}:{seconds:02d}"
    if delta.microseconds:
        text += f".{delta.microseconds:06d}".rstrip("0")
    return text


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, _JSON_NATIVE):
        return value
    if isinstance(value, Decimal):
        # Positional notation, and a plain "0" for any zero (psycopg can give 0E-20).
        return "0" if value.is_zero() else format(value, "f")
    if isinstance(value, datetime | date | time_of_day):
        return value.isoformat()
    if isinstance(value, timedelta):
        return _interval_text(value)
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    return str(value)
