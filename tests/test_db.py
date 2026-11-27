"""SPEC §2 db.py: the result type and error type (behaviour against Postgres is in
test_integration.py)."""

from __future__ import annotations

import dataclasses
import inspect

import pytest


def test_query_result_fields_and_frozen():
    from analytics_mcp.db import QueryResult

    names = [f.name for f in dataclasses.fields(QueryResult)]
    assert set(names) == {
        "columns", "rows", "row_count", "truncated", "truncated_reason", "duration_ms"
    }  # fmt: skip
    result = QueryResult(
        columns=["a"], rows=[[1]], row_count=1, truncated=False, truncated_reason=None,
        duration_ms=2,
    )  # fmt: skip
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.row_count = 5  # type: ignore[misc]


def test_query_error_is_an_exception_with_a_message():
    from analytics_mcp.db import QueryError

    assert issubclass(QueryError, Exception)
    assert str(QueryError("query took longer than 5.0 s and was cancelled")) == (
        "query took longer than 5.0 s and was cancelled"
    )


def test_database_signature_defaults():
    from analytics_mcp.db import Database

    params = inspect.signature(Database.__init__).parameters
    assert list(params)[:4] == ["self", "dsn", "statement_timeout_ms", "max_rows"]
    assert params["statement_timeout_ms"].default == 5000
    assert params["max_rows"].default == 1000
    assert callable(Database.query) and callable(Database.close)


# --------------------------------------------------------------------------------------
# SPEC §12: size cap parameter, and a failed session setup closes the new connection
# --------------------------------------------------------------------------------------


def test_database_has_a_result_size_cap_parameter():
    from analytics_mcp.db import Database

    params = inspect.signature(Database.__init__).parameters
    assert params["max_result_bytes"].default == 2_000_000


class _FailingCursor:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, *args, **kwargs):
        import psycopg

        raise psycopg.OperationalError("session setup failed")

    def close(self):
        pass


class _ConnectionWhoseSetupFails:
    """Connects fine, but every statement on it fails (as a failing SET would)."""

    def __init__(self):
        self.closed = False
        self.broken = False
        self.autocommit = True
        self.close_calls = 0

    def execute(self, *args, **kwargs):
        import psycopg

        raise psycopg.OperationalError("session setup failed")

    def cursor(self, *args, **kwargs):
        return _FailingCursor()

    def close(self):
        self.closed = True
        self.close_calls += 1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def test_failed_session_setup_closes_the_connection(monkeypatch):
    import psycopg

    from analytics_mcp.db import Database, QueryError

    opened: list[_ConnectionWhoseSetupFails] = []

    def fake_connect(*args, **kwargs):
        conn = _ConnectionWhoseSetupFails()
        opened.append(conn)
        return conn

    monkeypatch.setattr(psycopg, "connect", fake_connect)
    monkeypatch.setattr(
        psycopg.Connection, "connect", classmethod(lambda cls, *a, **k: fake_connect())
    )
    db = Database("postgresql://ro:secret-pw@db.example:5432/x")
    for attempt in (1, 2):
        with pytest.raises(QueryError) as info:
            db.query("SELECT 1")
        assert "secret-pw" not in str(info.value)
        assert len(opened) == attempt, "each query tries a fresh connection"
        assert all(conn.closed for conn in opened), "a connection whose setup failed is closed"
    db.close()
