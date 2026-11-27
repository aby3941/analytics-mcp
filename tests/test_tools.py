"""SPEC §6 tools.py: AnalyticsTools over a fake Database and a fake audit log."""

from __future__ import annotations

import json

import pytest
from support import METRIC_NAMES, TABLES


def _tools(db, audit, **kwargs):
    from analytics_mcp.tools import AnalyticsTools

    return AnalyticsTools(db, audit, **kwargs)


def _tool_error():
    from analytics_mcp.tools import ToolError

    return ToolError


def _guarded(sql: str, max_rows: int = 1000):
    from analytics_mcp.guard import check_sql

    return check_sql(sql, frozenset(TABLES), max_rows=max_rows)


def _query_error(message: str):
    from analytics_mcp.db import QueryError

    return QueryError(message)


# --------------------------------------------------------------------------------------
# run_sql
# --------------------------------------------------------------------------------------


def test_run_sql_executes_exactly_the_guarded_sql(fakes):
    result = fakes.result(["country", "n"], [["DE", 10], ["FR", 7]])
    db, audit = fakes.Database(result), fakes.Audit()
    sql = "SELECT country, count(*) AS n FROM customers GROUP BY country"

    out = _tools(db, audit).run_sql(sql)

    guarded = _guarded(sql)
    assert len(db.calls) == 1
    assert db.calls[0].sql == guarded.sql
    assert not db.calls[0].params
    assert out == {
        "columns": ["country", "n"],
        "rows": [["DE", 10], ["FR", 7]],
        "row_count": 2,
        "truncated": False,
        "truncated_reason": None,
        "sql_executed": guarded.sql,
    }
    json.dumps(out)


def test_run_sql_uses_the_tools_max_rows(fakes):
    import sqlglot

    db = fakes.Database()
    out = _tools(db, fakes.Audit(), max_rows=50).run_sql("SELECT * FROM customers LIMIT 500")
    expected = _guarded("SELECT * FROM customers LIMIT 500", max_rows=50).sql
    assert db.calls[0].sql == expected
    assert out["sql_executed"] == expected
    limit = sqlglot.parse_one(expected, read="postgres").args["limit"].expression
    assert int(limit.this) == 51  # max_rows + 1, so the DB layer can see there are more


@pytest.mark.parametrize("reason", ["rows", "size"])
def test_run_sql_passes_truncation_through(fakes, reason):
    db = fakes.Database(fakes.result(["id"], [[1], [2]], truncated=True, truncated_reason=reason))
    out = _tools(db, fakes.Audit()).run_sql("SELECT id FROM customers")
    assert out["truncated"] is True
    assert out["truncated_reason"] == reason
    assert out["row_count"] == 2
    assert out["rows"] == [[1], [2]]


def test_run_sql_untruncated_reason_is_none(fakes):
    db = fakes.Database(fakes.result(["id"], [[1]]))
    out = _tools(db, fakes.Audit()).run_sql("SELECT id FROM customers")
    assert out["truncated"] is False
    assert out["truncated_reason"] is None


@pytest.mark.parametrize("table", sorted(TABLES))
def test_each_of_the_six_tables_is_allowed(fakes, table):
    db = fakes.Database()
    _tools(db, fakes.Audit()).run_sql(f"SELECT * FROM saas.{table}")
    _tools(db, fakes.Audit()).run_sql(f"SELECT * FROM {table}")
    assert len(db.calls) == 2


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM customers",
        "SELECT * FROM pg_catalog.pg_tables",
        "SELECT * FROM notes",
        "SELECT * FROM public.customers",
        "SELECT pg_sleep(10)",
        "WITH d AS (DELETE FROM customers RETURNING id) SELECT * FROM d",
        "SELECT 1; SELECT 2",
        "",
    ],
)
def test_rejected_sql_never_reaches_the_database(fakes, sql):
    db, audit = fakes.Database(), fakes.Audit()
    with pytest.raises(_tool_error()) as info:
        _tools(db, audit).run_sql(sql)
    assert db.calls == []
    assert str(info.value) == f"Query rejected: {_guarded(sql).reason}"


def test_query_error_becomes_tool_error_with_its_safe_message(fakes):
    message = "query took longer than 5.0 s and was cancelled"
    db = fakes.Database(error=_query_error(message))
    with pytest.raises(_tool_error()) as info:
        _tools(db, fakes.Audit()).run_sql("SELECT * FROM customers")
    assert message in str(info.value)


def test_tool_error_is_an_exception():
    assert issubclass(_tool_error(), Exception)


# --------------------------------------------------------------------------------------
# get_metric
# --------------------------------------------------------------------------------------


def test_get_metric_returns_the_metric_rows(fakes):
    from support import month_start

    from analytics_mcp.metrics import metric_sql

    rows = [["2025-01", "smb", "120.00"], ["2025-01", "enterprise", "999.00"]]
    db = fakes.Database(fakes.result(["month", "segment", "value"], rows))
    out = _tools(db, fakes.Audit()).get_metric("mrr", "2025-01", "2025-01", group_by="segment")
    assert out["columns"] == ["month", "segment", "value"]
    assert out["rows"] == rows
    sql, params = metric_sql("mrr", month_start("2025-01"), month_start("2025-01"), "segment")
    assert db.calls[0].sql == sql
    assert db.calls[0].params == params
    json.dumps(out)


def test_get_metric_value_error_becomes_tool_error(fakes):
    db = fakes.Database()
    with pytest.raises(_tool_error()) as info:
        _tools(db, fakes.Audit()).get_metric("revenue", "2025-01", "2025-02")
    for name in METRIC_NAMES:
        assert name in str(info.value)
    assert db.calls == []


@pytest.mark.parametrize(
    "args",
    [
        ("mrr", "2025-13", "2025-02", None),
        ("mrr", "2025-03", "2025-02", None),
        ("mrr", "2023-01", "2026-01", None),
        ("new_customers", "2025-01", "2025-02", "plan"),
    ],
)
def test_get_metric_validation_failures_are_tool_errors(fakes, args):
    db = fakes.Database()
    with pytest.raises(_tool_error()):
        _tools(db, fakes.Audit()).get_metric(*args)
    assert db.calls == []


def test_get_metric_query_error_becomes_tool_error(fakes):
    message = "query took longer than 5.0 s and was cancelled"
    db = fakes.Database(error=_query_error(message))
    with pytest.raises(_tool_error()) as info:
        _tools(db, fakes.Audit()).get_metric("mrr", "2025-01", "2025-02")
    assert message in str(info.value)


# --------------------------------------------------------------------------------------
# list_metrics / describe_table / list_tables
# --------------------------------------------------------------------------------------


def test_list_metrics_shape(fakes):
    from analytics_mcp.metrics import METRICS

    db = fakes.Database()
    out = _tools(db, fakes.Audit()).list_metrics()
    assert isinstance(out, list)
    assert len(out) == len(METRICS)
    for entry in out:
        assert set(entry) == {"name", "description", "unit", "dimensions"}
        metric = METRICS[entry["name"]]
        assert entry["description"] == metric.description
        assert entry["unit"] == metric.unit
        assert list(entry["dimensions"]) == list(metric.dimensions)
    assert {e["name"] for e in out} == METRIC_NAMES
    json.dumps(out)
    assert db.calls == []


@pytest.mark.parametrize(
    "table",
    ["users", "pg_shadow", "pg_catalog.pg_authid", "customers; DROP TABLE customers", ""],
)
def test_describe_unknown_table_is_tool_error(fakes, table):
    db = fakes.Database()
    with pytest.raises(_tool_error()):
        _tools(db, fakes.Audit()).describe_table(table)
    assert not any("drop" in call.sql.lower() for call in db.calls)


def test_list_tables_query_error_becomes_tool_error(fakes):
    db = fakes.Database(error=_query_error("could not connect to the database"))
    with pytest.raises(_tool_error()) as info:
        _tools(db, fakes.Audit()).list_tables()
    assert "could not connect to the database" in str(info.value)


# --------------------------------------------------------------------------------------
# audit: exactly once per call, success or failure
# --------------------------------------------------------------------------------------


def test_audit_run_sql_success(fakes):
    db = fakes.Database(fakes.result(["id"], [[1], [2], [3]]))
    audit = fakes.Audit()
    sql = "select id\n  from customers  -- as typed"
    _tools(db, audit).run_sql(sql)
    [rec] = audit.records
    assert rec.tool == "run_sql"
    assert rec.arguments == {"sql": sql}
    assert rec.ok is True
    assert rec.row_count == 3
    assert rec.error is None
    assert isinstance(rec.duration_ms, int) and rec.duration_ms >= 0


def test_audit_run_sql_rejection(fakes):
    audit = fakes.Audit()
    with pytest.raises(_tool_error()) as info:
        _tools(fakes.Database(), audit).run_sql("DROP TABLE customers")
    [rec] = audit.records
    assert rec.tool == "run_sql"
    assert rec.arguments == {"sql": "DROP TABLE customers"}
    assert rec.ok is False
    assert rec.row_count is None
    assert rec.error == str(info.value)
    assert rec.error.startswith("Query rejected")
    assert isinstance(rec.duration_ms, int) and rec.duration_ms >= 0


def test_audit_run_sql_query_error(fakes):
    audit = fakes.Audit()
    db = fakes.Database(error=_query_error("query took longer than 5.0 s and was cancelled"))
    with pytest.raises(_tool_error()):
        _tools(db, audit).run_sql("SELECT * FROM customers")
    [rec] = audit.records
    assert rec.ok is False
    assert "took longer" in rec.error


def test_audit_get_metric_success_and_failure(fakes):
    audit = fakes.Audit()
    db = fakes.Database(fakes.result(["month", "value"], [["2025-01", 5], ["2025-02", 6]]))
    tools = _tools(db, audit)
    tools.get_metric("new_customers", "2025-01", "2025-02")
    with pytest.raises(_tool_error()):
        tools.get_metric("new_customers", "2025-01", "2025-02", group_by="plan")
    ok, failed = audit.records
    assert ok.tool == failed.tool == "get_metric"
    assert ok.ok is True and ok.error is None
    assert ok.arguments["metric"] == "new_customers"
    assert ok.arguments["start_month"] == "2025-01"
    assert ok.arguments["end_month"] == "2025-02"
    assert ok.arguments.get("group_by") is None
    assert failed.ok is False and failed.error
    assert failed.arguments["group_by"] == "plan"


def test_audit_list_metrics(fakes):
    audit = fakes.Audit()
    _tools(fakes.Database(), audit).list_metrics()
    [rec] = audit.records
    assert rec.tool == "list_metrics"
    assert rec.ok is True
    assert rec.arguments == {}


def test_audit_describe_table_failure(fakes):
    audit = fakes.Audit()
    with pytest.raises(_tool_error()):
        _tools(fakes.Database(), audit).describe_table("pg_shadow")
    [rec] = audit.records
    assert rec.tool == "describe_table"
    assert rec.arguments == {"table": "pg_shadow"}
    assert rec.ok is False and rec.error


def test_audit_list_tables_failure(fakes):
    audit = fakes.Audit()
    with pytest.raises(_tool_error()):
        _tools(fakes.Database(error=_query_error("down")), audit).list_tables()
    [rec] = audit.records
    assert rec.tool == "list_tables"
    assert rec.arguments == {}
    assert rec.ok is False


def test_audit_once_per_call_over_many_calls(fakes):
    audit = fakes.Audit()
    tools = _tools(fakes.Database(), audit)
    tools.run_sql("SELECT 1")
    tools.list_metrics()
    with pytest.raises(_tool_error()):
        tools.run_sql("SELECT pg_sleep(1)")
    tools.get_metric("mrr", "2025-01", "2025-01")
    assert [r.tool for r in audit.records] == ["run_sql", "list_metrics", "run_sql", "get_metric"]
    assert [r.ok for r in audit.records] == [True, True, False, True]


def test_works_with_the_real_audit_log(fakes, tmp_path):
    from analytics_mcp.audit import AuditLog

    path = tmp_path / "audit.jsonl"
    tools = _tools(fakes.Database(fakes.result(["x"], [[1]])), AuditLog(path))
    tools.run_sql("SELECT 1 AS x")
    with pytest.raises(_tool_error()):
        tools.run_sql("UPDATE plans SET monthly_price = 0")
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(e["tool"], e["ok"], e["row_count"]) for e in entries] == [
        ("run_sql", True, 1),
        ("run_sql", False, None),
    ]
    assert entries[1]["arguments"] == {"sql": "UPDATE plans SET monthly_price = 0"}
    assert entries[1]["error"].startswith("Query rejected")
