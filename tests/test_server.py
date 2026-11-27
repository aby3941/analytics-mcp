"""SPEC §7 server.py: tool registration and ToolError -> isError, through the SDK in-process
API (MCPServer.list_tools and an in-process mcp.Client)."""

from __future__ import annotations

import json
import sys

import anyio
import pytest
from support import METRIC_NAMES

TOOL_NAMES = {"list_tables", "describe_table", "list_metrics", "get_metric", "run_sql"}
EXPECTED_ARGS = {
    "list_tables": (set(), set()),
    "describe_table": ({"table"}, {"table"}),
    "list_metrics": (set(), set()),
    "get_metric": ({"metric", "start_month", "end_month", "group_by"},
                   {"metric", "start_month", "end_month"}),
    "run_sql": ({"sql"}, {"sql"}),
}  # fmt: skip


def _build(db, audit):
    from analytics_mcp.server import build_server
    from analytics_mcp.tools import AnalyticsTools

    tools = AnalyticsTools(db, audit)
    return build_server(tools), tools


def _list_tools(server):
    return anyio.run(server.list_tools)


def _call(server, name, arguments):
    from mcp import Client

    async def go():
        async with Client(server) as client:
            return await client.call_tool(name, arguments)

    return anyio.run(go)


def _text(result) -> str:
    return "\n".join(getattr(c, "text", "") for c in result.content)


def _payload(result):
    """The tool's return value, from structured content or the JSON text content."""
    structured = result.structured_content
    if structured is not None:
        if set(structured) == {"result"}:
            return structured["result"]
        return structured
    texts = [c.text for c in result.content]
    values = [json.loads(t) for t in texts]
    return values[0] if len(values) == 1 else values


# --------------------------------------------------------------------------------------
# Registration
# --------------------------------------------------------------------------------------


def test_build_server_returns_an_mcp_server_named_analytics(fakes):
    from mcp.server.mcpserver import MCPServer

    server, _ = _build(fakes.Database(), fakes.Audit())
    assert isinstance(server, MCPServer)
    assert server.name == "analytics"


def test_instructions_guide_the_ai(fakes):
    server, _ = _build(fakes.Database(), fakes.Audit())
    text = server.instructions or ""
    lowered = text.lower()
    for word in ("get_metric", "run_sql", "describe_table", "saas", "yyyy-mm", "read-only"):
        assert word in lowered, word


def test_exactly_five_tools_with_the_spec_names(fakes):
    server, _ = _build(fakes.Database(), fakes.Audit())
    tools = _list_tools(server)
    assert len(tools) == 5
    assert {t.name for t in tools} == TOOL_NAMES


@pytest.mark.parametrize("name", sorted(TOOL_NAMES))
def test_tool_arguments(fakes, name):
    server, _ = _build(fakes.Database(), fakes.Audit())
    tool = {t.name: t for t in _list_tools(server)}[name]
    schema = tool.input_schema
    properties, required = EXPECTED_ARGS[name]
    assert set(schema.get("properties", {})) == properties
    assert set(schema.get("required", [])) == required


@pytest.mark.parametrize("name", sorted(TOOL_NAMES))
def test_tool_annotations_and_description(fakes, name):
    server, _ = _build(fakes.Database(), fakes.Audit())
    tool = {t.name: t for t in _list_tools(server)}[name]
    assert tool.description and len(tool.description.strip()) >= 15
    ann = tool.annotations
    assert ann is not None
    assert ann.read_only_hint is True
    assert ann.destructive_hint is False
    assert ann.idempotent_hint is True
    assert ann.open_world_hint is False


# --------------------------------------------------------------------------------------
# Calls through the SDK
# --------------------------------------------------------------------------------------


def test_rejected_sql_is_an_error_result_with_the_reason(fakes):
    db, audit = fakes.Database(), fakes.Audit()
    server, _ = _build(db, audit)
    result = _call(server, "run_sql", {"sql": "DELETE FROM customers"})
    assert result.is_error is True
    assert "Query rejected" in _text(result)
    assert db.calls == []
    assert len(audit.records) == 1


def test_unknown_metric_error_reaches_the_client(fakes):
    server, _ = _build(fakes.Database(), fakes.Audit())
    result = _call(
        server,
        "get_metric",
        {"metric": "revenue", "start_month": "2025-01", "end_month": "2025-02"},
    )
    assert result.is_error is True
    text = _text(result)
    for name in METRIC_NAMES:
        assert name in text


def test_bad_month_error_reaches_the_client(fakes):
    server, _ = _build(fakes.Database(), fakes.Audit())
    result = _call(
        server, "get_metric", {"metric": "mrr", "start_month": "2025-1", "end_month": "2025-02"}
    )
    assert result.is_error is True
    assert "YYYY-MM" in _text(result)


def test_describe_unknown_table_error_message_reaches_the_client(fakes):
    from analytics_mcp.tools import ToolError

    server, tools = _build(fakes.Database(), fakes.Audit())
    with pytest.raises(ToolError) as info:
        tools.describe_table("pg_shadow")
    result = _call(server, "describe_table", {"table": "pg_shadow"})
    assert result.is_error is True
    assert str(info.value) in _text(result)


def test_query_error_message_reaches_the_client(fakes):
    from analytics_mcp.db import QueryError

    message = "query took longer than 5.0 s and was cancelled"
    server, _ = _build(fakes.Database(error=QueryError(message)), fakes.Audit())
    result = _call(server, "run_sql", {"sql": "SELECT * FROM customers"})
    assert result.is_error is True
    assert message in _text(result)


def test_run_sql_success_returns_the_tool_result(fakes):
    rows = [["DE", 10], ["FR", 7]]
    db, audit = fakes.Database(fakes.result(["country", "n"], rows)), fakes.Audit()
    server, tools = _build(db, audit)
    sql = "SELECT country, count(*) AS n FROM customers GROUP BY country"
    result = _call(server, "run_sql", {"sql": sql})
    assert result.is_error is False
    expected = tools.run_sql(sql)
    assert _payload(result) == expected
    assert [r.tool for r in audit.records] == ["run_sql", "run_sql"]


def test_get_metric_success_passes_arguments(fakes):
    db = fakes.Database(fakes.result(["month", "country", "value"], [["2025-01", "DE", 3]]))
    server, tools = _build(db, fakes.Audit())
    arguments = {
        "metric": "active_customers",
        "start_month": "2025-01",
        "end_month": "2025-01",
        "group_by": "country",
    }
    result = _call(server, "get_metric", arguments)
    assert result.is_error is False
    assert _payload(result) == tools.get_metric(**arguments)
    assert db.calls[0].sql == db.calls[1].sql


def test_list_metrics_through_the_server(fakes):
    server, tools = _build(fakes.Database(), fakes.Audit())
    result = _call(server, "list_metrics", {})
    assert result.is_error is False
    assert _payload(result) == tools.list_metrics()


def test_each_call_is_audited_once(fakes):
    audit = fakes.Audit()
    server, _ = _build(fakes.Database(), audit)
    _call(server, "list_metrics", {})
    _call(server, "run_sql", {"sql": "SELECT pg_sleep(1)"})
    assert [(r.tool, r.ok) for r in audit.records] == [("list_metrics", True), ("run_sql", False)]


# --------------------------------------------------------------------------------------
# main(): configuration from env, stdio by default, --http --port for streamable HTTP
# --------------------------------------------------------------------------------------


@pytest.fixture
def served(monkeypatch, isolated_env, fakes):
    """Run server.main() with the DB and the transports replaced; capture what it built."""
    import inspect

    from mcp.server.mcpserver import MCPServer

    from analytics_mcp import db as db_mod

    captured: dict = {"databases": [], "runs": []}
    signature = inspect.signature(db_mod.Database.__init__)
    result = fakes.result(["x"], [[1]])

    def fake_init(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        captured["databases"].append(dict(bound.arguments))

    def fake_query(self, sql, params=None):
        captured.setdefault("queries", []).append(sql)
        return result

    async def fake_stdio(self):
        captured["runs"].append(("stdio", {}, self))

    async def fake_http(self, **kwargs):
        captured["runs"].append(("http", kwargs, self))

    monkeypatch.setattr(db_mod.Database, "__init__", fake_init)
    monkeypatch.setattr(db_mod.Database, "query", fake_query)
    monkeypatch.setattr(db_mod.Database, "close", lambda self: None, raising=False)
    monkeypatch.setattr(MCPServer, "run_stdio_async", fake_stdio)
    monkeypatch.setattr(MCPServer, "run_streamable_http_async", fake_http)
    monkeypatch.setenv("ANALYTICS_DSN", "postgresql://ro_user:ro-secret@db.example:6543/ro_db")
    monkeypatch.setenv("ADMIN_DSN", "postgresql://boss:boss-secret@db.example:6543/ro_db")
    monkeypatch.setenv("STATEMENT_TIMEOUT_MS", "1234")
    monkeypatch.setenv("MAX_ROWS", "77")
    monkeypatch.setenv("AUDIT_LOG", str(isolated_env / "audit.jsonl"))

    def run(*argv):
        from analytics_mcp import server

        monkeypatch.setattr(sys, "argv", ["analytics-mcp", *argv])
        try:
            server.main()
        except SystemExit as exc:
            assert exc.code in (0, None)
        return captured

    return run


def test_main_defaults_to_stdio_with_settings_from_env(served, isolated_env):
    captured = served()
    assert [kind for kind, _, _ in captured["runs"]] == ["stdio"]
    [db_args] = captured["databases"]
    assert db_args["dsn"] == "postgresql://ro_user:ro-secret@db.example:6543/ro_db"
    assert db_args["statement_timeout_ms"] == 1234
    assert db_args["max_rows"] == 77

    server = captured["runs"][0][2]
    assert server.name == "analytics"
    result = _call(server, "run_sql", {"sql": "SELECT * FROM customers LIMIT 500"})
    assert result.is_error is False
    executed = captured["queries"][-1]
    assert "LIMIT 78" in executed.upper() and "500" not in executed  # MAX_ROWS + 1
    entries = (isolated_env / "audit.jsonl").read_text().splitlines()
    assert [json.loads(e)["tool"] for e in entries] == ["run_sql"]


def test_main_http_uses_the_given_port(served):
    captured = served("--http", "--port", "9123")
    [(kind, kwargs, _)] = captured["runs"]
    assert kind == "http"
    assert kwargs.get("port") == 9123


def test_main_http_default_port_is_8765(served):
    captured = served("--http")
    [(kind, kwargs, _)] = captured["runs"]
    assert kind == "http"
    assert kwargs.get("port") == 8765
