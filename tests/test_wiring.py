"""SPEC §12 wiring: one shared builder creates the Database -> AuditLog -> AnalyticsTools
chain for both the CLI and the server.

The builder's name and module are the implementation's choice. The test records, for every
construction of the three classes, the function whose code called the constructor, and
requires that each class is constructed from one and the same place on every path.
"""

from __future__ import annotations

import inspect
import sys
from collections import defaultdict

import pytest


@pytest.fixture
def constructions(monkeypatch, isolated_env, fakes):
    from mcp.server.mcpserver import MCPServer

    from analytics_mcp import audit, db, tools

    monkeypatch.setenv("ANALYTICS_DSN", "postgresql://ro_user:ro-pass-1@db.example:6543/x")
    monkeypatch.setenv("ADMIN_DSN", "postgresql://boss:boss-pass-1@db.example:6543/x")
    monkeypatch.setenv("MAX_ROWS", "40")
    monkeypatch.setenv("STATEMENT_TIMEOUT_MS", "900")
    monkeypatch.setenv("AUDIT_LOG", str(isolated_env / "audit.jsonl"))

    state = {
        "path": None,
        "seen": defaultdict(list),
        "databases": [],
        "db_signature": inspect.signature(db.Database.__init__),
    }

    def recording(cls):
        original = cls.__init__

        def __init__(self, *args, **kwargs):
            caller = sys._getframe(1).f_code
            where = (caller.co_filename, caller.co_firstlineno, caller.co_name)
            state["seen"][cls.__name__].append((state["path"], where))
            if cls is db.Database:
                state["databases"].append((args, kwargs))
            original(self, *args, **kwargs)

        monkeypatch.setattr(cls, "__init__", __init__)

    for cls in (db.Database, audit.AuditLog, tools.AnalyticsTools):
        recording(cls)

    result = fakes.result(["month", "value"], [["2025-01", 1]])
    monkeypatch.setattr(db.Database, "query", lambda self, sql, params=None: result)

    async def no_run(self, *args, **kwargs):
        return None

    monkeypatch.setattr(MCPServer, "run_stdio_async", no_run)
    monkeypatch.setattr(MCPServer, "run_streamable_http_async", no_run)

    def run(path: str, module: str, *argv: str):
        import importlib

        state["path"] = path
        target = importlib.import_module(f"analytics_mcp.{module}")
        monkeypatch.setattr(sys, "argv", [module, *argv])
        try:
            target.main()
        except SystemExit as exc:
            assert exc.code in (0, None), exc.code

    return state, run


def test_cli_and_server_build_the_tools_in_one_shared_place(constructions):
    state, run = constructions
    run("server", "server")
    run("cli-serve", "cli", "serve")
    run("cli-sql", "cli", "sql", "SELECT 1")
    run("cli-metric", "cli", "metric", "mrr", "2025-01", "2025-01")

    paths = {"server", "cli-serve", "cli-sql", "cli-metric"}
    for cls in ("Database", "AuditLog", "AnalyticsTools"):
        seen = state["seen"][cls]
        assert {path for path, _ in seen} == paths, (cls, seen)
        per_path = defaultdict(int)
        for path, _ in seen:
            per_path[path] += 1
        assert all(count == 1 for count in per_path.values()), (cls, dict(per_path))
        places = {where for _, where in seen}
        assert len(places) == 1, f"{cls} is constructed in more than one place: {places}"


def test_the_shared_builder_uses_the_read_only_settings(constructions):
    state, run = constructions
    run("cli-sql", "cli", "sql", "SELECT 1")
    [(args, kwargs)] = state["databases"]
    bound = state["db_signature"].bind(None, *args, **kwargs)
    bound.apply_defaults()
    assert bound.arguments["dsn"] == "postgresql://ro_user:ro-pass-1@db.example:6543/x"
    assert bound.arguments["statement_timeout_ms"] == 900
    assert bound.arguments["max_rows"] == 40
