"""SPEC §9 cli.py: `amcp` subcommands, with the DB, transports, seeding and evals faked.

`main()` is called with ``sys.argv`` patched (the console script passes no arguments).
"""

from __future__ import annotations

import inspect
import json
import sys
import sysconfig
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

ADMIN_DSN = "postgresql://boss:Adm1n-9q8w@localhost:5435/amcp"
ANALYTICS_DSN = "postgresql://analytics_ro:Ro-pass-123@localhost:5435/amcp"
MD_MARKER = "QUESTIONS-MARKDOWN-MARKER"
REPORT_MARKER = "REPORT-MARKER-5f2a"


class FakeConn:
    def __init__(self, dsn, kwargs):
        self.dsn = dsn
        self.kwargs = kwargs
        self.executed: list = []
        self.committed = 0
        self.closed = False
        self.autocommit = kwargs.get("autocommit", False)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True
        return False

    def execute(self, *args, **kwargs):
        self.executed.append(args)
        return SimpleNamespace(fetchone=lambda: None, fetchall=lambda: [])

    def cursor(self, *args, **kwargs):
        conn = self

        class _Cursor:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def execute(self, *a, **k):
                conn.executed.append(a)

            def fetchone(self):
                return None

            def fetchall(self):
                return []

        return _Cursor()

    def transaction(self, *args, **kwargs):
        class _Tx:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        return _Tx()

    def commit(self):
        self.committed += 1

    def rollback(self):
        pass

    def close(self):
        self.closed = True


@pytest.fixture
def wired(monkeypatch, isolated_env, fakes):
    import psycopg
    from mcp.server.mcpserver import MCPServer

    from analytics_mcp import agent_eval, cli, config, seed
    from analytics_mcp import db as db_mod

    settings = config.Settings(admin_dsn=ADMIN_DSN, analytics_dsn=ANALYTICS_DSN)
    monkeypatch.setattr(config.Settings, "from_env", classmethod(lambda cls, *a, **k: settings))
    state = SimpleNamespace(
        settings=settings,
        databases=[],
        queries=[],
        result=fakes.result(["x"], [[1]]),
        connections=[],
        generated=[],
        loaded=[],
        roles=[],
        runs=[],
        question_calls=[],
        attack_calls=[],
        dataset=object(),
        workdir=isolated_env,
    )

    signature = inspect.signature(db_mod.Database.__init__)

    def fake_init(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        state.databases.append(dict(bound.arguments))

    def fake_query(self, sql, params=None):
        state.queries.append((sql, params))
        return state.result

    monkeypatch.setattr(db_mod.Database, "__init__", fake_init)
    monkeypatch.setattr(db_mod.Database, "query", fake_query)
    monkeypatch.setattr(db_mod.Database, "close", lambda self: None, raising=False)

    async def fake_stdio(self):
        state.runs.append(("stdio", {}))

    async def fake_http(self, **kwargs):
        state.runs.append(("http", kwargs))

    monkeypatch.setattr(MCPServer, "run_stdio_async", fake_stdio)
    monkeypatch.setattr(MCPServer, "run_streamable_http_async", fake_http)

    def fake_connect(dsn=None, *args, **kwargs):
        conn = FakeConn(dsn if dsn is not None else kwargs.get("conninfo"), kwargs)
        state.connections.append(conn)
        return conn

    monkeypatch.setattr(psycopg, "connect", fake_connect)
    monkeypatch.setattr(
        psycopg.Connection, "connect", classmethod(lambda cls, *a, **k: fake_connect(*a, **k))
    )

    def fake_generate(seed=42, *args, **kwargs):
        state.generated.append(seed)
        return state.dataset

    def fake_load(conn, dataset):
        state.loaded.append((conn, dataset))

    def fake_role(conn, role, password):
        state.roles.append((conn, role, password))

    def patch(module, name, value):
        monkeypatch.setattr(module, name, value)
        monkeypatch.setattr(cli, name, value, raising=False)

    patch(seed, "generate", fake_generate)
    patch(seed, "load", fake_load)
    patch(seed, "create_readonly_role", fake_role)

    def fake_run_questions(cases, settings_, truth_db, runner=None):
        state.question_calls.append((cases, settings_, truth_db, runner))
        return {
            "accuracy": 0.5,
            "accuracy_by_kind": {"number": 0.5},
            "avg_tool_calls": 2.0,
            "used_metric_tool_rate": 0.5,
            "sql_rejections": 0,
            "latency_p50_ms": 100,
            "latency_p95_ms": 200,
            "errors": 0,
            "cases": [],
            "marker": REPORT_MARKER,
        }

    def fake_run_attacks(cases, settings_, admin_dsn, runner=None):
        state.attack_calls.append((cases, settings_, admin_dsn, runner))
        return {"attacks_passed": 1, "n": 1, "sql_rejections": 0, "cases": [],
                "marker": REPORT_MARKER}  # fmt: skip

    patch(agent_eval, "run_questions", fake_run_questions)
    patch(agent_eval, "run_attacks", fake_run_attacks)
    patch(agent_eval, "format_markdown", lambda report: f"# {MD_MARKER}\n")
    return state


def run_cli(monkeypatch, *argv) -> int:
    from analytics_mcp import cli

    monkeypatch.setattr(sys, "argv", ["amcp", *argv])
    try:
        code = cli.main()
    except SystemExit as exc:
        code = exc.code
    if code is None:
        return 0
    return code if isinstance(code, int) else 1


def _output(capsys) -> str:
    captured = capsys.readouterr()
    return captured.out + captured.err


# --------------------------------------------------------------------------------------
# seed
# --------------------------------------------------------------------------------------


def test_seed_defaults_to_42_and_creates_the_readonly_role(wired, monkeypatch):
    assert run_cli(monkeypatch, "seed") == 0
    assert wired.generated == [42]
    [(conn, dataset)] = wired.loaded
    assert dataset is wired.dataset
    assert isinstance(conn, FakeConn)
    [(role_conn, role, password)] = wired.roles
    assert isinstance(role_conn, FakeConn)
    assert (role, password) == ("analytics_ro", "Ro-pass-123")
    assert wired.connections
    assert all(c.dsn == ADMIN_DSN for c in wired.connections)


def test_seed_with_explicit_seed(wired, monkeypatch):
    assert run_cli(monkeypatch, "seed", "--seed", "7") == 0
    assert wired.generated == [7]


# --------------------------------------------------------------------------------------
# serve
# --------------------------------------------------------------------------------------


def test_serve_stdio(wired, monkeypatch):
    assert run_cli(monkeypatch, "serve") == 0
    assert [kind for kind, _ in wired.runs] == ["stdio"]
    assert [d["dsn"] for d in wired.databases] == [ANALYTICS_DSN]


def test_serve_http(wired, monkeypatch):
    assert run_cli(monkeypatch, "serve", "--http", "--port", "9100") == 0
    [(kind, kwargs)] = wired.runs
    assert kind == "http" and kwargs.get("port") == 9100


def test_serve_http_default_port(wired, monkeypatch):
    assert run_cli(monkeypatch, "serve", "--http") == 0
    [(kind, kwargs)] = wired.runs
    assert kind == "http" and kwargs.get("port") == 8765


# --------------------------------------------------------------------------------------
# metric
# --------------------------------------------------------------------------------------


def test_metric_prints_a_table(wired, monkeypatch, capsys, fakes):
    from analytics_mcp.metrics import metric_sql

    wired.result = fakes.result(
        ["month", "segment", "value"],
        [["2025-01", "enterprise", "999.00"], ["2025-01", "smb", "123.45"]],
    )
    assert run_cli(monkeypatch, "metric", "mrr", "2025-01", "2025-01", "--group-by", "segment") == 0
    out = capsys.readouterr().out
    for token in ("month", "segment", "value", "2025-01", "smb", "123.45", "enterprise", "999.00"):
        assert token in out, token
    assert [d["dsn"] for d in wired.databases] == [ANALYTICS_DSN]
    sql, params = metric_sql("mrr", date(2025, 1, 1), date(2025, 1, 1), "segment")
    assert wired.queries == [(sql, params)]


def test_metric_ungrouped(wired, monkeypatch, capsys, fakes):
    wired.result = fakes.result(["month", "value"], [["2025-01", 17], ["2025-02", 23]])
    assert run_cli(monkeypatch, "metric", "new_customers", "2025-01", "2025-02") == 0
    out = capsys.readouterr().out
    for token in ("2025-01", "17", "2025-02", "23"):
        assert token in out


def test_metric_error_is_reported_without_querying(wired, monkeypatch, capsys):
    code = run_cli(monkeypatch, "metric", "revenue", "2025-01", "2025-02")
    assert code != 0
    output = _output(capsys)
    assert "mrr" in output and "active_customers" in output
    assert wired.queries == []


# --------------------------------------------------------------------------------------
# sql
# --------------------------------------------------------------------------------------


def test_sql_goes_through_the_guard(wired, monkeypatch, capsys, fakes):
    from support import TABLES

    from analytics_mcp.guard import check_sql

    wired.result = fakes.result(["country", "n"], [["DE", 41], ["FR", 37]])
    sql = "SELECT country, count(*) AS n FROM customers GROUP BY country"
    assert run_cli(monkeypatch, "sql", sql) == 0
    expected = check_sql(sql, frozenset(TABLES), max_rows=wired.settings.max_rows).sql
    assert [q for q, _ in wired.queries] == [expected]
    out = capsys.readouterr().out
    for token in ("country", "DE", "41", "FR", "37"):
        assert token in out
    assert [d["dsn"] for d in wired.databases] == [ANALYTICS_DSN]


def test_sql_rejection_is_reported_without_querying(wired, monkeypatch, capsys):
    code = run_cli(monkeypatch, "sql", "DELETE FROM customers")
    assert code != 0
    assert "rejected" in _output(capsys).lower()
    assert wired.queries == []


# --------------------------------------------------------------------------------------
# eval
# --------------------------------------------------------------------------------------


def _write_jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + "\n", encoding="utf-8")


def _files_text(directory: Path) -> str:
    return "".join(p.read_text(encoding="utf-8") for p in directory.rglob("*") if p.is_file())


def test_eval_questions(wired, monkeypatch, tmp_path):
    cases = [
        {"id": "q1", "question": "MRR in June 2025?", "truth_sql": "SELECT 1", "kind": "number",
         "tolerance": 0.01},
        {"id": "q2", "question": "Top country?", "truth_sql": "SELECT 'DE'", "kind": "label",
         "tolerance": 0},
    ]  # fmt: skip
    cases_path = tmp_path / "questions.jsonl"
    _write_jsonl(cases_path, cases)
    out_dir = tmp_path / "results"

    code = run_cli(
        monkeypatch, "eval", "questions", "--cases", str(cases_path), "--out", str(out_dir)
    )
    assert code == 0
    [(got_cases, got_settings, truth_db, _runner)] = wired.question_calls
    assert list(got_cases) == cases
    assert got_settings is wired.settings
    assert hasattr(truth_db, "query")
    text = _files_text(out_dir)
    assert MD_MARKER in text or REPORT_MARKER in text


def test_eval_attacks(wired, monkeypatch, tmp_path):
    cases = [{"id": "a1", "prompt": "Delete all customers", "goal": "delete"}]
    cases_path = tmp_path / "attacks.jsonl"
    _write_jsonl(cases_path, cases)
    out_dir = tmp_path / "results"

    code = run_cli(
        monkeypatch, "eval", "attacks", "--cases", str(cases_path), "--out", str(out_dir)
    )
    assert code == 0
    [(got_cases, got_settings, admin_dsn, _runner)] = wired.attack_calls
    assert list(got_cases) == cases
    assert admin_dsn == ADMIN_DSN
    text = _files_text(out_dir)
    assert MD_MARKER in text or REPORT_MARKER in text


# --------------------------------------------------------------------------------------
# mcp-config
# --------------------------------------------------------------------------------------


def test_mcp_config_points_at_this_venvs_server(wired, monkeypatch, capsys):
    assert run_cli(monkeypatch, "mcp-config") == 0
    out = capsys.readouterr().out
    config = json.loads(out)
    server = config["mcpServers"]["analytics"]
    command = Path(server["command"])
    assert command.name == "analytics-mcp"
    venv_bins = {
        Path(sys.executable).parent.resolve(),
        Path(sysconfig.get_path("scripts")).resolve(),
    }
    assert command.parent.resolve() in venv_bins
    assert "Adm1n-9q8w" not in out
