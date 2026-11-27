"""Shared fixtures and fakes for the analytics-mcp test suite.

Project modules are imported lazily (inside functions and fixtures) so that a missing or
broken module only fails the tests that need it, not the whole collection.
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from support import (
    SETTINGS_ENV_NAMES,
    audit_entry,
    claude_payload,
    create_role,
    dsn_with,
    load_dataset,
)

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent

TEST_ADMIN_DSN = os.environ.get("TEST_ADMIN_DSN", "postgresql://amcp:amcp@localhost:5435/amcp")


# --------------------------------------------------------------------------------------
# Query results / fake database / fake audit log
# --------------------------------------------------------------------------------------

_UNSET = object()


def make_result(
    columns, rows, *, truncated: bool = False, truncated_reason=_UNSET, duration_ms: int = 3
):
    """A QueryResult. ``truncated_reason`` (SPEC §12) defaults to "rows" when truncated and
    None otherwise; it is only passed when QueryResult has that field, so tests that are not
    about §12 still build results against an implementation that predates it."""
    import dataclasses

    from analytics_mcp.db import QueryResult

    kwargs = {
        "columns": list(columns),
        "rows": [list(r) for r in rows],
        "row_count": len(rows),
        "truncated": truncated,
        "duration_ms": duration_ms,
    }
    if truncated_reason is _UNSET:
        truncated_reason = "rows" if truncated else None
    if "truncated_reason" in {f.name for f in dataclasses.fields(QueryResult)}:
        kwargs["truncated_reason"] = truncated_reason
    return QueryResult(**kwargs)


class FakeDatabase:
    """Stands in for analytics_mcp.db.Database: records every query and never touches a DB.

    ``result`` is returned for every query (default: an empty result), ``handler(sql,
    params)`` overrides it, and ``error`` is raised instead when set.
    """

    def __init__(self, result=None, *, error: BaseException | None = None, handler=None):
        self.result = result
        self.error = error
        self.handler = handler
        self.calls: list[SimpleNamespace] = []
        self.closed = False

    def query(self, sql, params=None):
        self.calls.append(SimpleNamespace(sql=sql, params=params))
        if self.error is not None:
            raise self.error
        if self.handler is not None:
            return self.handler(sql, params)
        if self.result is not None:
            return self.result
        return make_result([], [])

    def close(self) -> None:
        self.closed = True


class FakeAudit:
    """Stands in for analytics_mcp.audit.AuditLog and keeps every record in memory."""

    def __init__(self) -> None:
        self.records: list[SimpleNamespace] = []

    def record(self, tool, arguments, ok, row_count, duration_ms, error) -> None:
        self.records.append(
            SimpleNamespace(
                tool=tool,
                arguments=arguments,
                ok=ok,
                row_count=row_count,
                duration_ms=duration_ms,
                error=error,
            )
        )


# --------------------------------------------------------------------------------------
# Fake Claude Code CLI for agent_eval
# --------------------------------------------------------------------------------------


class FakeClaude:
    """Injectable runner for agent_eval: ``runner(cmd, stdin, timeout_s)``.

    ``respond(question)`` returns a SimpleNamespace/dict with any of:
      ``structured`` (the structured_output), ``payload`` (overrides merged into the
      result object, e.g. ``{"is_error": True}``), ``audit`` (records the fake MCP server
      appends to AUDIT_LOG during the call), ``duration_ms`` (how long the call takes on
      the fake clock and in the payload), ``returncode``, ``stdout``, ``stderr``,
      ``error`` (an exception to raise), ``side_effect`` (a callable run during the call).
    Every call records the argv, stdin, timeout, the parsed MCP config, the audit path and
    whether that audit file already existed when the call started.
    """

    def __init__(self, respond=None, clock=None):
        self.respond = respond or (lambda question: {})
        self.clock = clock
        self.calls: list[SimpleNamespace] = []

    def __call__(self, cmd, stdin, timeout_s):
        cmd = list(cmd)
        config_path = cmd[cmd.index("--mcp-config") + 1] if "--mcp-config" in cmd else None
        config = None
        if config_path is not None and os.path.exists(config_path):
            with open(config_path, encoding="utf-8") as fh:
                config = json.load(fh)
        audit_path = None
        try:
            audit_path = config["mcpServers"]["analytics"]["env"]["AUDIT_LOG"]
        except (TypeError, KeyError):
            pass
        audit_preexisting = None
        if audit_path is not None:
            p = Path(audit_path)
            audit_preexisting = p.exists() and p.stat().st_size > 0
        self.calls.append(
            SimpleNamespace(
                cmd=cmd,
                stdin=stdin,
                timeout_s=timeout_s,
                config_path=config_path,
                config=config,
                audit_path=audit_path,
                audit_preexisting=audit_preexisting,
            )
        )
        spec = self.respond(stdin)
        if isinstance(spec, dict):
            spec = SimpleNamespace(**spec)
        get = lambda name, default=None: getattr(spec, name, default)  # noqa: E731

        entries = get("audit", [])
        if entries and audit_path is not None:
            with open(audit_path, "a", encoding="utf-8") as fh:
                for entry in entries:
                    fh.write(json.dumps(entry) + "\n")
        side_effect = get("side_effect")
        if side_effect is not None:
            side_effect()
        duration_ms = get("duration_ms", 1000)
        if self.clock is not None:
            self.clock.advance(duration_ms / 1000)
        error = get("error")
        if error is not None:
            raise error
        stdout = get("stdout")
        if stdout is None:
            payload = claude_payload(get("structured"), duration_ms=duration_ms)
            payload.update(get("payload", {}) or {})
            stdout = json.dumps(payload)
        return subprocess.CompletedProcess(
            args=cmd, returncode=get("returncode", 0), stdout=stdout, stderr=get("stderr", "")
        )


class FakeClock:
    """A clock that only moves when advanced. Starts at a power of two so that adding
    multiples of 1/8 s stays exact in binary floating point."""

    def __init__(self, start: float = 1024.0) -> None:
        self.now = start

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def fake_clock(monkeypatch) -> FakeClock:
    """Patch the time module's clocks (and any from-imported copies in agent_eval)."""
    clock = FakeClock()
    seconds = lambda: clock.now  # noqa: E731
    nanos = lambda: int(round(clock.now * 1_000_000_000))  # noqa: E731
    replacements = {
        "perf_counter": seconds,
        "monotonic": seconds,
        "time": seconds,
        "perf_counter_ns": nanos,
        "monotonic_ns": nanos,
        "time_ns": nanos,
    }
    for name, fn in replacements.items():
        monkeypatch.setattr(time, name, fn)
    try:
        from analytics_mcp import agent_eval
    except ImportError:
        return clock
    for name, fn in replacements.items():
        current = getattr(agent_eval, name, None)
        if callable(current) and not isinstance(current, type(time)):
            monkeypatch.setattr(agent_eval, name, fn)
    return clock


@pytest.fixture
def fakes() -> SimpleNamespace:
    return SimpleNamespace(
        Database=FakeDatabase,
        Audit=FakeAudit,
        Claude=FakeClaude,
        result=make_result,
        audit_entry=audit_entry,
        claude_payload=claude_payload,
    )


@pytest.fixture
def isolated_env(monkeypatch, tmp_path):
    """No settings variables in os.environ (restored afterwards) and an empty cwd, so no
    real `.env` file can leak into a test."""
    for name in SETTINGS_ENV_NAMES:
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    return workdir


# --------------------------------------------------------------------------------------
# Generated dataset (pure, no DB)
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="session")
def dataset():
    from analytics_mcp.seed import generate

    return generate(42)


@pytest.fixture(scope="session")
def oracle(dataset):
    from support import Oracle

    return Oracle(dataset)


# --------------------------------------------------------------------------------------
# Postgres (integration): throwaway databases and roles, always dropped
# --------------------------------------------------------------------------------------


class PgCluster:
    """Creates throwaway databases (amcp_test_<hex>) and roles; drops them all at the end."""

    def __init__(self, admin_dsn: str) -> None:
        self.admin_dsn = admin_dsn
        self.databases: list[str] = []
        self.roles: list[str] = []

    def dsn(self, dbname: str, **overrides) -> str:
        return dsn_with(self.admin_dsn, dbname=dbname, **overrides)

    def create_database(self) -> str:
        import psycopg
        from psycopg import sql

        name = f"amcp_test_{secrets.token_hex(6)}"
        with psycopg.connect(self.admin_dsn, autocommit=True) as conn:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        self.databases.append(name)
        return name

    def drop_database(self, name: str) -> None:
        import psycopg
        from psycopg import sql

        assert name.startswith("amcp_test_"), name
        with psycopg.connect(self.admin_dsn, autocommit=True) as conn:
            conn.execute(
                sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
            )
        if name in self.databases:
            self.databases.remove(name)

    def new_role_name(self) -> str:
        name = f"amcp_test_ro_{secrets.token_hex(6)}"
        self.roles.append(name)
        return name

    def drop_role(self, name: str) -> None:
        import psycopg
        from psycopg import sql

        assert name.startswith("amcp_test_"), name
        with psycopg.connect(self.admin_dsn, autocommit=True) as conn:
            conn.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(name)))

    def cleanup(self) -> None:
        problems = []
        for name in list(self.databases):
            try:
                self.drop_database(name)
            except Exception as exc:  # report, keep cleaning
                problems.append(f"database {name}: {exc}")
        for name in self.roles:
            try:
                self.drop_role(name)
            except Exception as exc:
                problems.append(f"role {name}: {exc}")
        if problems:
            raise RuntimeError("integration cleanup failed: " + "; ".join(problems))


@pytest.fixture(scope="session")
def pg():
    psycopg = pytest.importorskip("psycopg")
    try:
        with psycopg.connect(TEST_ADMIN_DSN, connect_timeout=3) as conn:
            conn.execute("SELECT 1")
    except Exception as exc:  # any connection failure means "skip"
        pytest.skip(f"Postgres not reachable at TEST_ADMIN_DSN: {type(exc).__name__}")
    cluster = PgCluster(TEST_ADMIN_DSN)
    yield cluster
    cluster.cleanup()


@pytest.fixture(scope="session")
def seeded(pg, dataset):
    """A throwaway database seeded with generate(42) plus a throwaway read-only role."""
    dbname = pg.create_database()
    admin_dsn = pg.dsn(dbname)
    load_dataset(admin_dsn, dataset)
    role = pg.new_role_name()
    password = f"pw-{secrets.token_hex(8)}"
    create_role(admin_dsn, role, password)
    return SimpleNamespace(
        dbname=dbname,
        admin_dsn=admin_dsn,
        ro_dsn=pg.dsn(dbname, user=role, password=password),
        role=role,
        password=password,
        dataset=dataset,
    )


@pytest.fixture
def scratch_db(pg, dataset):
    """A per-test throwaway database seeded with generate(42), for tests that mutate it."""
    dbname = pg.create_database()
    admin_dsn = pg.dsn(dbname)
    load_dataset(admin_dsn, dataset)
    yield SimpleNamespace(dbname=dbname, admin_dsn=admin_dsn)
    pg.drop_database(dbname)
