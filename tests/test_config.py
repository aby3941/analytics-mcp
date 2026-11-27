"""SPEC §9 config.py: Settings defaults, env variables, .env loading, empty strings."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULTS = {
    "admin_dsn": "postgresql://amcp:amcp@localhost:5435/amcp",
    "analytics_dsn": "postgresql://analytics_ro:ro-7f3c9d2e@localhost:5435/amcp",
    "statement_timeout_ms": 5000,
    "max_rows": 1000,
    "audit_log": None,
    "claude_bin": "claude",
    "agent_model": "opus",
}


def _settings_cls():
    from analytics_mcp.config import Settings

    return Settings


def _assert_defaults(settings) -> None:
    for name, value in DEFAULTS.items():
        assert getattr(settings, name) == value, name


def test_defaults():
    _assert_defaults(_settings_cls()())


def test_from_env_without_variables_gives_defaults(isolated_env):
    settings = _settings_cls().from_env()
    _assert_defaults(settings)


def test_from_env_reads_every_variable(isolated_env, monkeypatch):
    monkeypatch.setenv("ADMIN_DSN", "postgresql://admin:a@db:5432/x")
    monkeypatch.setenv("ANALYTICS_DSN", "postgresql://ro:r@db:5432/x")
    monkeypatch.setenv("STATEMENT_TIMEOUT_MS", "2500")
    monkeypatch.setenv("MAX_ROWS", "200")
    monkeypatch.setenv("AUDIT_LOG", "/var/log/amcp/audit.jsonl")
    monkeypatch.setenv("CLAUDE_BIN", "/opt/bin/claude")
    monkeypatch.setenv("AGENT_MODEL", "sonnet")

    s = _settings_cls().from_env()
    assert s.admin_dsn == "postgresql://admin:a@db:5432/x"
    assert s.analytics_dsn == "postgresql://ro:r@db:5432/x"
    assert s.statement_timeout_ms == 2500 and isinstance(s.statement_timeout_ms, int)
    assert s.max_rows == 200 and isinstance(s.max_rows, int)
    assert Path(s.audit_log) == Path("/var/log/amcp/audit.jsonl")
    assert s.claude_bin == "/opt/bin/claude"
    assert s.agent_model == "sonnet"


def test_from_env_empty_strings_count_as_unset(isolated_env, monkeypatch):
    for name in (
        "ADMIN_DSN",
        "ANALYTICS_DSN",
        "STATEMENT_TIMEOUT_MS",
        "MAX_ROWS",
        "AUDIT_LOG",
        "CLAUDE_BIN",
        "AGENT_MODEL",
    ):
        monkeypatch.setenv(name, "")
    _assert_defaults(_settings_cls().from_env())


def test_from_env_loads_dotenv_from_cwd_without_overriding_real_env(isolated_env, monkeypatch):
    (isolated_env / ".env").write_text(
        "# local settings\n"
        "ANALYTICS_DSN=postgresql://from_dotenv:pw@localhost:5435/amcp\n"
        "MAX_ROWS=250\n"
        "AGENT_MODEL=haiku\n"
        "AUDIT_LOG=audit/from-dotenv.jsonl\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AGENT_MODEL", "sonnet")  # real env wins over .env

    s = _settings_cls().from_env()
    assert s.analytics_dsn == "postgresql://from_dotenv:pw@localhost:5435/amcp"
    assert s.max_rows == 250
    assert s.agent_model == "sonnet"
    assert Path(s.audit_log) == Path("audit/from-dotenv.jsonl")
    assert os.environ["AGENT_MODEL"] == "sonnet"
    assert s.admin_dsn == DEFAULTS["admin_dsn"]


def test_from_env_empty_real_env_does_not_hide_defaults_when_dotenv_absent(
    isolated_env, monkeypatch
):
    monkeypatch.setenv("MAX_ROWS", "")
    monkeypatch.setenv("AUDIT_LOG", "")
    s = _settings_cls().from_env()
    assert s.max_rows == 1000
    assert s.audit_log is None


def test_settings_can_be_built_with_keywords():
    s = _settings_cls()(max_rows=10, agent_model="sonnet", audit_log=Path("/tmp/a.jsonl"))
    assert s.max_rows == 10
    assert s.agent_model == "sonnet"
    assert Path(s.audit_log) == Path("/tmp/a.jsonl")
    assert s.admin_dsn == DEFAULTS["admin_dsn"]


# --------------------------------------------------------------------------------------
# SPEC §12: empty means unset at every level
# --------------------------------------------------------------------------------------


def test_empty_real_env_var_does_not_hide_a_dotenv_value(isolated_env, monkeypatch):
    (isolated_env / ".env").write_text(
        "MAX_ROWS=250\nAGENT_MODEL=haiku\nAUDIT_LOG=from-dotenv.jsonl\n"
        "ANALYTICS_DSN=postgresql://from_dotenv:pw-1@localhost:5435/amcp\n",
        encoding="utf-8",
    )
    for name in ("MAX_ROWS", "AGENT_MODEL", "AUDIT_LOG", "ANALYTICS_DSN"):
        monkeypatch.setenv(name, "")
    s = _settings_cls().from_env()
    assert s.max_rows == 250
    assert s.agent_model == "haiku"
    assert Path(s.audit_log) == Path("from-dotenv.jsonl")
    assert s.analytics_dsn == "postgresql://from_dotenv:pw-1@localhost:5435/amcp"


def test_empty_dotenv_value_counts_as_unset(isolated_env, monkeypatch):
    (isolated_env / ".env").write_text(
        "MAX_ROWS=\nAGENT_MODEL=\nAUDIT_LOG=\nCLAUDE_BIN=\n", encoding="utf-8"
    )
    monkeypatch.setenv("CLAUDE_BIN", "/opt/claude")
    s = _settings_cls().from_env()
    assert s.max_rows == 1000
    assert s.agent_model == "opus"
    assert s.audit_log is None
    assert s.claude_bin == "/opt/claude"


def test_empty_everywhere_gives_the_default(isolated_env, monkeypatch):
    (isolated_env / ".env").write_text("STATEMENT_TIMEOUT_MS=\n", encoding="utf-8")
    monkeypatch.setenv("STATEMENT_TIMEOUT_MS", "")
    assert _settings_cls().from_env().statement_timeout_ms == 5000
