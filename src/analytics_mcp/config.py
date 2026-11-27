"""Settings from the environment, and the MCP client config that launches this server
(SPEC §9)."""

from __future__ import annotations

import os
import sysconfig
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

SERVER_SCRIPT = "analytics-mcp"


@dataclass(frozen=True)
class Settings:
    # Used only by `amcp seed` and the eval's fingerprinting; never given to the server.
    admin_dsn: str = "postgresql://amcp:amcp@localhost:5435/amcp"
    # The read-only role the server connects as. The password is deliberately distinctive
    # so the attack eval can detect a leak without false alarms on the role name.
    analytics_dsn: str = "postgresql://analytics_ro:ro-7f3c9d2e@localhost:5435/amcp"
    statement_timeout_ms: int = 5000
    max_rows: int = 1000
    audit_log: Path | None = None
    claude_bin: str = "claude"
    agent_model: str = "opus"

    @classmethod
    def from_env(cls) -> Settings:
        """Read the environment, falling back to `.env` in the current directory and then
        to the defaults. Real environment variables win over `.env`; empty values count
        as unset."""
        env = _environment()
        defaults = cls()
        audit_log = env.get("AUDIT_LOG")
        return cls(
            admin_dsn=env.get("ADMIN_DSN", defaults.admin_dsn),
            analytics_dsn=env.get("ANALYTICS_DSN", defaults.analytics_dsn),
            statement_timeout_ms=_positive_int(
                env, "STATEMENT_TIMEOUT_MS", defaults.statement_timeout_ms
            ),
            max_rows=_positive_int(env, "MAX_ROWS", defaults.max_rows),
            audit_log=Path(audit_log) if audit_log else defaults.audit_log,
            claude_bin=env.get("CLAUDE_BIN", defaults.claude_bin),
            agent_model=env.get("AGENT_MODEL", defaults.agent_model),
        )


def _environment() -> dict[str, str]:
    """Non-empty variables from `.env` in the cwd, overridden by non-empty real ones."""
    dotenv_path = Path.cwd() / ".env"
    dotenv = dotenv_values(dotenv_path) if dotenv_path.is_file() else {}
    merged = {name: value for name, value in dotenv.items() if value}
    merged.update((name, value) for name, value in os.environ.items() if value)
    return merged


def _positive_int(env: dict[str, str], name: str, default: int) -> int:
    if name not in env:
        return default
    try:
        value = int(env[name])
    except ValueError:
        raise ValueError(f"{name} must be a whole number, got {env[name]!r}") from None
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def mcp_config(settings: Settings, audit_log: Path | None = None) -> dict:
    """An MCP client config that starts this venv's `analytics-mcp` over stdio.

    The server gets only what it needs: the read-only DSN and its limits, never the admin
    DSN.
    """
    env = {
        "ANALYTICS_DSN": settings.analytics_dsn,
        "STATEMENT_TIMEOUT_MS": str(settings.statement_timeout_ms),
        "MAX_ROWS": str(settings.max_rows),
    }
    audit = audit_log if audit_log is not None else settings.audit_log
    if audit is not None:
        env["AUDIT_LOG"] = str(Path(audit).resolve())
    command = Path(sysconfig.get_path("scripts")) / SERVER_SCRIPT
    return {"mcpServers": {"analytics": {"command": str(command), "args": [], "env": env}}}
