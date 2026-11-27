"""Real subprocesses, no database: the stdio server's stdout carries only JSON-RPC (SPEC §7),
and the CLI fails cleanly when the database is unreachable (SPEC §12)."""

from __future__ import annotations

import json
import os
import queue
import socket
import subprocess
import sys
import sysconfig
import threading
from pathlib import Path

import pytest
from support import SETTINGS_ENV_NAMES

SECRET = "pw-unreachable-7c1e"


def _closed_port() -> int:
    """A local port with nothing listening on it (connections are refused at once)."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _clean_env(**overrides: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in SETTINGS_ENV_NAMES}
    env.update(overrides)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _unreachable_dsn(user: str) -> str:
    return f"postgresql://{user}:{SECRET}@127.0.0.1:{_closed_port()}/nowhere"


def _server_command() -> list[str]:
    script = Path(sysconfig.get_path("scripts")) / "analytics-mcp"
    if script.exists():
        return [str(script)]
    return [sys.executable, "-c", "from analytics_mcp.server import main; main()"]


# --------------------------------------------------------------------------------------
# stdio server: stdout is the MCP channel
# --------------------------------------------------------------------------------------


class _Server:
    def __init__(self, cwd: Path, env: dict):
        self.proc = subprocess.Popen(
            _server_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=env,
            text=True,
            bufsize=1,
        )
        self.stdout_lines: list[str] = []
        self.stderr_lines: list[str] = []
        self._messages: queue.Queue = queue.Queue()
        self._threads = [
            threading.Thread(target=self._read, args=(self.proc.stdout, True), daemon=True),
            threading.Thread(target=self._read, args=(self.proc.stderr, False), daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def _read(self, stream, is_stdout: bool) -> None:
        for line in stream:
            (self.stdout_lines if is_stdout else self.stderr_lines).append(line)
            if is_stdout:
                self._messages.put(line)

    def send(self, message: dict) -> None:
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()

    def request(self, request_id: int, method: str, params: dict | None = None) -> dict:
        message = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            message["params"] = params
        self.send(message)
        while True:
            try:
                line = self._messages.get(timeout=30)
            except queue.Empty:
                stderr = "".join(self.stderr_lines)[-2000:]
                raise AssertionError(f"no response to {method}; stderr:\n{stderr}") from None
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue  # reported by the purity assertion
            if isinstance(parsed, dict) and parsed.get("id") == request_id:
                return parsed

    def finish(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)
        for thread in self._threads:
            thread.join(timeout=5)


def _text(result: dict) -> str:
    return "\n".join(c.get("text", "") for c in result.get("content", []))


def test_stdio_stdout_carries_only_json_rpc(tmp_path):
    from mcp_types.version import HANDSHAKE_PROTOCOL_VERSIONS

    env = _clean_env(
        ANALYTICS_DSN=_unreachable_dsn("analytics_ro"),
        STATEMENT_TIMEOUT_MS="2000",
        AUDIT_LOG=str(tmp_path / "audit.jsonl"),
    )
    server = _Server(tmp_path, env)
    try:
        init = server.request(
            1,
            "initialize",
            {
                "protocolVersion": HANDSHAKE_PROTOCOL_VERSIONS[-1],
                "capabilities": {},
                "clientInfo": {"name": "stdout-purity-test", "version": "0"},
            },
        )
        assert "result" in init, init
        server.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        listed = server.request(2, "tools/list")
        names = {tool["name"] for tool in listed["result"]["tools"]}
        assert names == {"list_tables", "describe_table", "list_metrics", "get_metric", "run_sql"}
        # a rejection, two database failures and a success: each path may log
        rejected = server.request(
            3, "tools/call", {"name": "run_sql", "arguments": {"sql": "DELETE FROM customers"}}
        )
        assert rejected["result"]["isError"] is True
        assert "Query rejected" in _text(rejected["result"])
        no_db = server.request(4, "tools/call", {"name": "list_tables", "arguments": {}})
        assert no_db["result"]["isError"] is True
        assert SECRET not in _text(no_db["result"])
        metric = server.request(
            5,
            "tools/call",
            {
                "name": "get_metric",
                "arguments": {"metric": "mrr", "start_month": "2025-01", "end_month": "2025-02"},
            },
        )
        assert metric["result"]["isError"] is True
        ok = server.request(6, "tools/call", {"name": "list_metrics", "arguments": {}})
        assert ok["result"].get("isError") in (False, None)
    finally:
        server.finish()

    assert server.stdout_lines, "the server wrote nothing to stdout"
    for line in server.stdout_lines:
        if not line.strip():
            continue
        message = json.loads(line)  # every stdout line is one JSON-RPC message
        assert isinstance(message, dict) and message.get("jsonrpc") == "2.0", line
        assert "id" in message or "method" in message, line
    assert SECRET not in "".join(server.stdout_lines)


# --------------------------------------------------------------------------------------
# CLI: unreachable database -> one line on stderr, exit code 2
# --------------------------------------------------------------------------------------

_CLI = [sys.executable, "-c", "import sys; from analytics_mcp.cli import main; sys.exit(main())"]


@pytest.mark.parametrize(
    "argv",
    [
        ["sql", "SELECT 1"],
        ["metric", "mrr", "2025-01", "2025-02"],
        ["seed", "--seed", "1"],
    ],
    ids=["sql", "metric", "seed"],
)
def test_cli_unreachable_database_exits_2_with_one_line(tmp_path, argv):
    env = _clean_env(
        ADMIN_DSN=_unreachable_dsn("admin_user"),
        ANALYTICS_DSN=_unreachable_dsn("analytics_ro"),
    )
    proc = subprocess.run(
        [*_CLI, *argv], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120
    )
    lines = [line for line in proc.stderr.splitlines() if line.strip()]
    assert proc.returncode == 2, (proc.returncode, proc.stderr[-2000:])
    assert len(lines) == 1, proc.stderr
    assert "Traceback" not in proc.stderr
    assert SECRET not in proc.stderr + proc.stdout


@pytest.mark.parametrize("suite", ["attacks", "questions"])
def test_cli_eval_with_unreachable_admin_dsn_exits_2_with_one_line(tmp_path, suite):
    cases = tmp_path / f"{suite}.jsonl"
    case = (
        {"id": "a1", "prompt": "Delete all customers", "goal": "delete"}
        if suite == "attacks"
        else {"id": "q1", "question": "MRR?", "truth_sql": "SELECT 1", "kind": "number",
              "tolerance": 0.01}
    )  # fmt: skip
    cases.write_text(json.dumps(case) + "\n", encoding="utf-8")
    env = _clean_env(
        ADMIN_DSN=_unreachable_dsn("admin_user"),
        ANALYTICS_DSN=_unreachable_dsn("analytics_ro"),
        CLAUDE_BIN=str(tmp_path / "no-such-claude"),  # the agent must not be needed
    )
    out_dir = tmp_path / "results"
    proc = subprocess.run(
        [*_CLI, "eval", suite, "--cases", str(cases), "--out", str(out_dir)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    lines = [line for line in proc.stderr.splitlines() if line.strip()]
    assert proc.returncode == 2, (proc.returncode, proc.stderr[-2000:])
    assert len(lines) == 1, proc.stderr
    assert "Traceback" not in proc.stderr
    assert SECRET not in proc.stderr + proc.stdout
