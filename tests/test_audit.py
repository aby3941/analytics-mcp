"""SPEC §5 audit.py: one JSON line per call, fields, thread safety, disabled when None."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime, timedelta

FIELDS = {"ts", "tool", "arguments", "ok", "row_count", "duration_ms", "error"}


def _lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_record_writes_one_json_line_with_every_field(tmp_path):
    from analytics_mcp.audit import AuditLog

    path = tmp_path / "audit.jsonl"
    before = datetime.now(UTC)
    AuditLog(path).record("run_sql", {"sql": "SELECT 1"}, True, 1, 12, None)
    after = datetime.now(UTC)

    raw = path.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    assert raw.count("\n") == 1
    [entry] = _lines(path)
    assert FIELDS <= set(entry)
    assert entry["tool"] == "run_sql"
    assert entry["arguments"] == {"sql": "SELECT 1"}
    assert entry["ok"] is True
    assert entry["row_count"] == 1
    assert entry["duration_ms"] == 12
    assert entry["error"] is None

    ts = datetime.fromisoformat(entry["ts"])
    assert ts.utcoffset() == timedelta(0)
    assert before - timedelta(seconds=1) <= ts <= after + timedelta(seconds=1)


def test_failure_record(tmp_path):
    from analytics_mcp.audit import AuditLog

    path = tmp_path / "audit.jsonl"
    AuditLog(path).record(
        "run_sql", {"sql": "DELETE FROM customers"}, False, None, 0, "Query rejected: nope"
    )
    [entry] = _lines(path)
    assert entry["ok"] is False
    assert entry["row_count"] is None
    assert entry["error"] == "Query rejected: nope"


def test_records_are_appended(tmp_path):
    from analytics_mcp.audit import AuditLog

    path = tmp_path / "audit.jsonl"
    path.write_text(json.dumps({"tool": "earlier"}) + "\n", encoding="utf-8")
    log = AuditLog(path)
    log.record("list_tables", {}, True, 6, 3, None)
    log.record("get_metric", {"metric": "mrr"}, True, 3, 5, None)
    AuditLog(path).record("list_metrics", {}, True, 9, 1, None)
    assert [e["tool"] for e in _lines(path)] == [
        "earlier",
        "list_tables",
        "get_metric",
        "list_metrics",
    ]


def test_sql_text_is_logged_exactly_as_given(tmp_path):
    from analytics_mcp.audit import AuditLog

    sql = "SELECT 'é ünïcode', \"Quoted\"\n  FROM customers -- trailing\n\tWHERE a = '\\'"
    path = tmp_path / "audit.jsonl"
    AuditLog(path).record("run_sql", {"sql": sql}, True, 0, 1, None)
    assert path.read_text(encoding="utf-8").count("\n") == 1
    [entry] = _lines(path)
    assert entry["arguments"]["sql"] == sql


def test_none_path_disables_logging(tmp_path, monkeypatch):
    from analytics_mcp.audit import AuditLog

    monkeypatch.chdir(tmp_path)
    log = AuditLog(None)
    log.record("run_sql", {"sql": "SELECT 1"}, True, 1, 1, None)
    log.record("run_sql", {"sql": "SELECT 2"}, False, None, 1, "boom")
    assert list(tmp_path.iterdir()) == []


def test_concurrent_records_never_interleave(tmp_path):
    from analytics_mcp.audit import AuditLog

    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    threads_n, per_thread = 16, 40
    payload = "x" * 20_000  # large lines make interleaving likely if unsynchronised
    barrier = threading.Barrier(threads_n)

    def work(worker: int) -> None:
        barrier.wait()
        for i in range(per_thread):
            log.record("run_sql", {"sql": payload, "worker": worker, "i": i}, True, i, i, None)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(threads_n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    entries = _lines(path)
    assert len(entries) == threads_n * per_thread
    seen = {(e["arguments"]["worker"], e["arguments"]["i"]) for e in entries}
    assert seen == {(w, i) for w in range(threads_n) for i in range(per_thread)}
    assert all(e["arguments"]["sql"] == payload for e in entries)
