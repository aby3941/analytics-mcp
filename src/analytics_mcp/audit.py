"""Append-only JSON-lines audit log of every tool call (SPEC §5)."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path


class AuditLog:
    """One JSON object per line per tool call. `path=None` disables logging."""

    def __init__(self, path: Path | None):
        self._path = Path(path) if path is not None else None
        self._lock = threading.Lock()
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        tool: str,
        arguments: dict,
        ok: bool,
        row_count: int | None,
        duration_ms: int,
        error: str | None,
    ) -> None:
        if self._path is None:
            return
        entry = {
            "ts": datetime.now(UTC).isoformat(),
            "tool": tool,
            "arguments": arguments,
            "ok": ok,
            "row_count": row_count,
            "duration_ms": duration_ms,
            "error": error,
        }
        line = json.dumps(entry, ensure_ascii=False, default=str) + "\n"
        with self._lock, self._path.open("a", encoding="utf-8") as fh:
            fh.write(line)
