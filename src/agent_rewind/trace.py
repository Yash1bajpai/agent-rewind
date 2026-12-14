"""Append-only JSONL trace of what the agent actually did.

The checkpoint database holds the conversation; this holds the tool calls,
their arguments and their results, in order, one JSON object per line. It is
what you read when you want to know why a run did something.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler


class TraceWriter(BaseCallbackHandler):
    """Writes tool calls, results and approvals to a JSONL file."""

    def __init__(self, path: Path, thread_id: str) -> None:
        self.path = Path(path)
        self.thread_id = thread_id
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _write(self, record: dict[str, Any]) -> None:
        record.setdefault("ts", round(time.time(), 3))
        record.setdefault("thread", self.thread_id)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")

    def on_tool_start(self, serialized, input_str, **kwargs):  # noqa: ANN001
        self._write(
            {
                "event": "tool_start",
                "tool": (serialized or {}).get("name"),
                "input": kwargs.get("inputs", input_str),
            }
        )

    def on_tool_end(self, output, **kwargs):  # noqa: ANN001
        self._write({"event": "tool_end", "output": str(output)[:2000]})

    def on_tool_error(self, error, **kwargs):  # noqa: ANN001
        self._write({"event": "tool_error", "error": f"{type(error).__name__}: {error}"})

    def log_decision(self, approve: bool, calls: Any) -> None:
        self._write({"event": "approval", "approve": approve, "calls": calls})


def read_trace(path: Path, thread_id: str | None = None) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if thread_id and record.get("thread") != thread_id:
            continue
        records.append(record)
    return records
