import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from agent_harness.types import JsonObject


class EventSink(Protocol):
    """Anything the loop can report to as it works."""

    def emit(self, kind: str, data: JsonObject) -> None: ...


class EventLog:
    """Append-only JSONL record of a run: every model call, tool call, and gate result."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def emit(self, kind: str, data: JsonObject) -> None:
        record = {"ts": datetime.now(timezone.utc).isoformat(), "kind": kind, **data}
        with self.path.open("a") as file:
            file.write(json.dumps(record) + "\n")

    def read(self) -> list[JsonObject]:
        return [json.loads(line) for line in self.path.read_text().splitlines()]
