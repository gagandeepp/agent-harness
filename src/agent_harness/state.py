"""Durable run state: what must survive a crash, a kill, or a rejected approval.

The workspace on disk already holds the code. This file adds which checkpoints the pipeline has
passed, so `agent-harness resume` continues after the last one instead of starting over.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from agent_harness.intake import WorkItem
from agent_harness.repo_config import RepoConfig


@dataclass
class RunState:
    item: WorkItem
    completed: list[str] = field(default_factory=list)  # checkpoints passed, in order
    base: str = ""  # the commit the work started from; "" in run folders older than this field
    # The commands and image in force. First saved with the baseline, so before any agent has run.
    config: RepoConfig | None = None

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @staticmethod
    def load(path: Path) -> "RunState":
        data = json.loads(path.read_text())
        config = RepoConfig(**data["config"]) if data.get("config") else None
        return RunState(WorkItem(**data["item"]), data["completed"], data.get("base", ""), config)
