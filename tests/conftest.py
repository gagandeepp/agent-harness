import subprocess
from pathlib import Path

import pytest

from agent_harness.intake import WorkItem
from agent_harness.loop import Limits
from agent_harness.pipelines import PIPELINES
from agent_harness.runtime import create_run, open_run
from agent_harness.types import Message, ModelResponse, ToolCall
from agent_harness.workspace import deliver

TEST_BUG = "import unittest\nfrom calc import add\n\nclass T(unittest.TestCase):\n    def test_sum(self):\n        self.assertEqual(add(2, 2), 4)\n"
BUG = WorkItem("bugfix", "ABC-1", "ABC-1: add subtracts", "add(2, 2) returns 0")


@pytest.fixture(autouse=True)
def git_identity(monkeypatch):
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "harness-test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "harness-test@example.com")


@pytest.fixture
def target_repo(tmp_path) -> Path:
    """A repo with a buggy add() whose one existing test passes, plus an intent file."""
    repo = tmp_path / "target"
    (repo / "docs" / "multiply").mkdir(parents=True)
    (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (repo / "test_calc.py").write_text(TEST_BUG.replace("test_sum", "test_zero").replace("add(2, 2), 4", "add(1, 0), 1"))
    (repo / ".agent-harness.toml").write_text('[commands]\ntest = "python3 -B -m unittest -q"\n')
    (repo / ".gitignore").write_text("__pycache__/\n")
    (repo / "docs" / "multiply" / "intent.md").write_text("# Multiply\n\nAdd a multiply function.\n")
    commit(repo, "initial")
    return repo


def commit(repo: Path, message: str) -> str:
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", message]):
        subprocess.run(["git", *args], cwd=repo, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


class ScriptedClient:
    """Stands in for the LLM: replays a fixed list of assistant turns and records what it was sent."""

    def __init__(self, turns: list[Message | ModelResponse | Exception], input_tokens: int = 10) -> None:
        self.turns = iter(turns)
        self.input_tokens = input_tokens
        self.seen: list[tuple[str, list[str]]] = []  # (system prompt, tool names) per call
        self.sent: list[list[Message]] = []  # the conversation per call

    def complete(self, system, messages, tools) -> ModelResponse:
        self.seen.append((system, [tool.name for tool in tools]))
        self.sent.append(list(messages))
        turn = next(self.turns)
        if isinstance(turn, Exception):  # a scripted outage
            raise turn
        if isinstance(turn, ModelResponse):
            return turn
        return ModelResponse(turn, input_tokens=self.input_tokens, output_tokens=5)


def call(name: str, /, **args: str) -> Message:
    return Message("assistant", tool_calls=(ToolCall(f"call-{name}", name, args),))


def say(text: str) -> Message:
    return Message("assistant", text)


def cut_off(message: Message) -> ModelResponse:
    """The same turn, but the model hit its output limit while writing it."""
    return ModelResponse(message, input_tokens=10, output_tokens=5, truncated=True)


DONE = say("done")
APPROVE = say("VERDICT: PASS")
REPRODUCE_TURNS = [call("write_file", path="test_bug.py", content=TEST_BUG), DONE, APPROVE]
FIX_TURNS = [call("edit_file", path="calc.py", old="a - b", new="a + b"), DONE, APPROVE]
BUGFIX_TURNS = [*REPRODUCE_TURNS, *FIX_TURNS]


def run_harness(
    repo, tmp_path, load_item, client, approve=lambda path: "", config_dir=None, client_for=None,
    limits=Limits(), resume=False, mode="shadow",
):
    """Run the matching pipeline, by default in shadow mode, against a local repo, with no sandbox."""
    run_dir = tmp_path / "run"
    if not resume:
        create_run(run_dir, str(repo), None, load_item)
    with open_run(
        run_dir=run_dir, default_model="fake:default", client_for=client_for or (lambda model: client),
        use_docker=False, approve=approve, config_dir=config_dir, limits=limits,
    ) as run:
        PIPELINES[run.item.kind](run)
        deliver(run.root, run.item, mode, run_dir, run.state.base)
        return run


def events(run, kind: str) -> list[dict]:
    return [event for event in run.log.read() if event["kind"] == kind]
