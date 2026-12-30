"""The tools the agent gets. File tools act on the checkout; `run` goes through the sandbox."""

import os
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path

from agent_harness.sandbox import Sandbox
from agent_harness.types import JsonObject, ToolSpec

MAX_OUTPUT = 12_000


class ToolError(Exception):
    """An expected tool failure, reported back to the model as the tool result."""


def truncate(text: str) -> str:
    """Keep the head and a larger tail: test failures are summarised at the end of the output."""
    if len(text) <= MAX_OUTPUT:
        return text
    return f"{text[:4000]}\n... [{len(text) - MAX_OUTPUT} characters omitted] ...\n{text[-8000:]}"


def confine(root: Path, path: str) -> Path:
    """Where `path` really leads, links followed. Refused if that is outside the checkout or inside .git."""
    root = root.resolve()
    target = (root / path).resolve()
    if not target.is_relative_to(root):
        raise ToolError(f"{path} is outside the repository")
    # A disk that ignores case also opens .git as .GIT, and a Windows disk as GIT~1. Neither name
    # is normalised by resolve(), so compare the folders themselves as well.
    git_dir = root / ".git"
    named_git = any(part.lower() == ".git" for part in target.relative_to(root).parts)
    if named_git or git_dir.exists() and any(
        folder.exists() and folder.samefile(git_dir) for folder in (target, *target.parents)
    ):
        raise ToolError(".git is off limits")
    return target


def build_tools(root: Path, sandbox: Sandbox, notes: Path, git_env: Mapping[str, str] | None = None) -> list[ToolSpec]:
    """`notes` is the run's shared notes file, written by the `remember` tool.

    `git_env` overrides the environment the git tools run with, such as GIT_DIR for a git dir kept outside the checkout.
    It is applied on top of the sandbox's own `git_env`.
    """
    root = root.resolve()
    git_overrides = {**sandbox.git_env, **(git_env or {})}
    git_environment = {**os.environ, **git_overrides} if git_overrides else None

    def resolve(path: str) -> Path:
        return confine(root, path)

    def read_file(path: str) -> str:
        with sandbox.paused():
            return truncate(resolve(path).read_text())

    def write_file(path: str, content: str) -> str:
        with sandbox.paused():
            target = resolve(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        return f"wrote {path}"

    def edit_file(path: str, old: str, new: str) -> str:
        with sandbox.paused():
            target = resolve(path)
            text = target.read_text()
            count = text.count(old)
            if count != 1:
                raise ToolError(f"`old` must match exactly once in {path}; it matches {count} times")
            target.write_text(text.replace(old, new))
        return f"edited {path}"

    def list_files(path: str = ".") -> str:
        resolve(path)
        done = subprocess.run(
            ["git", "ls-files", "-co", "--exclude-standard", "--", path],
            cwd=root, env=git_environment, capture_output=True, text=True,
        )
        if done.returncode:
            raise ToolError(done.stderr.strip())
        return truncate(done.stdout) or "(no files)"

    def search(pattern: str) -> str:
        done = subprocess.run(
            ["git", "grep", "-n", "-I", "--untracked", "-e", pattern],
            cwd=root, env=git_environment, capture_output=True, text=True,
        )
        if done.returncode > 1:
            raise ToolError(done.stderr.strip())
        return truncate(done.stdout) or "(no matches)"

    def run(command: str) -> str:
        code, output = sandbox.run(command)
        return f"exit code {code}\n{truncate(output)}"

    def remember(note: str) -> str:
        with notes.open("a") as file:
            file.write(f"- {note.strip()}\n")
        return "noted"

    def spec(fn: Callable[..., str], description: str, required: list[str], optional: tuple[str, ...] = ()) -> ToolSpec:
        parameters: JsonObject = {
            "type": "object",
            "properties": {name: {"type": "string"} for name in (*required, *optional)},
            "required": required,
        }
        return ToolSpec(fn.__name__, description, parameters, fn)

    return [
        spec(read_file, "Read a text file. Path is relative to the repository root.", ["path"]),
        spec(write_file, "Create or overwrite a file with the given content.", ["path", "content"]),
        spec(
            edit_file,
            "Replace one exact occurrence of `old` with `new` in a file.",
            ["path", "old", "new"],
        ),
        spec(list_files, "List files under a path, respecting .gitignore.", [], ("path",)),
        spec(search, "Search file contents with a regular expression (git grep).", ["pattern"]),
        spec(
            run,
            "Run a shell command from the repository root, e.g. the test command. "
            + sandbox.run_note,
            ["command"],
        ),
        spec(
            remember,
            "Save one short fact for later stages and retries of this run, which start with no "
            "memory of this conversation: where the bug is, a command that works, a dead end.",
            ["note"],
        ),
    ]
