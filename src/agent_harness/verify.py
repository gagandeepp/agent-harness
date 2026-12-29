"""Verification: every check the harness runs on an agent's work.

A gate returns "" when the work passes, otherwise the text that becomes the next attempt's
feedback. The checks are layered from cheapest and most objective to most expensive and most
subjective, and a gate stops at the first failure:

1. Evidence protection. The reproducing test must pass exactly as the reproduce stage wrote it,
   so the harness restores it if the fix stage touched it. This catches a fix that passes by
   weakening the test.
2. The repository's own commands (tests, lint). Exit codes; nothing to argue with.
3. An agent that reads the diff against the work item. A second opinion on what tests cannot see:
   a test that fails for the wrong reason, scope creep, a fix that misses the reported case.
4. A person, for the spec and the plan.

The agent's own claim that it is finished is never one of the checks.
"""

import re
import shutil
from pathlib import Path

from agent_harness.runtime import Run, run_named_agent
from agent_harness.sandbox import TIMED_OUT
from agent_harness.tools import truncate
from agent_harness.workspace import diff, git, git_paths

MAX_DIFF = 200_000  # characters, roughly 60k tokens: half the default context budget
# A pass counts only at the very start of the reply, allowing for markdown: further down it may be a
# quote from the diff, which the author wrote. A fail counts on any line.
PASS = re.compile(r"[\s*_#]*VERDICT[\s*_]*:[\s*_]*PASS", re.IGNORECASE)
FAIL = re.compile(r"^[\W_]*VERDICT[\W_]*FAIL", re.IGNORECASE | re.MULTILINE)


def checks_pass(run: Run) -> str:
    for command in (run.config.test, run.config.lint):
        if command:
            code, output = run.sandbox.run(command)
            if code:
                return f"`{command}` exited {code}:\n{truncate(output)}"
    return ""


def bug_reproduced(run: Run) -> str:
    code, output = run.sandbox.run(run.config.test)
    if code == 0:
        return f"`{run.config.test}` still passes, so no test reproduces the bug yet."
    if code == TIMED_OUT:
        return (
            f"`{run.config.test}` timed out, which does not show the bug. If the bug is a hang, give the "
            "new test a short timeout of its own so that it fails."
        )
    evidence = f"# Output of `{run.config.test}`, which exited {code}\n\n{truncate(output)}"
    return _snapshot_reproducing_test(run) or _review(run, "repro-check", evidence)


def bug_fixed(run: Run) -> str:
    return _restore_reproducing_test(run) or checks_pass(run) or reviewed(run)


def feature_done(run: Run) -> str:
    return checks_pass(run) or reviewed(run)


def approved(run: Run, path: Path) -> str:
    file = run.root / path
    if not file.is_file() or not file.read_text().strip():
        return f"`{path}` was not written."
    return run.approve(file)


def reviewed(run: Run) -> str:
    with run.sandbox.paused():
        problem = _stage_changes(run.root)
    return problem or _review(run, "reviewer")


def _stage_changes(root: Path) -> str:
    """Stage everything in the checkout, unless it holds a repository the agent made.

    To look for changes in a nested repository, git enters it and obeys its config, which can name a
    command to run. That would run on the host. So git must never enter one: the target repo's own
    submodules are left out, and any other repository is refused. Call this with the sandbox paused.
    """
    submodules = _submodules(git_paths(root, "ls-tree", "-r", "HEAD"))
    nested = _nested_repositories(root, submodules)
    if not nested:
        git(root, "add", "-A", "--", ".", *(f":(exclude,literal){path}" for path in submodules))
        # One that took the place of tracked files is only listed once their deletion is staged.
        nested = _nested_repositories(root, submodules)
    if nested:
        git(root, "read-tree", "HEAD")  # unstage: a folder staged as a submodule would stay one
        return f"Remove the `.git` inside these folders; the change cannot contain a repository: {_listed(nested)}"
    return ""


def _nested_repositories(root: Path, submodules: list[str]) -> list[str]:
    """Repositories in the checkout other than the target repo's own `submodules`."""
    untracked = git_paths(root, "ls-files", "--others", "--exclude-standard")
    staged = _submodules(git_paths(root, "ls-files", "--stage"))
    # Git lists an untracked folder, rather than the files in it, only if it is a repository.
    return [path for path in untracked if path.endswith("/")] + [path for path in staged if path not in submodules]


def _submodules(entries: list[str]) -> list[str]:
    """The paths of the submodules in a listing of `<mode> ...<tab><path>` entries."""
    return [entry.partition("\t")[2] for entry in entries if entry.startswith("160000 ")]


def _listed(paths: list[str]) -> str:
    """Paths for a message to an agent, where a name that is not valid UTF-8 could not be sent as it is."""
    return ", ".join(paths).encode("utf-8", "replace").decode()


def _review(run: Run, agent: str, evidence: str = "") -> str:
    """Have a reviewing agent judge the staged diff. `evidence` is anything it needs beyond that.

    The sandbox cannot write to the index, so what the caller staged is what gets reviewed.
    """
    change = diff(run.root, "--cached")
    # Never cut the diff to fit: a pass would then cover changes the reviewer was not shown.
    if len(change) > MAX_DIFF:
        return (
            f"The diff is {len(change)} characters, too large to review whole (the limit is {MAX_DIFF}). "
            "Remove anything the work item does not need."
        )
    parts = [f"# Work item: {run.item.title}", run.item.body, evidence, f"# Diff under review\n\n{change}"]
    task = "\n\n".join(part for part in parts if part)
    reply = run_named_agent(run, agent, task).answer.strip()
    if not PASS.match(reply) and not FAIL.search(reply):
        # Not the author's fault, so ask the reviewer again before spending a stage attempt on it.
        task += (
            "\n\n# An earlier review, which gave no verdict\n\nCheck any problem it raises, and start your "
            f"own reply with the verdict line.\n\n{reply or '(it was empty)'}"
        )
        reply = run_named_agent(run, agent, task).answer.strip()
    if PASS.match(reply) and not FAIL.search(reply):
        return ""
    return f"The reviewer rejected the change:\n{reply or '(it gave no verdict)'}"


def _snapshot_reproducing_test(run: Run) -> str:
    """Keep every file the reproduce stage wrote as it stands, for the oracle check after the fix."""
    snapshot = _snapshot_dir(run)
    shutil.rmtree(snapshot, ignore_errors=True)  # left by an attempt that the review then rejected
    with run.sandbox.paused():
        problem = _stage_changes(run.root)
        if problem:
            return problem
        changed = git_paths(run.root, "diff", "--cached", "--name-only", "--diff-filter=d")
        if not changed:
            return f"`{run.config.test}` fails, but no test was added."
        irregular = [path for path in changed if _link_on(run.root, Path(path)) or not (run.root / path).is_file()]
        if irregular:
            return f"Replace these with regular files, or remove them: {_listed(irregular)}"
        for path in changed:
            (snapshot / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(run.root / path, snapshot / path)
    return ""


def _restore_reproducing_test(run: Run) -> str:
    """Put back any file from the reproduce stage that the fix stage changed or deleted."""
    snapshot = _snapshot_dir(run)
    restored = []
    with run.sandbox.paused():
        for original in snapshot.rglob("*"):
            path = original.relative_to(snapshot)
            target = run.root / path
            link = _link_on(run.root, path)
            if original.is_file() and (link or not target.is_file() or target.read_bytes() != original.read_bytes()):
                if link:
                    link.unlink()
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, target)
                restored.append(str(path))
    if not restored:
        return ""
    run.log.emit("restored", {"files": restored})
    code, output = run.sandbox.run(run.config.test)
    if code == 0:
        return ""  # the fix holds against the test as originally written
    return (
        f"You changed files written by the reproduce stage ({_listed(restored)}). The harness has "
        f"restored them and they are not yours to edit. With the original reproducing test, "
        f"`{run.config.test}` fails; fix the product code instead:\n{truncate(output)}"
    )


def _link_on(root: Path, path: Path) -> Path | None:
    """The first symbolic link on the way from `root` down to `path`, if any.

    These copies run on the host, outside the sandbox, so following a link the agent made would
    read or overwrite files outside the checkout.
    """
    steps = [root / step for step in reversed((path, *path.parents))]
    return next((step for step in steps if step.is_symlink()), None)


def _snapshot_dir(run: Run) -> Path:
    return run.run_dir / "snapshots" / "reproduce"
