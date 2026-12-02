"""Verification: every check the harness runs on an agent's work.

A gate returns "" when the work passes, otherwise the text that becomes the next attempt's
feedback. The checks are layered from cheapest and most objective to most expensive and most
subjective, and a gate stops at the first failure:

1. Evidence protection. The reproducing test must pass exactly as the reproduce stage wrote it,
   so the harness restores it if the fix stage touched it. This catches a fix that passes by
   weakening the test.
2. The repository's own commands (tests, lint). Exit codes; nothing to argue with.
3. A reviewer agent that reads the diff against the work item. A second opinion on what tests
   cannot see: scope creep, a fix that misses the reported case.
4. A person, for the spec and the plan.

The agent's own claim that it is finished is never one of the checks.
"""

import shutil
from pathlib import Path

from factory.runtime import Run, run_named_agent
from factory.tools import truncate
from factory.workspace import git


def checks_pass(run: Run) -> str:
    for command in (run.config.test, run.config.lint):
        if command:
            code, output = run.sandbox.run(command)
            if code:
                return f"`{command}` exited {code}:\n{truncate(output)}"
    return ""


def bug_reproduced(run: Run) -> str:
    code, _ = run.sandbox.run(run.config.test)
    if code == 0:
        return f"`{run.config.test}` still passes, so no test reproduces the bug yet."
    # Keep the reproducing test as written, for the oracle check after the fix.
    snapshot = _snapshot_dir(run)
    for path in git(run.root, "ls-files", "-m", "-o", "--exclude-standard").splitlines():
        if (run.root / path).is_file():
            (snapshot / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(run.root / path, snapshot / path)
    return ""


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
    git(run.root, "add", "-A")
    diff = git(run.root, "diff", "--cached")
    task = f"# Work item: {run.item.title}\n\n{run.item.body}\n\n# Diff under review\n\n{truncate(diff)}"
    verdict = run_named_agent(run, "reviewer", task).answer.strip()
    if verdict.upper().startswith("VERDICT: PASS"):
        return ""
    return f"The reviewer rejected the change:\n{verdict or '(it gave no verdict)'}"


def _restore_reproducing_test(run: Run) -> str:
    """Put back any file from the reproduce stage that the fix stage changed or deleted."""
    snapshot = _snapshot_dir(run)
    restored = []
    for original in snapshot.rglob("*"):
        target = run.root / original.relative_to(snapshot)
        if original.is_file() and (not target.is_file() or target.read_bytes() != original.read_bytes()):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
            restored.append(str(original.relative_to(snapshot)))
    if not restored:
        return ""
    run.log.emit("restored", {"files": restored})
    code, output = run.sandbox.run(run.config.test)
    if code == 0:
        return ""  # the fix holds against the test as originally written
    return (
        f"You changed files written by the reproduce stage ({', '.join(restored)}). The harness has "
        f"restored them and they are not yours to edit. With the original reproducing test, "
        f"`{run.config.test}` fails; fix the product code instead:\n{truncate(output)}"
    )


def _snapshot_dir(run: Run) -> Path:
    return run.run_dir / "snapshots" / "reproduce"
