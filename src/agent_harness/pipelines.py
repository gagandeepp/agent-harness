"""The two pipelines. Each is a fixed sequence of stages; a stage runs the agent of the same name
and must then pass its gate (see verify.py). A failed gate's output is the next attempt's
feedback. Every passed stage is a checkpoint, so an interrupted run resumes after it."""

from collections.abc import Callable
from pathlib import Path

from agent_harness import HarnessError
from agent_harness.runtime import Run, run_named_agent
from agent_harness.verify import approved, bug_fixed, bug_reproduced, checks_pass, feature_done

MAX_ATTEMPTS = 3

Gate = Callable[[], str]  # "" when passed, otherwise the failure detail fed to the next attempt


def bugfix(run: Run) -> None:
    _require_green_baseline(run)
    _stage(run, "reproduce", lambda: bug_reproduced(run))
    _stage(run, "fix", lambda: bug_fixed(run))


def feature(run: Run) -> None:
    _require_green_baseline(run)
    folder = Path(run.item.intent_path).parent
    spec, plan = folder / "spec.md", folder / "plan.md"
    _stage(run, "spec", lambda: approved(run, spec), f"Write the spec to `{spec}`.")
    _stage(
        run, "plan", lambda: approved(run, plan),
        f"The approved spec is `{spec}`. Write the plan to `{plan}`.",
    )
    _stage(
        run, "implement", lambda: feature_done(run),
        f"The approved spec is `{spec}` and the approved plan is `{plan}`.",
    )


PIPELINES = {"bugfix": bugfix, "feature": feature}


def _stage(run: Run, name: str, gate: Gate, extra: str = "") -> None:
    if name in run.state.completed:
        run.log.emit("stage_skipped", {"stage": name})
        return
    task = "\n\n".join(part for part in (extra, f"# Work item: {run.item.title}", run.item.body) if part)
    feedback = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        run.log.emit("stage", {"stage": name, "attempt": attempt})
        retry_note = f"\n\n# Your previous attempt failed this check\n\n{feedback}" if feedback else ""
        run_named_agent(run, name, task + retry_note)
        feedback = gate()
        run.log.emit("gate", {"stage": name, "passed": not feedback, "detail": feedback})
        if not feedback:
            _checkpoint(run, name)
            return
    raise HarnessError(f"stage '{name}' failed its gate {MAX_ATTEMPTS} times:\n{feedback}")


def _require_green_baseline(run: Run) -> None:
    # A checkpoint too: after the reproduce stage the tests are red on purpose.
    if "baseline" in run.state.completed:
        return
    failure = checks_pass(run)
    if failure:
        raise HarnessError(
            f"the checks are red before any change, so they cannot gate the work:\n{failure}"
        )
    _checkpoint(run, "baseline")


def _checkpoint(run: Run, name: str) -> None:
    run.state.completed.append(name)
    run.state.save(run.run_dir / "state.json")
