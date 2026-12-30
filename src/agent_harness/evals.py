"""Evals: replay past bug tickets and score the whole harness, not just the model.

A case is a ticket whose real fix is already in git history. The harness starts from the commit
before the fix and never sees it; afterwards the tests from the real fix (the oracle) are
checked out over the harness's work and run. Passing those is the score.

Agents are not deterministic, so one run of a case proves little: run several trials and read
the pass rate. Save the scorecard, change one thing (the model, a prompt, a limit), run again,
and `compare` the two. The outcome labels say where a failure happened, and "gates passed but
oracle tests fail" is the one to watch: it means the harness's own verification let a wrong
answer through.
"""

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from agent_harness import HarnessError
from agent_harness.intake import WorkItem
from agent_harness.model import ModelClient
from agent_harness.pipelines import bugfix
from agent_harness.runtime import create_run, open_run
from agent_harness.types import JsonObject
from agent_harness.workspace import git


@dataclass(frozen=True)
class TrialResult:
    case_id: str
    trial: int
    resolved: bool
    outcome: str  # "resolved", "gates passed but oracle tests fail", or the stage that gave up
    model_calls: int
    input_tokens: int
    output_tokens: int
    seconds: float


def evaluate(
    cases_path: Path,
    default_model: str,
    client_for: Callable[[str, str], ModelClient],
    out_dir: Path,
    use_docker: bool,
    config_dir: Path | None = None,
    trials: int = 1,
) -> list[TrialResult]:
    """Each line of `cases_path` is JSON with: id, repo, base_sha, fix_sha, title, body, oracle_paths."""
    results = []
    for line in cases_path.read_text().splitlines():
        case = json.loads(line)
        item = WorkItem("bugfix", case["id"], case["title"], case["body"])
        for trial in range(1, trials + 1):
            run_dir = out_dir / f"{case['id']}-trial{trial}"
            started = time.monotonic()
            create_run(run_dir, case["repo"], case["base_sha"], lambda root: item)
            with open_run(
                run_dir=run_dir,
                default_model=default_model,
                client_for=client_for,
                use_docker=use_docker,
                approve=lambda path: "",
                config_dir=config_dir,
            ) as run:
                try:
                    bugfix(run)
                except HarnessError as error:
                    outcome = str(error).splitlines()[0].rstrip(":")
                else:
                    git(run.root, "checkout", case["fix_sha"], "--", *case["oracle_paths"])
                    code, _ = run.sandbox.run(run.config.test)
                    outcome = "resolved" if code == 0 else "gates passed but oracle tests fail"
                calls = [event for event in run.log.read() if event["kind"] == "model"]
            results.append(
                TrialResult(
                    case["id"],
                    trial,
                    outcome == "resolved",
                    outcome,
                    len(calls),
                    sum(call["input_tokens"] for call in calls),
                    sum(call["output_tokens"] for call in calls),
                    round(time.monotonic() - started, 1),
                )
            )
    return results


def scorecard(results: list[TrialResult], model: str) -> JsonObject:
    cases: dict[str, JsonObject] = {}
    for case_id in dict.fromkeys(result.case_id for result in results):
        trials = [result for result in results if result.case_id == case_id]
        cases[case_id] = {
            "passed": sum(trial.resolved for trial in trials),
            "trials": len(trials),
            "outcomes": [trial.outcome for trial in trials],
            "avg_tokens": round(sum(t.input_tokens + t.output_tokens for t in trials) / len(trials)),
            "avg_model_calls": round(sum(t.model_calls for t in trials) / len(trials), 1),
            "avg_seconds": round(sum(t.seconds for t in trials) / len(trials), 1),
        }
    return {
        "model": model,
        "pass_rate": round(sum(result.resolved for result in results) / len(results), 3),
        "cases": cases,
        "trials": [asdict(result) for result in results],
    }


def compare(before: JsonObject, after: JsonObject) -> str:
    """A per-case table of two scorecards, with regressions marked."""
    lines = [f"{'case':<20}{before['model']:>26}{after['model']:>26}  tokens"]
    for case_id, old in before["cases"].items():
        new = after["cases"].get(case_id)
        if new is None:
            lines.append(f"{case_id:<20}{'':>26}{'missing':>26}")
            continue
        old_rate, new_rate = old["passed"] / old["trials"], new["passed"] / new["trials"]
        flag = "  REGRESSION" if new_rate < old_rate else ("  improved" if new_rate > old_rate else "")
        change = (new["avg_tokens"] - old["avg_tokens"]) / max(old["avg_tokens"], 1)
        lines.append(
            f"{case_id:<20}{old['passed']:>22}/{old['trials']:<3}{new['passed']:>22}/{new['trials']:<3}"
            f"  {change:+.0%}{flag}"
        )
    lines.append(f"{'pass rate':<20}{before['pass_rate']:>26.0%}{after['pass_rate']:>26.0%}")
    return "\n".join(lines)
