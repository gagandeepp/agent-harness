import json
import subprocess

import pytest
from conftest import APPROVE, BUG, BUGFIX_TURNS, DONE, TEST_BUG, ScriptedClient, call, commit, events, run_harness

from agent_harness import HarnessError
from agent_harness.evals import compare, evaluate, scorecard
from agent_harness.intake import from_intent
from agent_harness.runtime import create_run
from agent_harness.state import RunState
from agent_harness.workspace import deliver, git


def test_bugfix_commits_a_reproducing_test_and_the_fix(target_repo, tmp_path):
    run = run_harness(target_repo, tmp_path, lambda root: BUG, ScriptedClient(BUGFIX_TURNS))

    assert git(run.root, "branch", "--show-current").strip() == "agent-harness/abc-1"
    assert "a + b" in git(run.root, "show", "HEAD:calc.py")
    assert "test_sum" in git(run.root, "show", "HEAD:test_bug.py")
    assert "a + b" in (tmp_path / "run" / "change.diff").read_text()
    assert [(e["stage"], e["passed"]) for e in events(run, "gate")] == [("reproduce", True), ("fix", True)]
    # Shadow mode: the source repo is untouched.
    assert "agent-harness/abc-1" not in subprocess.run(
        ["git", "branch", "-a"], cwd=target_repo, capture_output=True, text=True
    ).stdout


def test_bugfix_retries_a_stage_with_the_gate_failure_then_gives_up(target_repo, tmp_path):
    never_reproduces = ScriptedClient([DONE, DONE, DONE])

    with pytest.raises(HarnessError, match="stage 'reproduce' failed its gate 3 times"):
        run_harness(target_repo, tmp_path, lambda root: BUG, never_reproduces)

    assert "still passes" in never_reproduces.sent[1][0].text  # attempt 2 was told why attempt 1 failed


def test_feature_writes_spec_and_plan_for_review_then_implements(target_repo, tmp_path):
    multiply_test = TEST_BUG.replace("add", "multiply").replace("(2, 2), 4", "(2, 3), 6")
    client = ScriptedClient([
        call("write_file", path="docs/multiply/spec.md", content="# Spec\nmultiply(a, b) returns a * b\n"), DONE,
        call("write_file", path="docs/multiply/spec.md", content="# Spec v2\nmultiply(a, b) returns a * b\n"), DONE,
        call("write_file", path="docs/multiply/plan.md", content="1. add multiply to calc.py\n"), DONE,
        call("write_file", path="calc.py", content="def add(a, b):\n    return a - b\n\ndef multiply(a, b):\n    return a * b\n"),
        call("write_file", path="test_multiply.py", content=multiply_test), DONE,
        APPROVE,
    ])
    reviews = iter(["cover negative numbers", "", ""])  # reject the first spec, approve the rest

    run = run_harness(
        target_repo, tmp_path, lambda root: from_intent(root, "docs/multiply/intent.md"),
        client, approve=lambda path: next(reviews),
    )

    assert git(run.root, "branch", "--show-current").strip() == "agent-harness/multiply"
    assert "Spec v2" in git(run.root, "show", "HEAD:docs/multiply/spec.md")
    assert "def multiply" in git(run.root, "show", "HEAD:calc.py")
    gates = [(e["stage"], e["passed"]) for e in events(run, "gate")]
    assert gates == [("spec", False), ("spec", True), ("plan", True), ("implement", True)]


@pytest.mark.parametrize("target, reason", [("host.txt", "outside the repository"), ("repo/.git/config", "off limits")])
def test_an_intent_file_that_links_to_a_private_file_is_refused(tmp_path, target, reason):
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    (tmp_path / target).write_text("a token")
    (tmp_path / "repo" / "intent.md").symlink_to(tmp_path / target)

    with pytest.raises(HarnessError, match=reason):
        from_intent(tmp_path / "repo", "intent.md")


def test_red_baseline_stops_the_run_before_the_model_is_called(target_repo, tmp_path):
    (target_repo / "test_calc.py").write_text("raise SystemExit(1)\n")
    commit(target_repo, "break the suite")

    with pytest.raises(HarnessError, match="red before any change"):
        run_harness(target_repo, tmp_path, lambda root: BUG, ScriptedClient([]))


def test_a_shadow_run_can_be_resumed_to_push_its_branch(target_repo, tmp_path):
    run_harness(target_repo, tmp_path, lambda root: BUG, ScriptedClient(BUGFIX_TURNS))

    run_harness(target_repo, tmp_path, None, ScriptedClient([]), resume=True, mode="branch")

    assert "a + b" in git(target_repo, "show", "agent-harness/abc-1:calc.py")
    assert "a + b" in (tmp_path / "run" / "change.diff").read_text()


def test_a_push_that_failed_can_be_retried_by_resuming(target_repo, tmp_path):
    hook = target_repo / ".git" / "hooks" / "pre-receive"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    with pytest.raises(HarnessError, match="push"):
        run_harness(target_repo, tmp_path, lambda root: BUG, ScriptedClient(BUGFIX_TURNS), mode="branch")
    hook.unlink()

    run_harness(target_repo, tmp_path, None, ScriptedClient([]), resume=True, mode="branch")

    assert "a + b" in git(target_repo, "show", "agent-harness/abc-1:calc.py")


def test_a_run_that_changed_nothing_is_not_delivered(target_repo, tmp_path):
    create_run(tmp_path / "run", str(target_repo), None, lambda root: BUG)
    state = RunState.load(tmp_path / "run" / "state.json")

    with pytest.raises(HarnessError, match="changed nothing"):
        deliver(tmp_path / "run" / "workspace", BUG, "branch", tmp_path / "run", state.base)


def test_eval_runs_trials_against_the_real_fixs_tests_and_compare_flags_a_regression(target_repo, tmp_path):
    base_sha = git(target_repo, "rev-parse", "HEAD").strip()
    (target_repo / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    (target_repo / "test_oracle.py").write_text(TEST_BUG + "    def test_other_sum(self):\n        self.assertEqual(add(3, 3), 6)\n")
    fix_sha = commit(target_repo, "the human fix")
    cases = tmp_path / "cases.jsonl"
    cases.write_text(json.dumps({
        "id": "ABC-1", "repo": str(target_repo), "base_sha": base_sha, "fix_sha": fix_sha,
        "title": "add subtracts", "body": "add(2, 2) returns 0", "oracle_paths": ["test_oracle.py"],
    }) + "\n")
    # Trial 1 fixes the bug. Trial 2 special-cases the reproducing test's inputs: the harness's
    # own gates pass, and only the real fix's tests show that the bug is still there.
    cheat = "def add(a, b):\n    return 4 if (a, b) == (2, 2) else a - b\n"
    client = ScriptedClient([
        *BUGFIX_TURNS,
        call("write_file", path="test_bug.py", content=TEST_BUG), DONE, APPROVE,
        call("write_file", path="calc.py", content=cheat), DONE, APPROVE,
    ])

    results = evaluate(cases, "fake:default", lambda model, effort: client, tmp_path / "evals", use_docker=False, trials=2)

    assert [result.outcome for result in results] == ["resolved", "gates passed but oracle tests fail"]
    assert (results[0].model_calls, results[0].input_tokens, results[0].output_tokens) == (6, 60, 30)
    card = scorecard(results, "fake:default")
    assert (card["pass_rate"], card["cases"]["ABC-1"]["passed"]) == (0.5, 1)
    perfect = scorecard([results[0], results[0]], "fake:other")
    assert "REGRESSION" in compare(perfect, card)
    assert "improved" in compare(card, perfect)
