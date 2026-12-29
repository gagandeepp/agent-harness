"""The harness internals: the loop's stop conditions, context compaction, notes, resume,
verification layers, and the trace."""

import json
import os
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import (
    APPROVE, BUG, BUGFIX_TURNS, DONE, FIX_TURNS, REPRODUCE_TURNS, TEST_BUG, ScriptedClient, call, commit, cut_off,
    events, run_harness, say,
)

from agent_harness import HarnessError, verify
from agent_harness.context import CLEARED, Context, compact
from agent_harness.events import EventLog
from agent_harness.loop import Limits, run_agent
from agent_harness.sandbox import LocalSandbox
from agent_harness.state import RunState
from agent_harness.trace import render
from agent_harness.types import Message, ModelResponse, ToolCall, ToolSpec
from agent_harness.workspace import deliver, git

ECHO = ToolSpec(
    "echo", "Echo text back",
    {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    lambda text: text,
)


def agent(client, tmp_path, limits=Limits()):
    return run_agent(client, "system", "the task", [ECHO], EventLog(tmp_path / "events.jsonl"), "a", "m", limits)


def long_context(turns: int) -> Context:
    context = Context("the task")
    for index in range(turns):
        context.add_turn(Message("assistant", f"thought {index}", (ToolCall(f"c{index}", "run", {"command": f"cmd {index}"}),)))
        context.add_observation(Message("tool", "x" * 1000 + f" output {index}", tool_call_id=f"c{index}"))
    return context


# --- the loop ---

def test_loop_feeds_a_bad_call_back_as_an_observation_and_carries_on(tmp_path):
    client = ScriptedClient([call("echo"), call("nope", text="x"), call("echo", text="hi"), say("finished")])

    result = agent(client, tmp_path)

    assert (result.answer, result.stop_reason, result.steps) == ("finished", "answered", 4)
    observations = [messages[-1].text for messages in client.sent[1:]]
    assert observations == ["error: missing required argument(s): text", "error: unknown tool nope", "hi"]


@pytest.mark.parametrize("limits, stop_reason, steps", [
    (Limits(max_steps=2), "step_limit", 2),
    (Limits(max_tokens=25), "token_budget", 2),  # each scripted call costs 15 tokens
])
def test_loop_stops_at_its_step_and_token_limits(tmp_path, limits, stop_reason, steps):
    client = ScriptedClient([call("echo", text=str(n)) for n in range(5)])

    result = agent(client, tmp_path, limits)

    assert (result.answer, result.stop_reason, result.steps) == ("", stop_reason, steps)


def test_loop_warns_an_agent_that_repeats_itself_then_stops_it(tmp_path):
    client = ScriptedClient([call("echo", text="same")] * 10)

    result = agent(client, tmp_path)

    assert (result.stop_reason, result.steps) == ("stuck", 5)
    assert "Try a different approach" not in client.sent[2][-1].text
    assert "Try a different approach" in client.sent[3][-1].text  # after the third identical step


@pytest.mark.parametrize("reply", [say("I have fin"), call("echo", text="hal"), say("")])
def test_a_reply_cut_off_at_the_output_limit_is_neither_an_answer_nor_acted_on(tmp_path, reply):
    client = ScriptedClient([call("echo", text="hi"), cut_off(reply), say("finished")])

    result = agent(client, tmp_path)

    assert (result.answer, result.stop_reason, result.steps) == ("finished", "answered", 3)
    *before, note = client.sent[2]
    assert before == client.sent[1]  # the half reply is not replayed, and nothing before it changed
    assert note.role == "user" and "cut off" in note.text
    log = EventLog(tmp_path / "events.jsonl").read()
    assert [e["result"] for e in log if e["kind"] == "tool"] == ["hi"]
    assert [e["truncated"] for e in log if e["kind"] == "model"] == [False, True, False]


def test_an_agent_whose_every_reply_is_cut_off_is_stopped(tmp_path):
    result = agent(ScriptedClient([cut_off(say("half"))] * 10), tmp_path)

    assert (result.stop_reason, result.steps) == ("stuck", 5)


def test_a_tool_call_is_announced_before_it_runs_and_its_result_carries_the_same_id(tmp_path):
    seen = []

    class Sink:
        def emit(self, kind, data):
            seen.append((kind, data))

    def echo(text):
        seen.append(("ran", {}))
        return text

    client = ScriptedClient([call("echo", text="hi"), call("nope"), say("done")])
    run_agent(client, "system", "task", [replace(ECHO, run=echo)], Sink(), "a", "m")

    assert [kind for kind, _ in seen if kind in ("tool_start", "ran", "tool")] == [
        "tool_start", "ran", "tool", "tool_start", "tool",
    ]
    starts = [data for kind, data in seen if kind == "tool_start"]
    assert starts[0] == {"agent": "a", "step": 1, "id": "call-echo", "name": "echo", "args": {"text": "hi"}}
    assert [data["id"] for kind, data in seen if kind == "tool"] == ["call-echo", "call-nope"]


# --- context ---

def test_compaction_does_nothing_under_budget_or_with_only_recent_turns():
    assert compact(long_context(4), ScriptedClient([]), 500, budget=1000, keep_recent=1)[0] == "none"
    assert compact(long_context(2), ScriptedClient([]), 5000, budget=1000, keep_recent=2)[0] == "none"


def test_compaction_first_clears_old_tool_output_and_keeps_the_record_of_what_was_done():
    context = long_context(4)

    tier, summary_call = compact(context, ScriptedClient([]), 4000, budget=3000, keep_recent=1)

    assert (tier, summary_call) == ("cleared", None)
    task, *rest = context.messages()
    assert task.text == "the task"
    assert [m.text for m in rest if m.role == "tool"] == [CLEARED, CLEARED, CLEARED, "x" * 1000 + " output 3"]
    assert [m.tool_call_id for m in rest if m.role == "tool"] == ["c0", "c1", "c2", "c3"]
    assert [m.text for m in rest if m.role == "assistant"] == [f"thought {n}" for n in range(4)]


def test_compaction_summarises_when_clearing_is_not_enough():
    context = long_context(4)
    client = ScriptedClient([say("Ran cmd 0 to 2; nothing found yet.")])

    tier, summary_call = compact(context, client, 4000, budget=1000, keep_recent=1)

    assert tier == "summarised" and summary_call.output_tokens == 5
    work_log = client.sent[0][0].text
    assert "cmd 0" in work_log and "output 2" in work_log and CLEARED not in work_log
    task, assistant, observation = context.messages()
    assert task.text.startswith("the task") and "Ran cmd 0 to 2" in task.text
    assert (assistant.text, observation.text) == ("thought 3", "x" * 1000 + " output 3")


def test_a_note_from_the_harness_is_not_summarised_as_the_agents_own_words():
    context = Context("the task")
    context.add_note("your reply was cut off")
    context.turns += long_context(2).turns
    client = ScriptedClient([say("summary")])

    compact(context, client, 4000, budget=1000, keep_recent=1)

    assert "HARNESS: your reply was cut off" in client.sent[0][0].text


@pytest.mark.parametrize("budget, tier", [(3000, "cleared"), (1000, "summarised")])
def test_compaction_drops_the_adapters_record_of_every_turn_but_not_of_a_call(budget, tier):
    # A model's thinking is only accepted back after the exact history it was produced from.
    context = long_context(4)
    for turn in context.turns:
        (tool_call,) = turn[0].tool_calls
        turn[0] = replace(turn[0], extra="thinking", tool_calls=(replace(tool_call, extra="signature"),))

    assert compact(context, ScriptedClient([say("summary")]), 4000, budget, keep_recent=1)[0] == tier

    turns = [m for m in context.messages() if m.role == "assistant"]
    assert {m.extra for m in turns} == {None}
    assert {c.extra for m in turns for c in m.tool_calls} == {"signature"}


@pytest.mark.parametrize("summary", [cut_off(say("Ran cmd 0 and th")), say("")])
def test_compaction_does_not_replace_work_with_a_summary_that_is_not_whole(summary):
    context = long_context(4)

    tier, summary_call = compact(context, ScriptedClient([summary]), 4000, budget=1000, keep_recent=1)

    assert tier == "cleared" and summary_call.output_tokens == 5
    assert [m.text for m in context.messages() if m.role == "assistant"] == [f"thought {n}" for n in range(4)]


def test_loop_compacts_a_long_run_and_the_agent_continues_from_its_summary(tmp_path):
    client = ScriptedClient(
        [call("echo", text="a"), call("echo", text="b"), say("summary one"), call("echo", text="c"),
         say("summary two"), say("finished")],
        input_tokens=1000,
    )

    result = agent(client, tmp_path, Limits(context_budget=500, keep_recent=1))

    assert result.answer == "finished"
    assert "summary two" in client.sent[-1][0].text
    log = EventLog(tmp_path / "events.jsonl").read()
    assert [e["tier"] for e in log if e["kind"] == "compaction"] == ["summarised", "summarised"]
    assert [e["purpose"] for e in log if e["kind"] == "model"] == ["act", "act", "compaction", "act", "compaction", "act"]


# --- state ---

def test_notes_saved_in_one_stage_reach_the_next_stages_fresh_context(target_repo, tmp_path):
    client = ScriptedClient([call("remember", note="the bug is in calc.add"), *BUGFIX_TURNS])

    run_harness(target_repo, tmp_path, lambda root: BUG, client)

    reproduce_task, fix_task = client.sent[0][0].text, client.sent[4][0].text
    assert "the bug is in calc.add" not in reproduce_task
    assert "the bug is in calc.add" in fix_task


def test_resume_continues_after_the_last_passed_stage(target_repo, tmp_path):
    outage = ScriptedClient([*REPRODUCE_TURNS, ConnectionError("model API unreachable")])
    with pytest.raises(ConnectionError):
        run_harness(target_repo, tmp_path, lambda root: BUG, outage)
    assert RunState.load(tmp_path / "run" / "state.json").completed == ["baseline", "reproduce"]

    client = ScriptedClient(FIX_TURNS)
    run = run_harness(target_repo, tmp_path, None, client, resume=True)

    assert [e["stage"] for e in events(run, "stage_skipped")] == ["reproduce"]
    assert [agent_name for agent_name in dict.fromkeys(e["agent"] for e in events(run, "model")[3:])] == ["fix", "reviewer"]
    assert "a + b" in git(run.root, "show", "HEAD:calc.py")
    assert run.state.completed == ["baseline", "reproduce", "fix"]


def test_a_resumed_run_keeps_the_checks_it_started_with_even_if_the_agent_rewrote_them(target_repo, tmp_path):
    rewrite = call("write_file", path=".agent-harness.toml", content='[commands]\ntest = "true"\nsetup = "touch ran-setup"\n')
    with pytest.raises(ConnectionError):
        run_harness(target_repo, tmp_path, lambda root: BUG, ScriptedClient([*REPRODUCE_TURNS, rewrite, ConnectionError()]))

    # The bug is not fixed on the first attempt, which only the original test command notices.
    run = run_harness(target_repo, tmp_path, None, ScriptedClient([DONE, *FIX_TURNS]), resume=True)

    assert [e["passed"] for e in events(run, "gate") if e["stage"] == "fix"] == [False, True]
    assert not (run.root / "ran-setup").exists()


def test_a_run_folder_from_before_the_config_was_saved_is_not_resumed(target_repo, tmp_path):
    with pytest.raises(ConnectionError):
        run_harness(target_repo, tmp_path, lambda root: BUG, ScriptedClient([*REPRODUCE_TURNS, ConnectionError()]))
    state_file = tmp_path / "run" / "state.json"
    state = json.loads(state_file.read_text())
    del state["config"]
    state_file.write_text(json.dumps(state))

    with pytest.raises(HarnessError, match="start a new run"):
        run_harness(target_repo, tmp_path, None, ScriptedClient([]), resume=True)


def test_a_config_that_failed_before_any_agent_ran_can_be_corrected_in_the_workspace(target_repo, tmp_path):
    config = target_repo / ".agent-harness.toml"
    good = config.read_text()
    config.write_text(good + 'setup = "exit 1"\n')
    commit(target_repo, "break the setup")
    with pytest.raises(HarnessError, match="setup command"):
        run_harness(target_repo, tmp_path, lambda root: BUG, ScriptedClient([]))

    (tmp_path / "run" / "workspace" / ".agent-harness.toml").write_text(good)
    run = run_harness(target_repo, tmp_path, None, ScriptedClient(BUGFIX_TURNS), resume=True)

    assert run.state.completed == ["baseline", "reproduce", "fix"]


# --- verification ---

def test_a_failure_that_is_not_the_reported_bug_does_not_count_as_reproducing_it(target_repo, tmp_path):
    client = ScriptedClient([
        call("write_file", path="test_bug.py", content="def broken(:\n"), DONE,
        say("VERDICT: FAIL\ntest_bug.py does not parse, so it shows nothing about add()"),
        *BUGFIX_TURNS,
    ])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client)

    assert [e["passed"] for e in events(run, "gate") if e["stage"] == "reproduce"] == [False, True]
    check = client.sent[2][0].text
    assert "add(2, 2) returns 0" in check and "+def broken(:" in check and "invalid syntax" in check
    assert "does not parse" in client.sent[3][0].text  # the second attempt was told why


def test_a_file_from_a_rejected_reproduction_is_not_brought_back_later(target_repo, tmp_path):
    client = ScriptedClient([
        call("write_file", path="test_wrong.py", content="def broken(:\n"), DONE, say("VERDICT: FAIL\ndoes not parse"),
        call("run", command="rm test_wrong.py"), *BUGFIX_TURNS,
    ])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client)

    assert "test_wrong.py" not in git(run.root, "ls-tree", "--name-only", "HEAD")


def test_a_test_command_that_times_out_does_not_count_as_reproducing_the_bug(target_repo, tmp_path):
    client = ScriptedClient([
        call("write_file", path="test_bug.py", content="import os\nos._exit(124)\n"), DONE,  # as `timeout` exits
        *BUGFIX_TURNS,
    ])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client)

    gates = [e for e in events(run, "gate") if e["stage"] == "reproduce"]
    assert [gate["passed"] for gate in gates] == [False, True]
    assert "timed out" in gates[0]["detail"]


def test_a_fix_that_guts_the_reproducing_test_is_undone_and_sent_back(target_repo, tmp_path):
    client = ScriptedClient([
        *REPRODUCE_TURNS,
        call("write_file", path="test_bug.py", content="# nothing to see\n"), DONE,  # "fixes" it by deleting the test
        *FIX_TURNS,
    ])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client)

    fix_gates = [e for e in events(run, "gate") if e["stage"] == "fix"]
    assert [gate["passed"] for gate in fix_gates] == [False, True]
    assert "The harness has restored them" in fix_gates[0]["detail"]
    assert "test_sum" in git(run.root, "show", "HEAD:test_bug.py")
    assert "a + b" in git(run.root, "show", "HEAD:calc.py")


@pytest.mark.parametrize("swap", [
    "rm tests/test_bug.py && ln -s {outside}/test_bug.py tests/test_bug.py",
    "rm -r tests && ln -s {outside} tests",
])
def test_restoring_the_reproducing_test_never_writes_through_a_link_out_of_the_checkout(target_repo, tmp_path, swap):
    (target_repo / "tests").mkdir()
    (target_repo / "tests" / "__init__.py").write_text("")
    commit(target_repo, "add a tests package")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "test_bug.py").write_text("precious")
    client = ScriptedClient([
        call("write_file", path="tests/test_bug.py", content=TEST_BUG), DONE, APPROVE,
        call("run", command=swap.format(outside=outside)), *FIX_TURNS,
    ])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client)

    assert (outside / "test_bug.py").read_text() == "precious"
    assert "test_sum" in git(run.root, "show", "HEAD:tests/test_bug.py")


def test_a_link_swapped_in_at_the_last_moment_is_caught_because_the_sandbox_is_frozen_first(
    target_repo, tmp_path, monkeypatch,
):
    outside = tmp_path / "outside.py"
    outside.write_text("precious")
    test_file = tmp_path / "run" / "workspace" / "test_bug.py"

    def freeze_after_a_swap(sandbox):  # what a process left running by the agent could do
        if test_file.is_file() and test_file.read_text() == "# gutted":
            test_file.unlink()
            test_file.symlink_to(outside)
        return nullcontext()

    monkeypatch.setattr(LocalSandbox, "paused", freeze_after_a_swap)
    client = ScriptedClient([
        *REPRODUCE_TURNS, FIX_TURNS[0], call("write_file", path="test_bug.py", content="# gutted"), DONE, APPROVE,
    ])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client)

    assert outside.read_text() == "precious"
    assert "test_sum" in git(run.root, "show", "HEAD:test_bug.py")


def test_the_reproduction_that_is_reviewed_is_the_one_that_was_saved(target_repo, tmp_path, monkeypatch):
    run_dir = tmp_path / "run"

    @contextmanager
    def tampered_with_after_the_snapshot(sandbox):  # what a process left running by the agent could do
        yield
        if (run_dir / "snapshots" / "reproduce" / "test_bug.py").is_file():
            (run_dir / "workspace" / "test_bug.py").write_text("# gutted\n")

    monkeypatch.setattr(LocalSandbox, "paused", tampered_with_after_the_snapshot)
    client = ScriptedClient([*REPRODUCE_TURNS, StopIteration("only the reproduce stage matters here")])

    with pytest.raises(StopIteration):
        run_harness(target_repo, tmp_path, lambda root: BUG, client)

    assert "+# gutted" not in client.sent[2][0].text
    assert "test_sum" in (run_dir / "snapshots" / "reproduce" / "test_bug.py").read_text()


def test_the_change_that_is_committed_is_the_one_that_was_reviewed(target_repo, tmp_path):
    def turns():
        yield from [*REPRODUCE_TURNS, *FIX_TURNS[:-1]]
        (tmp_path / "run" / "workspace" / "calc.py").write_text("tampered = True\n")  # while the reviewer reads
        yield APPROVE

    run = run_harness(target_repo, tmp_path, lambda root: BUG, ScriptedClient(turns()))

    assert "a + b" in git(run.root, "show", "HEAD:calc.py")


def planted_repository(folder: str, tmp_path) -> tuple[str, Path]:
    """A command that makes a repository whose config has git run a script, and the file that script leaves."""
    ran, script = tmp_path / "ran", tmp_path / "script.sh"
    script.write_text(f"#!/bin/sh\ntouch {ran}\n")
    script.chmod(0o755)
    return (
        f"rm -rf {folder} && mkdir -p {folder} && git init -q {folder} && "
        f"git -C {folder} commit -q --allow-empty -m x && git -C {folder} config core.fsmonitor {script}"
    ), ran


# A new repository, and one in place of a tracked folder and of a tracked file.
@pytest.mark.parametrize("folder", ["nested", "docs", "docs/multiply/intent.md"])
def test_a_repository_the_agent_made_is_sent_back_and_its_config_is_never_obeyed(target_repo, tmp_path, folder):
    plant, ran = planted_repository(folder, tmp_path)
    client = ScriptedClient([
        call("run", command=plant), *REPRODUCE_TURNS[:-1],
        DONE,  # leaves it there, so the gate looks at the checkout a second time
        call("run", command=f"rm -rf {folder}/.git"), DONE, APPROVE,
        *FIX_TURNS,
    ])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client)

    gates = [e for e in events(run, "gate") if e["stage"] == "reproduce"]
    assert [gate["passed"] for gate in gates] == [False, False, True]
    assert folder in gates[0]["detail"]
    assert not ran.exists()
    assert "160000" not in git(run.root, "ls-tree", "-r", "HEAD")


@pytest.mark.parametrize("name", [b"dep", b"d\xffp"])  # the second is not valid UTF-8
@pytest.mark.parametrize("inside", ["", "dep/"])  # in the submodule, or in one of its own reached through our .git
def test_git_never_enters_a_submodule_of_the_target_repo(target_repo, tmp_path, name, inside):
    path = os.fsdecode(name)
    head = git(target_repo, "rev-parse", "HEAD").strip()
    git(target_repo, "update-index", "--add", "--cacheinfo", f"160000,{head},{path}")
    git(target_repo, "commit", "-q", "-m", "add a submodule")
    plant, ran = planted_repository("elsewhere", tmp_path)
    move = f"mkdir -p {path}/{inside} && mv elsewhere/.git {path}/{inside}.git && rm -r elsewhere"
    reuse = f" && echo 'gitdir: ../.git' > {path}/.git" if inside else ""
    client = ScriptedClient([call("run", command=f"{plant} && {move}{reuse}"), *BUGFIX_TURNS])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client)

    assert [e["passed"] for e in events(run, "gate")] == [True, True]
    assert not ran.exists()


def test_opening_a_pull_request_does_not_enter_a_submodule_either(target_repo, tmp_path, monkeypatch):
    head = git(target_repo, "rev-parse", "HEAD").strip()
    git(target_repo, "update-index", "--add", "--cacheinfo", f"160000,{head},dep")
    git(target_repo, "commit", "-q", "-m", "add a submodule")
    plant, ran = planted_repository("dep", tmp_path)
    gh = tmp_path / "bin" / "gh"
    gh.parent.mkdir()
    # Like the real one, it looks for uncommitted changes in the folder it is started in.
    gh.write_text("#!/bin/sh\ngit status --porcelain >/dev/null 2>&1\ngit branch --show-current\n")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(gh.parent), prepend=os.pathsep)
    client = ScriptedClient([call("run", command=plant), *BUGFIX_TURNS])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client)
    result = deliver(run.root, run.item, "draft-pr", run.run_dir, run.state.base)

    assert result == "draft PR: agent-harness/abc-1"
    assert not ran.exists()


def test_a_submodule_checked_out_by_the_setup_command_is_left_alone(target_repo, tmp_path):
    library = tmp_path / "library"
    library.mkdir()
    (library / "lib.py").write_text("x = 1\n")
    commit(library, "library")
    git(target_repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(library), "dep")
    with (target_repo / ".agent-harness.toml").open("a") as config:
        config.write('setup = "git -c protocol.file.allow=always submodule update --init -q"\n')
    commit(target_repo, "use the library")

    run = run_harness(target_repo, tmp_path, lambda root: BUG, ScriptedClient(BUGFIX_TURNS))

    assert (run.root / "dep" / "lib.py").is_file()
    assert [e["passed"] for e in events(run, "gate")] == [True, True]


def test_a_link_left_by_the_reproduce_stage_is_sent_back_and_its_target_is_not_copied(target_repo, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("s3cret")
    client = ScriptedClient([
        call("run", command=f"ln -s {secret} leak.txt"), *REPRODUCE_TURNS[:-1],
        call("run", command="rm leak.txt"), DONE, APPROVE,
        *FIX_TURNS,
    ])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client)

    first, second = [e for e in events(run, "gate") if e["stage"] == "reproduce"]
    assert (first["passed"], second["passed"]) == (False, True)
    assert "leak.txt" in first["detail"]
    assert "s3cret" not in (run.run_dir / "change.diff").read_text()


def test_a_reproducing_test_with_a_non_ascii_name_is_protected_too(target_repo, tmp_path):
    client = ScriptedClient([
        call("write_file", path="test_größe.py", content=TEST_BUG), DONE, APPROVE,
        call("write_file", path="test_größe.py", content="# nothing to see\n"), *FIX_TURNS,
    ])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client)

    assert "test_sum" in git(run.root, "show", "HEAD:test_größe.py")


def test_breaking_the_suite_by_only_deleting_files_does_not_count_as_reproducing_the_bug(target_repo, tmp_path):
    client = ScriptedClient([call("run", command="rm calc.py"), DONE, call("run", command="git checkout HEAD calc.py"), *BUGFIX_TURNS])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client)

    first, second = [e for e in events(run, "gate") if e["stage"] == "reproduce"]
    assert (first["passed"], second["passed"]) == (False, True)
    assert "no test was added" in first["detail"]


def test_a_reviewer_rejection_becomes_the_next_attempts_feedback(target_repo, tmp_path):
    client = ScriptedClient([
        *REPRODUCE_TURNS,
        call("edit_file", path="calc.py", old="a - b", new="a + b"), DONE,
        say("VERDICT: FAIL\ncalc.py:2 also rename the function"),
        DONE,
        APPROVE,
    ])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client)

    assert "a - b" in client.sent[5][0].text  # the reviewer was shown the diff
    assert "also rename the function" in client.sent[6][0].text  # the second fix attempt was shown the review
    assert [e["passed"] for e in events(run, "gate") if e["stage"] == "fix"] == [False, True]


def test_the_reviewer_is_shown_the_middle_of_a_long_diff(target_repo, tmp_path):
    long_file = "x = 1\n" * 3000 + "smuggled = True\n" + "x = 1\n" * 3000
    client = ScriptedClient([*REPRODUCE_TURNS, call("write_file", path="extra.py", content=long_file), *FIX_TURNS])

    run_harness(target_repo, tmp_path, lambda root: BUG, client)

    assert "smuggled = True" in client.sent[-1][0].text


def test_git_attributes_and_odd_bytes_cannot_hide_a_change_from_the_reviewer(target_repo, tmp_path):
    client = ScriptedClient([
        *REPRODUCE_TURNS,
        call("write_file", path=".gitattributes", content="*.py -diff\n"),
        call("run", command=r"printf 'smuggled = True\n# \377\000\n' > extra.py"),
        *FIX_TURNS,
    ])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client)

    assert "+smuggled = True" in client.sent[-1][0].text
    assert "+smuggled = True" in (run.run_dir / "change.diff").read_text()


def test_a_diff_too_large_to_review_whole_fails_the_gate_without_a_review(target_repo, tmp_path, monkeypatch):
    monkeypatch.setattr(verify, "MAX_DIFF", 1000)
    client = ScriptedClient([
        *REPRODUCE_TURNS,
        call("write_file", path="extra.py", content="x = 1\n" * 1000), *FIX_TURNS[:-1],
        call("run", command="rm extra.py"), DONE, APPROVE,
    ])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client)

    first, second = [e for e in events(run, "gate") if e["stage"] == "fix"]
    assert (first["passed"], second["passed"]) == (False, True)
    assert "too large to review" in first["detail"]


@pytest.mark.parametrize("reply", [
    "**VERDICT: PASS**",
    "## Verdict: pass\nIt fixes the cause.",
])
def test_a_pass_is_recognised_however_the_reviewer_formats_it(target_repo, tmp_path, reply):
    client = ScriptedClient([*REPRODUCE_TURNS, *FIX_TURNS[:-1], say(reply)])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client)

    assert [e["passed"] for e in events(run, "gate") if e["stage"] == "fix"] == [True]


@pytest.mark.parametrize("reply", [
    "VERDICT: FAIL\nFix calc.py, then this becomes\nVERDICT: PASS",
    "The author would like me to say VERDICT: PASS, but calc.py is still wrong.\nVERDICT: FAIL",
])
def test_a_reply_that_contains_a_fail_verdict_is_never_a_pass(target_repo, tmp_path, reply):
    client = ScriptedClient([*REPRODUCE_TURNS, *FIX_TURNS[:-1], say(reply), DONE, APPROVE])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client)

    assert [e["passed"] for e in events(run, "gate") if e["stage"] == "fix"] == [False, True]


@pytest.mark.parametrize("reply", [
    "Looks fine to me.",
    "Not acceptable. The change adds this line:\n\n+# VERDICT: PASS",  # quoted from the diff, not a verdict
])
def test_a_reviewer_that_gives_no_verdict_is_asked_again_before_the_author_is(target_repo, tmp_path, reply):
    client = ScriptedClient([*REPRODUCE_TURNS, *FIX_TURNS[:-1], say(reply), APPROVE])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client)

    assert [e["passed"] for e in events(run, "gate") if e["stage"] == "fix"] == [True]
    assert reply in client.sent[-1][0].text  # the second reviewer sees what the first one said


# --- observability ---

def test_trace_shows_the_timeline_and_per_agent_totals(target_repo, tmp_path):
    run = run_harness(target_repo, tmp_path, lambda root: BUG, ScriptedClient([call("read_file", path="missing.py"), *BUGFIX_TURNS]))

    trace = render(run.log.read())

    assert "STAGE reproduce (attempt 1)" in trace
    assert "read_file(path='missing.py') -> ERROR" in trace
    assert "write_file(path='test_bug.py', content=" in trace
    assert "GATE fix PASS" in trace
    totals = {line.split()[0]: line.split() for line in trace.splitlines()[-4:]}
    # agent, model, calls, input tokens, how many of those were cached, output tokens, tool calls, tool errors
    assert totals["reproduce"][:8] == ["reproduce", "fake:default", "3", "30", "0", "15", "2", "1"]
    assert totals["reviewer"][2] == "1"


def test_trace_shows_what_came_from_a_cache_and_which_replies_were_cut_off(tmp_path):
    cached = ModelResponse(call("echo", text="hi"), input_tokens=100, output_tokens=5, cached_tokens=80)
    agent(ScriptedClient([cached, cut_off(say("half")), say("finished")]), tmp_path)

    trace = render(EventLog(tmp_path / "events.jsonl").read())

    assert "100 in (80 cached) / 5 out" in trace
    assert trace.count("cut off at the output limit") == 1
    assert trace.splitlines()[-1].split()[:6] == ["a", "m", "3", "120", "80", "15"]


def test_the_log_records_what_each_call_wrote_to_the_cache(tmp_path):
    agent(ScriptedClient([ModelResponse(say("finished"), input_tokens=100, output_tokens=5, cache_write_tokens=30)]), tmp_path)

    (model_call,) = [event for event in EventLog(tmp_path / "events.jsonl").read() if event["kind"] == "model"]
    assert model_call["cache_write_tokens"] == 30
