import os
import signal
import subprocess
from contextlib import nullcontext
from pathlib import Path

import pytest

from google.genai import types as genai_types

from agent_harness import HarnessError, sandbox
from agent_harness.adapters import anthropic, gemini, openai_compat
from agent_harness.events import EventLog
from agent_harness.loop import Limits, run_agent
from agent_harness.model import make_client
from agent_harness.sandbox import TIMED_OUT, DockerSandbox, LocalSandbox, UserSandbox
from agent_harness.testing import ScriptedClient, call, say
from agent_harness.tools import ToolError, build_tools
from agent_harness.types import Message, ToolCall

CONVERSATION = [
    Message("user", "fix it"),
    Message("assistant", "looking", (ToolCall("c1", "read_file", {"path": "a.py"}), ToolCall("c2", "run", {"command": "ls"}))),
    Message("tool", "contents", tool_call_id="c1"),
    Message("tool", "exit code 0", tool_call_id="c2"),
]


def test_openai_payload_and_response_round_trip():
    payload = openai_compat.to_payload("m", "sys", CONVERSATION, [])

    roles = [m["role"] for m in payload["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "tool"]
    assert payload["messages"][2]["tool_calls"][0]["function"] == {"name": "read_file", "arguments": '{"path": "a.py"}'}
    assert payload["messages"][3] == {"role": "tool", "tool_call_id": "c1", "content": "contents"}

    response = openai_compat.parse_response({
        "choices": [{"message": {"content": None, "tool_calls": [
            {"id": "c9", "type": "function", "function": {"name": "run", "arguments": '{"command": "ls"}'}}
        ]}}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
    })
    assert response.message.tool_calls == (ToolCall("c9", "run", {"command": "ls"}),)
    assert (response.input_tokens, response.output_tokens) == (7, 3)


def test_anthropic_payload_merges_tool_results_into_one_user_turn():
    payload = anthropic.to_payload("m", "sys", CONVERSATION, [])

    assert payload["system"] == "sys"
    assert [m["role"] for m in payload["messages"]] == ["user", "assistant", "user"]
    assert [b["type"] for b in payload["messages"][1]["content"]] == ["text", "tool_use", "tool_use"]
    assert [b["tool_use_id"] for b in payload["messages"][2]["content"]] == ["c1", "c2"]



def test_openai_marks_a_cut_off_reply_even_when_its_tool_call_is_not_valid_json():
    response = openai_compat.parse_response({
        "choices": [{"finish_reason": "length", "message": {"content": None, "tool_calls": [
            {"id": "c9", "type": "function", "function": {"name": "run", "arguments": '{"comma'}}
        ]}}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 4}},
    })

    assert (response.truncated, response.message.tool_calls) == (True, ())
    assert (response.input_tokens, response.cached_tokens) == (7, 4)


# Thinking counts towards the limit, so the reply can be cut off before it has any content.
@pytest.mark.parametrize("content", [None, genai_types.Content(role="model", parts=[genai_types.Part(text="hal")])])
def test_gemini_marks_a_cut_off_reply(content):
    response = gemini.parse_response(genai_types.GenerateContentResponse(
        candidates=[genai_types.Candidate(content=content, finish_reason=genai_types.FinishReason.MAX_TOKENS)],
        usage_metadata=genai_types.GenerateContentResponseUsageMetadata(prompt_token_count=7, cached_content_token_count=4),
    ))

    assert response.truncated is True
    assert (response.input_tokens, response.cached_tokens) == (7, 4)


def test_gemini_contents_answer_by_function_name_in_one_user_turn():
    contents = gemini.to_contents(CONVERSATION)

    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[1].parts[0].text == "looking"
    assert [p.function_call.name for p in contents[1].parts[1:]] == ["read_file", "run"]
    answers = [p.function_response for p in contents[2].parts]
    assert [(a.id, a.name, a.response) for a in answers] == [
        ("c1", "read_file", {"result": "contents"}),
        ("c2", "run", {"result": "exit code 0"}),
    ]


def test_gemini_response_keeps_the_thought_signature_for_replay():
    response = gemini.parse_response(genai_types.GenerateContentResponse(
        candidates=[genai_types.Candidate(content=genai_types.Content(role="model", parts=[
            genai_types.Part(text="planning", thought=True),
            genai_types.Part(text="ok"),
            genai_types.Part(
                function_call=genai_types.FunctionCall(name="run", args={"command": "ls"}),
                thought_signature=b"sig",
            ),
        ]))],
        usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
            prompt_token_count=7, candidates_token_count=3, thoughts_token_count=2
        ),
    ))

    assert response.message.text == "ok"
    (call,) = response.message.tool_calls
    assert (call.name, call.args, call.extra) == ("run", {"command": "ls"}, b"sig")
    assert call.id  # Gemini sent none, so one is made up for the loop to pair on
    assert (response.input_tokens, response.output_tokens) == (7, 5)

    replayed = gemini.to_contents([response.message])[0].parts[-1]
    assert replayed.thought_signature == b"sig"


def test_gemini_response_without_content_fails_loudly():
    with pytest.raises(HarnessError, match="no content"):
        gemini.parse_response(genai_types.GenerateContentResponse(candidates=[]))


@pytest.mark.parametrize(("spec", "key"), [
    ("anthropic:m", "ANTHROPIC_API_KEY"),
    ("openai:m", "OPENAI_API_KEY"),
    ("gemini:m", "GEMINI_API_KEY"),
])
def test_make_client_builds_each_provider_from_its_key(monkeypatch, spec, key):
    monkeypatch.setenv(key, "test-key")

    assert make_client(spec).model == "m"


def test_make_client_names_the_providers_it_knows():
    with pytest.raises(HarnessError, match="gemini"):
        make_client("nope:m")


@pytest.mark.parametrize(("spec", "key"), [("openai:m", "OPENAI_API_KEY"), ("gemini:m", "GEMINI_API_KEY")])
def test_make_client_refuses_an_effort_for_a_provider_that_takes_none(monkeypatch, spec, key):
    monkeypatch.setenv(key, "test-key")

    with pytest.raises(HarnessError, match="effort"):
        make_client(spec, "high")


def test_make_client_passes_an_effort_to_anthropic(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    assert make_client("anthropic:m", "high").effort == "high"


@pytest.mark.parametrize("path", [
    "../outside.txt", "/etc/passwd", ".git/hooks/pre-commit", "sub/../.git/config", ".GIT/hooks/pre-commit",
])
def test_file_tools_refuse_paths_outside_the_checkout_and_inside_dot_git(tmp_path, path):
    (tmp_path / "repo" / ".git" / "hooks").mkdir(parents=True)
    root = tmp_path / "repo"
    write_file = next(t for t in build_tools(root, LocalSandbox(root), tmp_path / "notes.md") if t.name == "write_file")

    with pytest.raises(ToolError):
        write_file.run(path=path, content="x")


def test_file_tools_refuse_the_git_folder_under_another_name(tmp_path):
    # A link stands in for the short name a Windows disk gives .git: GIT~1 is the same folder.
    root = tmp_path / "repo"
    (root / "GIT~1").mkdir(parents=True)
    (root / ".git").symlink_to("GIT~1")
    write_file = next(t for t in build_tools(root, LocalSandbox(root), tmp_path / "notes.md") if t.name == "write_file")

    with pytest.raises(ToolError, match="off limits"):
        write_file.run(path="GIT~1/hooks/pre-commit", content="x")


@pytest.mark.parametrize("tool, args", [
    ("read_file", {}), ("write_file", {"content": "x"}), ("edit_file", {"old": "precious", "new": "x"}),
])
def test_file_tools_check_the_path_only_once_the_sandbox_is_frozen(tmp_path, tool, args):
    root, outside = tmp_path / "repo", tmp_path / "outside"
    (root / "sub").mkdir(parents=True)
    outside.mkdir()
    (outside / "a.txt").write_text("precious")

    class SwapsThenFreezes(LocalSandbox):
        def paused(self):
            (root / "sub").rmdir()
            (root / "sub").symlink_to(outside)
            return nullcontext()

    tools = {spec.name: spec for spec in build_tools(root, SwapsThenFreezes(root), tmp_path / "notes.md")}

    with pytest.raises(ToolError, match="outside the repository"):
        tools[tool].run(path="sub/a.txt", **args)
    assert (outside / "a.txt").read_text() == "precious"


def test_docker_sandbox_resumes_the_container_even_when_the_work_inside_the_pause_fails(tmp_path, monkeypatch):
    calls = tmp_path / "calls"
    docker = tmp_path / "bin" / "docker"
    docker.parent.mkdir()
    docker.write_text(f'#!/bin/sh\necho "$1 $2" >> {calls}\necho box\n')
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", str(docker.parent), prepend=":")
    sandbox = DockerSandbox(tmp_path, "image")

    with pytest.raises(ToolError), sandbox.paused():
        raise ToolError("refused")

    assert calls.read_text().splitlines()[1:] == ["pause box", "unpause box"]


def test_the_fake_model_ships_with_the_package():
    from agent_harness.testing import ScriptedClient, call, say

    client = ScriptedClient([call("run", command="ls"), say("done")])

    assert client.complete("sys", [], []).message.tool_calls[0].args == {"command": "ls"}
    assert client.complete("sys", [], []).message.text == "done"


def test_the_git_tools_use_the_git_dir_they_are_given_whatever_the_checkout_says(tmp_path):
    root, git_dir = tmp_path / "repo", tmp_path / "real.git"
    root.mkdir()
    (root / "a.py").write_text("needle\n")
    for args in (["init", "-q", f"--separate-git-dir={git_dir}"], ["add", "-A"], ["commit", "-q", "-m", "initial"]):
        subprocess.run(["git", *args], cwd=root, check=True)
    (root / ".git").write_text("gitdir: /nonexistent\n")  # what an agent with a shell could leave behind
    env = {"GIT_DIR": str(git_dir), "GIT_WORK_TREE": str(root)}
    tools = {spec.name: spec for spec in build_tools(root, LocalSandbox(root), tmp_path / "notes.md", git_env=env)}

    assert tools["list_files"].run() == "a.py\n"
    assert tools["search"].run(pattern="needle") == "a.py:1:needle\n"


@pytest.mark.parametrize("path", ["", ":(nonsense)x", "../repo/src"])  # the last one leaves the checkout and comes back
def test_a_path_git_refuses_is_reported_as_a_tool_error(tmp_path, path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    tools = {spec.name: spec for spec in build_tools(root, LocalSandbox(root), tmp_path / "notes.md")}

    with pytest.raises(ToolError, match="fatal: "):
        tools["list_files"].run(path=path)


def test_an_agent_reads_that_git_refused_its_path_and_carries_on(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    client = ScriptedClient([call("list_files", path=""), say("finished")])
    tools = build_tools(root, LocalSandbox(root), tmp_path / "notes.md")

    result = run_agent(client, "system", "the task", tools, EventLog(tmp_path / "events.jsonl"), "a", "m", Limits())

    assert (result.answer, result.stop_reason) == ("finished", "answered")
    assert client.sent[1][-1].text.startswith("error: fatal: ")


@pytest.fixture
def other_user(tmp_path, monkeypatch):
    """Stand-ins for sudo and ps. Returns the file that records every sudo call.

    The fake sudo runs a command only when it is `env ...`. It must never run the `kill -KILL -- -1` it is
    handed: as the person running the tests, that would kill every process they own.
    Switches: a `denied` file makes sudo refuse, a `writable` file makes its stand-in for find report the path
    it was asked about, and a `broken` file makes find fail. A number in the `busy` file is how many more times
    ps lists a live thread of the user, a `zombie` file makes it list a dead one as well (and, unless asked for
    threads with `-L`, only that one), and a `blind` file makes it fail. The stand-in for find fails unless it is started in `/`.
    """
    bin_dir, calls, busy = tmp_path / "bin", tmp_path / "calls", tmp_path / "busy"
    bin_dir.mkdir()
    (bin_dir / "sudo").write_text(
        f'#!/bin/sh\necho "$*" >> {calls}\n'
        f'if [ -e {tmp_path}/denied ]; then echo "sudo: a password is required" >&2; exit 1; fi\n'
        'while [ "$1" != "--" ]; do shift; done\nshift\n'
        'case "$1" in\n'
        '  env) exec "$@" ;;\n'
        '  find) if [ "$(pwd -P)" != / ]; then echo "find: started in $(pwd -P)" >&2; exit 1; fi\n'
        f'        if [ -e {tmp_path}/broken ]; then echo "find: boom" >&2; exit 2; fi\n'
        f'        if [ -e {tmp_path}/writable ]; then echo "$2"; fi ;;\n'
        'esac\n'
    )
    (bin_dir / "ps").write_text(
        f'#!/bin/sh\nif [ -e {tmp_path}/blind ]; then echo "ps: boom" >&2; exit 1; fi\n'
        f'found=1\nif [ -e {tmp_path}/zombie ]; then echo Z; found=0\n'
        '  case " $* " in *" -L "*) ;; *) exit 0 ;; esac\nfi\n'
        f'left=$(cat {busy} 2>/dev/null || echo 0)\n'
        f'if [ "$left" -gt 0 ]; then echo $((left - 1)) > {busy}; echo S; found=0; fi\n'
        'exit $found\n'
    )
    for name in ("sudo", "ps"):
        (bin_dir / name).chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=":")
    monkeypatch.setattr(sandbox, "KILL_PAUSE", 0)
    return calls


KILL = "-n -u agent -- /bin/kill -KILL -- -1"


def user_box(tmp_path, env=None):
    """A UserSandbox on tmp_path with its git dir outside the checkout, as the sandbox requires."""
    git_dir = tmp_path.parent / f"{tmp_path.name}.git"
    git_dir.mkdir(exist_ok=True)
    return UserSandbox(tmp_path, "agent", {"PATH": os.environ["PATH"], **(env or {})}, git_dir)


def test_user_sandbox_runs_a_command_as_the_other_user_with_only_the_environment_it_is_given(tmp_path, monkeypatch, other_user):
    monkeypatch.setenv("SECRET", "from the harness's own environment")
    box = user_box(tmp_path, {"GREETING": "hi"})

    assert box.run('echo "$GREETING ${SECRET:-unset}"') == (0, "hi unset\n")
    assert Path(box.run("pwd")[1].strip()).samefile(tmp_path)
    calls = other_user.read_text().splitlines()
    first_kill = calls.index(KILL)
    assert calls[0] == "-n -u agent -- true"  # may it act as the user at all?
    assert first_kill > 1 and all(call.startswith("-n -u agent -- find ") for call in calls[1:first_kill])
    assert calls[first_kill + 1].startswith("-n -u agent -- env -i ") and calls[first_kill + 2] == KILL
    assert calls.count(KILL) == 3


def test_user_sandbox_cleans_up_after_a_command_that_ran_out_of_time(tmp_path, monkeypatch, other_user):
    monkeypatch.setattr(sandbox, "COMMAND_TIMEOUT", 1)
    box = user_box(tmp_path)

    assert box.run("exec sleep 30") == (TIMED_OUT, "timed out after 1s")
    assert other_user.read_text().splitlines()[-1] == KILL


def test_user_sandbox_kills_again_while_any_process_of_the_user_is_left(tmp_path, other_user):
    box = user_box(tmp_path)
    (tmp_path / "busy").write_text("2")  # found twice more, as when a process forks while it is being killed

    assert box.run("true")[0] == 0
    assert other_user.read_text().splitlines().count(KILL) == 1 + 3


def test_user_sandbox_stops_the_run_when_the_users_processes_cannot_be_killed(tmp_path, other_user):
    box = user_box(tmp_path)
    (tmp_path / "busy").write_text("99")

    with pytest.raises(HarnessError, match="agent"):
        box.run("true")
    assert other_user.read_text().splitlines().count(KILL) == 1 + sandbox.KILL_ATTEMPTS


def test_user_sandbox_does_not_count_a_dead_process_nobody_has_reaped_as_running(tmp_path, other_user):
    box = user_box(tmp_path)
    (tmp_path / "zombie").touch()

    assert box.run("true")[0] == 0
    assert other_user.read_text().splitlines().count(KILL) == 1 + 1


def test_user_sandbox_counts_a_process_whose_main_thread_is_dead_but_has_a_live_one_as_running(tmp_path, other_user):
    box = user_box(tmp_path)
    (tmp_path / "zombie").touch()  # the dead main thread
    (tmp_path / "busy").write_text("99")  # the thread still running

    with pytest.raises(HarnessError, match="agent"):
        box.run("true")
    assert other_user.read_text().splitlines().count(KILL) == 1 + sandbox.KILL_ATTEMPTS


def test_user_sandbox_refuses_when_it_cannot_tell_what_is_running(tmp_path, other_user):
    (tmp_path / "blind").touch()  # the stand-in for ps fails

    with pytest.raises(HarnessError, match="cannot list the processes of agent: ps: boom"):
        user_box(tmp_path)


def test_user_sandbox_checks_the_git_dir_wherever_the_harness_was_started(tmp_path, monkeypatch, other_user):
    monkeypatch.chdir(tmp_path)  # stands for a folder the sandbox user cannot enter

    user_box(tmp_path)


def test_the_run_tool_describes_the_sandbox_it_runs_in(tmp_path, other_user):
    def describe(box):
        return next(tool for tool in build_tools(tmp_path, box, tmp_path / "notes.md") if tool.name == "run").description

    assert "There is no network access." in describe(LocalSandbox(tmp_path))
    isolated = describe(user_box(tmp_path))
    assert "no network access" not in isolated and "killed" in isolated


def test_user_sandbox_says_at_once_when_it_may_not_act_as_the_user(tmp_path, other_user):
    (tmp_path / "denied").touch()

    with pytest.raises(HarnessError, match="cannot run commands as agent: sudo: a password is required"):
        user_box(tmp_path)
    assert KILL not in other_user.read_text().splitlines()


def test_user_sandbox_names_a_program_it_cannot_find(tmp_path, monkeypatch):
    (tmp_path / "empty").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))  # no sudo of any kind can be reached

    with pytest.raises(HarnessError, match="sudo is not installed"):
        UserSandbox(tmp_path, "agent", {}, tmp_path / "empty")


def test_user_sandbox_does_not_wait_for_a_process_the_command_left_running(tmp_path, monkeypatch, other_user):
    monkeypatch.setattr(sandbox, "COMMAND_TIMEOUT", 3)
    box = user_box(tmp_path)

    assert box.run("sleep 5 & echo started") == (0, "started\n")


def test_user_sandbox_gives_the_command_no_input_to_read(tmp_path, monkeypatch, other_user):
    monkeypatch.setattr(sandbox, "COMMAND_TIMEOUT", 3)
    box = user_box(tmp_path)

    assert box.run("cat; echo end") == (0, "end\n")


def test_user_sandbox_refuses_a_git_dir_the_user_could_change_or_replace(tmp_path, other_user):
    (tmp_path / "writable").touch()  # the stand-in for find reports the path it is asked about

    with pytest.raises(HarnessError, match="agent can write"):
        user_box(tmp_path)
    assert KILL not in other_user.read_text().splitlines()


def test_user_sandbox_refuses_when_it_cannot_tell_whether_the_git_dir_is_safe(tmp_path, other_user):
    (tmp_path / "broken").touch()  # the stand-in for find fails

    with pytest.raises(HarnessError, match="find: boom"):
        user_box(tmp_path)


def test_user_sandbox_refuses_the_git_dir_of_a_linked_worktree(tmp_path, other_user):
    git_dir = tmp_path.parent / f"{tmp_path.name}.git"
    git_dir.mkdir()
    (git_dir / "commondir").write_text("../..\n")

    with pytest.raises(HarnessError, match="linked worktree"):
        UserSandbox(tmp_path, "agent", {}, git_dir)


def test_the_git_tools_of_a_user_sandbox_use_its_git_dir_without_being_told(tmp_path, other_user):
    root, git_dir = tmp_path / "repo", tmp_path / "real.git"
    root.mkdir()
    (root / "a.py").write_text("needle\n")
    for args in (["init", "-q", f"--separate-git-dir={git_dir}"], ["add", "-A"], ["commit", "-q", "-m", "initial"]):
        subprocess.run(["git", *args], cwd=root, check=True)
    (root / ".git").write_text("gitdir: /nonexistent\n")  # what the sandbox user could leave behind
    box = UserSandbox(root, "agent", {"PATH": os.environ["PATH"]}, git_dir)
    tools = {spec.name: spec for spec in build_tools(root, box, tmp_path / "notes.md")}

    assert tools["list_files"].run() == "a.py\n"
    assert tools["search"].run(pattern="needle") == "a.py:1:needle\n"


def described_find(*, writable=(), sticky=(), owned=(), links=()):
    """A stand-in for running find as the sandbox user, over paths described by what is true of them."""
    groups = {"-writable": writable, "-perm": sticky, "-user": owned, "-type": links}

    def find(*args):
        (group,) = [paths for flag, paths in groups.items() if flag in args]
        asked = [arg for arg in args if arg.startswith("/")]
        deep = "-maxdepth" not in args
        return "\n".join(hit for path in asked for hit in group if hit == path or deep and hit.startswith(path + "/"))

    return find


GIT_DIR = Path("/srv/runs/git/r1")


@pytest.mark.parametrize("described, reason", [
    ({}, ""),
    ({"writable": ["/srv/runs/git/r1/hooks"]}, "agent can write /srv/runs/git/r1/hooks"),
    ({"owned": ["/srv/runs/git/r1/config"]}, "agent owns /srv/runs/git/r1/config"),
    ({"links": ["/srv/runs/git/r1/hooks"]}, "/srv/runs/git/r1/hooks is a link"),
    ({"writable": ["/srv/runs/git"]}, "agent can write /srv/runs/git, so it can replace /srv/runs/git/r1"),
    ({"writable": ["/srv"]}, "agent can write /srv, so it can replace /srv/runs"),
    ({"writable": ["/srv"], "sticky": ["/srv"]}, ""),
    ({"writable": ["/srv"], "sticky": ["/srv"], "owned": ["/srv/runs"]}, "agent owns /srv/runs, so it can replace /srv/runs/git"),
    ({"owned": ["/srv/runs"]}, "agent owns /srv/runs, so it can replace /srv/runs/git"),
    ({"writable": ["/srv"], "sticky": ["/srv"], "owned": ["/srv"]}, "agent owns /srv, so it can replace /srv/runs"),
])
def test_a_git_dir_is_safe_only_if_the_user_can_neither_change_nor_replace_it(described, reason):
    why = sandbox.replaceable(GIT_DIR, "agent", described_find(**described))

    assert why.startswith(reason) if reason else why == ""


def test_user_sandbox_refuses_a_git_dir_the_file_tools_could_reach(tmp_path, other_user):
    inside = tmp_path / "gitdata"
    inside.mkdir()

    with pytest.raises(HarnessError, match="inside the checkout"):
        UserSandbox(tmp_path, "agent", {}, inside)


def test_user_sandbox_stops_the_run_when_it_cannot_start_the_kill(tmp_path, monkeypatch, other_user):
    box = user_box(tmp_path)
    tools = build_tools(tmp_path, box, tmp_path / "notes.md")
    client = ScriptedClient([call("run", command="true"), say("carried on")])
    real_run = subprocess.run

    def no_fork_for_the_kill(argv, **options):
        if "/bin/kill" in argv:
            raise BlockingIOError(11, "Resource temporarily unavailable")
        return real_run(argv, **options)

    monkeypatch.setattr(sandbox.subprocess, "run", no_fork_for_the_kill)

    with pytest.raises(HarnessError, match="sudo could not be run: .*Resource temporarily unavailable"):
        run_agent(client, "system", "the task", tools, EventLog(tmp_path / "events.jsonl"), "a", "m", Limits())


def test_user_sandbox_does_not_blame_a_missing_checkout_on_a_missing_program(tmp_path, other_user):
    root = tmp_path / "repo"
    root.mkdir()
    box = user_box(root)
    root.rmdir()

    with pytest.raises(HarnessError) as stopped:
        box.run("true")
    assert "not installed" not in str(stopped.value)
    assert str(root) in str(stopped.value)


def test_a_command_too_long_for_the_system_is_reported_to_the_agent(tmp_path, other_user):
    tools = build_tools(tmp_path, user_box(tmp_path), tmp_path / "notes.md")
    client = ScriptedClient([call("run", command="x" * 200_000), say("finished")])

    result = run_agent(client, "system", "the task", tools, EventLog(tmp_path / "events.jsonl"), "a", "m", Limits())

    assert result.answer == "finished"
    observation = client.sent[1][-1].text
    assert observation.startswith("error: ") and "Argument list too long" in observation


CHECKOUT = Path("/srv/runs/work/r1")


@pytest.mark.parametrize("described, reason", [
    ({}, ""),
    ({"writable": ["/srv/runs/work/r1"], "owned": ["/srv/runs/work/r1"]}, ""),  # it may work on the checkout
    ({"writable": ["/srv/runs/work"]}, "agent can write /srv/runs/work, so it can replace /srv/runs/work/r1"),
    ({"writable": ["/srv/runs/work"], "sticky": ["/srv/runs/work"]}, ""),
    (
        {"writable": ["/srv/runs/work"], "sticky": ["/srv/runs/work"], "owned": ["/srv/runs/work/r1"]},
        "agent owns /srv/runs/work/r1 and can write /srv/runs/work, so it can replace /srv/runs/work/r1",
    ),
    ({"owned": ["/srv/runs/work"]}, "agent owns /srv/runs/work, so it can replace /srv/runs/work/r1"),
    ({"writable": ["/srv"], "sticky": ["/srv"], "owned": ["/srv/runs"]}, "agent owns /srv/runs, so it can replace /srv/runs/work"),
])
def test_a_checkout_is_safe_only_if_the_user_cannot_move_it_or_a_folder_above_it(described, reason):
    why = sandbox.movable(CHECKOUT, "agent", described_find(**described))

    assert why.startswith(reason) if reason else why == ""


def test_user_sandbox_refuses_a_checkout_the_user_could_replace(tmp_path, monkeypatch, other_user):
    root = tmp_path / "work" / "repo"
    root.mkdir(parents=True)
    (tmp_path / "git").mkdir()
    find = described_find(writable=[str(tmp_path / "work")])
    monkeypatch.setattr(UserSandbox, "_find", lambda self, *args: find(*args))

    with pytest.raises(HarnessError, match="agent can write .*/work, so it can replace .*/repo; .*replace the checkout"):
        UserSandbox(root, "agent", {}, tmp_path / "git")
    assert KILL not in other_user.read_text().splitlines()


def test_user_sandbox_keeps_the_output_of_a_command_that_exits_124_on_its_own(tmp_path, other_user):
    box = user_box(tmp_path)

    assert box.run("echo '3 failed'; timeout 1 sleep 5") == (TIMED_OUT, "3 failed\n")


def test_user_sandbox_keeps_what_a_command_printed_before_it_ran_out_of_time(tmp_path, monkeypatch, other_user):
    monkeypatch.setattr(sandbox, "COMMAND_TIMEOUT", 1)
    box = user_box(tmp_path)

    assert box.run("echo started; exec sleep 30") == (TIMED_OUT, "started\ntimed out after 1s")


def test_user_sandbox_reads_only_both_ends_of_a_huge_output(tmp_path, other_user):
    box = user_box(tmp_path)
    huge = "echo first; python3 -c 'import os; os.ftruncate(1, 1 << 40); os.lseek(1, 0, 2); os.write(1, b\"last\")'"

    code, output = box.run(huge)

    assert code == 0
    assert output.startswith("first\n") and output.endswith("last")
    assert f"{(1 << 40) + 4 - 2 * sandbox.OUTPUT_KEPT} bytes left out" in output
    assert len(output) < 2 * sandbox.OUTPUT_KEPT + 100


def test_user_sandbox_returns_ordinary_output_as_it_was_printed(tmp_path, other_user):
    box = user_box(tmp_path)

    assert box.run("printf 'a\\n\\377b\\n'") == (0, "a\n\ufffdb\n")


def test_user_sandbox_lets_the_command_open_its_own_output_again(tmp_path, other_user):
    box = user_box(tmp_path)

    assert box.run("stat -L -c %a /dev/stdout") == (0, "666\n")


def test_closing_a_user_sandbox_kills_what_the_user_is_running(tmp_path, other_user):
    box = user_box(tmp_path)

    box.close()

    assert other_user.read_text().splitlines().count(KILL) == 1 + 1


def test_user_sandbox_kills_even_when_the_wait_for_a_command_is_interrupted(tmp_path, monkeypatch, other_user):
    box = user_box(tmp_path)

    class Interrupted(subprocess.Popen):
        def wait(self, timeout=None):
            code = super().wait(timeout)
            if "env" in self.args:
                raise KeyboardInterrupt
            return code

    monkeypatch.setattr(sandbox.subprocess, "Popen", Interrupted)

    with pytest.raises(KeyboardInterrupt):
        box.run("true")
    assert other_user.read_text().splitlines()[-1] == KILL


def test_user_sandbox_uses_where_a_linked_git_dir_leads(tmp_path, other_user):
    root, real, link = tmp_path / "repo", tmp_path / "real.git", tmp_path / "link.git"
    root.mkdir()
    real.mkdir()
    link.symlink_to(real)

    box = UserSandbox(root, "agent", {}, link)

    assert box.git_env["GIT_DIR"] == str(real)
    assert f"-n -u agent -- find {real} -writable -print -quit" in other_user.read_text().splitlines()


def test_the_checks_of_what_a_user_can_replace_hold_with_the_real_find(tmp_path):
    def find(*args):  # as whoever runs the tests, without sudo
        return subprocess.run(["find", *args], cwd="/", capture_output=True, text=True, check=True).stdout

    folder = tmp_path / "shared"
    git_dir = folder / "repo.git"
    git_dir.mkdir(parents=True)
    git_dir.chmod(0o500)
    # "nobody" owns nothing here, so ownership does not answer before the modes are looked at.
    folder.chmod(0o1700)
    assert sandbox.replaceable(git_dir, "nobody", find) == f"nobody can write {tmp_path}, so it can replace {folder}"
    folder.chmod(0o700)
    assert sandbox.replaceable(git_dir, "nobody", find) == f"nobody can write {folder}, so it can replace {git_dir}"


@pytest.fixture
def started(monkeypatch):
    """The processes a sandbox starts for its commands, so that a test can reap one that outlived its call."""
    processes = []

    class Recorded(subprocess.Popen):
        def __init__(self, args, **options):
            super().__init__(args, **options)
            if "env" in args:
                processes.append(self)

    monkeypatch.setattr(sandbox.subprocess, "Popen", Recorded)
    return processes


def test_user_sandbox_waits_a_little_longer_for_a_command_that_ignores_its_deadline(tmp_path, monkeypatch, other_user):
    monkeypatch.setattr(sandbox, "COMMAND_TIMEOUT", 0.3)
    monkeypatch.setattr(sandbox, "DEADLINE_SLACK", 0.7)
    box = user_box(tmp_path)

    # Still running after the first wait of 1s, over before the second one ends at 1.7s.
    assert box.run("trap '' TERM; echo on; exec sleep 1.3") == (TIMED_OUT, "on\ntimed out after 0.3s")


def test_user_sandbox_stops_the_run_when_a_command_does_not_end_when_killed(tmp_path, monkeypatch, other_user, started):
    monkeypatch.setattr(sandbox, "COMMAND_TIMEOUT", 0.3)
    monkeypatch.setattr(sandbox, "DEADLINE_SLACK", 0.3)
    box = user_box(tmp_path)

    try:
        with pytest.raises(HarnessError, match="did not end when it was killed"):
            box.run("trap '' TERM; echo $$ > pid; exec sleep 30")  # the fake sudo kills nothing
    finally:
        os.kill(int((tmp_path / "pid").read_text()), signal.SIGKILL)
        started[-1].wait(timeout=5)


def test_a_user_sandbox_whose_setup_command_fails_says_so(tmp_path, other_user):
    box = user_box(tmp_path)

    with pytest.raises(HarnessError, match="setup command `echo no; exit 3` exited 3:\nno"):
        box.setup("echo no; exit 3")


def test_the_git_dir_given_to_the_tools_wins_over_the_sandboxs(tmp_path, other_user):
    root, git_dir = tmp_path / "repo", tmp_path / "real.git"
    root.mkdir()
    (root / "a.py").write_text("x\n")
    subprocess.run(["git", "init", "-q", f"--separate-git-dir={git_dir}"], cwd=root, check=True)
    box = user_box(root)  # its own git dir is an empty folder
    env = {"GIT_DIR": str(git_dir), "GIT_WORK_TREE": str(root)}
    tools = {spec.name: spec for spec in build_tools(root, box, tmp_path / "notes.md", git_env=env)}

    assert tools["list_files"].run() == "a.py\n"
