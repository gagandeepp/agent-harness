"""What the operator sees when a run cannot continue: one message and a next step, not a traceback."""

import pytest
from conftest import commit

from agent_harness import HarnessError
from agent_harness.cli import main
from agent_harness.events import EventLog
from agent_harness.model import make_client
from agent_harness.sandbox import DockerSandbox
from agent_harness.trace import render
from agent_harness.types import Message

UNREACHABLE = "http://127.0.0.1:1"  # nothing listens on port 1, so this fails at once and stays on this machine


@pytest.fixture
def harness_run(target_repo, tmp_path, monkeypatch):
    """Runs `agent-harness run` on the target repo from an empty folder; returns its exit message and run folder."""
    monkeypatch.chdir(tmp_path)

    def run(*source: str, model: str = "openai:m") -> tuple[str, object]:
        source = source or ("--intent", "docs/multiply/intent.md")
        monkeypatch.setattr("sys.argv", [
            "agent-harness", "run", "--repo", str(target_repo), *source,
            "--model", model, "--mode", "branch", "--no-sandbox",
        ])
        with pytest.raises(SystemExit) as stop:
            main()
        [run_dir] = (tmp_path / "runs").iterdir()
        return stop.value.code, run_dir

    return run


def test_a_missing_api_key_stops_the_run_with_its_name_and_the_command_to_continue(harness_run, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    message, run_dir = harness_run(model="anthropic:m")

    assert "ANTHROPIC_API_KEY is not set" in message
    name = f"runs/{run_dir.name}"
    assert f"agent-harness trace {name}" in message
    assert f"agent-harness resume {name} --model anthropic:m --mode branch --no-sandbox" in message


def test_a_failing_setup_command_is_reported_and_recorded_in_the_event_log(harness_run, target_repo):
    (target_repo / ".agent-harness.toml").write_text('[commands]\ntest = "true"\nsetup = "echo no such package; exit 3"\n')
    commit(target_repo, "break the setup")

    message, run_dir = harness_run()

    assert "setup command" in message and "no such package" in message
    assert "STOPPED HarnessError: setup command" in render(EventLog(run_dir / "events.jsonl").read())


def test_unset_jira_variables_are_named_and_no_resume_is_offered_for_a_run_that_never_started(harness_run, monkeypatch):
    monkeypatch.delenv("JIRA_BASE_URL", raising=False)

    message, _ = harness_run("--jira", "ABC-1")

    assert "JIRA_BASE_URL is not set" in message
    assert "agent-harness resume" not in message and "agent-harness trace" not in message


def test_an_unreachable_jira_is_reported(harness_run, monkeypatch):
    for name, value in {"JIRA_BASE_URL": UNREACHABLE, "JIRA_EMAIL": "e", "JIRA_API_TOKEN": "t"}.items():
        monkeypatch.setenv(name, value)

    message, _ = harness_run("--jira", "ABC-1")

    assert "could not fetch ABC-1" in message


@pytest.mark.parametrize("provider, key, base_url", [
    ("anthropic", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL"),
    ("openai", "OPENAI_API_KEY", "OPENAI_BASE_URL"),
    ("gemini", "GEMINI_API_KEY", "GOOGLE_GEMINI_BASE_URL"),
])
def test_a_failed_model_call_stops_the_run_and_names_the_model(monkeypatch, provider, key, base_url):
    monkeypatch.setenv(key, "test-key")
    monkeypatch.setenv(base_url, UNREACHABLE)
    monkeypatch.setattr("time.sleep", lambda seconds: None)  # do not wait between the SDK's own retries

    with pytest.raises(HarnessError, match=f"{provider}:m"):
        make_client(f"{provider}:m").complete("system", [Message("user", "hi")], [])


def test_docker_problems_are_reported_with_what_docker_said(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(HarnessError, match="docker is not installed"):
        DockerSandbox(tmp_path, "image")

    docker = tmp_path / "docker"
    docker.write_text("#!/bin/sh\necho no such image >&2\nexit 125\n")
    docker.chmod(0o755)
    with pytest.raises(HarnessError, match="no such image"):
        DockerSandbox(tmp_path, "image")
