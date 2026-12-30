import json
import sys
from pathlib import Path

import pytest
from conftest import BUG, BUGFIX_TURNS, DONE, ScriptedClient, call, commit, events, run_harness, say

from agent_harness import HarnessError
from agent_harness.definitions import DEFAULTS, McpServerDef, load_definitions
from agent_harness.mcp import McpServer
from agent_harness.permissions import load_permissions
from agent_harness.runtime import create_run, open_run
from agent_harness.tools import ToolError
from agent_harness.types import Message

FAKE_SERVER = str(Path(__file__).parent / "fake_mcp_server.py")
EDITING_TOOLS = "read_file, list_files, search, write_file, edit_file, run"


def write_agent(config_dir: Path, name: str, frontmatter: str, body: str = "Do the stage.") -> None:
    (config_dir / "agents").mkdir(parents=True, exist_ok=True)
    (config_dir / "agents" / f"{name}.md").write_text(f"---\n{frontmatter}\n---\n{body}\n")


def write_skill(skills_dir: Path, name: str, description: str, body: str) -> None:
    (skills_dir / name).mkdir(parents=True)
    (skills_dir / name / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\n{body}\n")



def test_config_folder_replaces_and_adds_agents_and_reads_folded_frontmatter(tmp_path):
    config = tmp_path / "config"
    write_agent(config, "fix", "description: >\n  Custom fix\n  agent\ntools: [read_file, \"mcp__jira__*\"]\nmodel: openai:small", "My fix prompt.")
    write_agent(config, "reviewer", "description: Reviews diffs\ntools: read_file")

    agents = load_definitions(config, tmp_path).agents

    assert agents["fix"].description == "Custom fix agent"
    assert agents["fix"].tools == ("read_file", "mcp__jira__*")
    assert (agents["fix"].model, agents["fix"].prompt) == ("openai:small", "My fix prompt.")
    assert agents["reviewer"].tools == ("read_file",)
    assert agents["reproduce"].subagents == ("explorer",)  # built-ins not overridden are kept


@pytest.mark.parametrize("frontmatter, message", [
    ("description: d\ntool: read_file", "unknown: \\['tool'\\]"),
    ("tools: read_file", "needs a description"),
])
def test_agent_file_with_a_misspelt_or_missing_field_is_rejected(tmp_path, frontmatter, message):
    write_agent(tmp_path / "config", "fix", frontmatter)

    with pytest.raises(HarnessError, match=message):
        load_definitions(tmp_path / "config", tmp_path)


def test_an_agents_effort_is_read_and_an_unknown_level_is_rejected(tmp_path):
    write_agent(tmp_path / "config", "fix", "description: d\ntools: read_file\neffort: high")
    assert load_definitions(tmp_path / "config", tmp_path).agents["fix"].effort == "high"
    assert load_definitions(None, tmp_path).agents["fix"].effort == ""

    write_agent(tmp_path / "config", "fix", "description: d\neffort: extreme")
    with pytest.raises(HarnessError, match="effort"):
        load_definitions(tmp_path / "config", tmp_path)


def test_an_agents_effort_reaches_the_client_it_runs_on(target_repo, tmp_path):
    config = tmp_path / "config"
    write_agent(config, "reproduce", f"description: d\ntools: {EDITING_TOOLS}\neffort: low")
    client, asked = ScriptedClient(BUGFIX_TURNS), []

    def client_for(model, effort):
        asked.append((model, effort))
        return client

    run_harness(target_repo, tmp_path, lambda root: BUG, None, config_dir=config, client_for=client_for)

    assert ("fake:default", "low") in asked and ("fake:default", "") in asked


def test_an_effort_on_an_agent_whose_provider_takes_none_stops_the_run_before_any_model_call(target_repo, tmp_path):
    config = tmp_path / "config"
    write_agent(config, "fix", f"description: d\ntools: {EDITING_TOOLS}\nmodel: openai:some-model\neffort: high")
    client = ScriptedClient(BUGFIX_TURNS)

    with pytest.raises(HarnessError, match="effort"):
        run_harness(target_repo, tmp_path, lambda root: BUG, client, config_dir=config)
    assert client.seen == []


def test_an_effort_on_an_agent_that_inherits_a_model_that_takes_none_stops_the_run(target_repo, tmp_path):
    config = tmp_path / "config"
    write_agent(config, "fix", f"description: d\ntools: {EDITING_TOOLS}\neffort: high")
    create_run(tmp_path / "run", str(target_repo), None, lambda root: BUG)
    asked = []

    with pytest.raises(HarnessError, match="effort"):
        with open_run(
            run_dir=tmp_path / "run", default_model="openai:some-model", client_for=lambda *spec: asked.append(spec),
            use_docker=False, approve=lambda path: "", config_dir=config,
        ):
            pytest.fail("the run opened")
    assert asked == []


def test_agent_sees_only_the_tools_its_definition_lists(target_repo, tmp_path):
    config = tmp_path / "config"
    write_agent(config, "reproduce", "description: d\ntools: read_file, write_file")
    client = ScriptedClient(BUGFIX_TURNS)

    run_harness(target_repo, tmp_path, lambda root: BUG, client, config_dir=config)

    reproduce_tools, fix_tools = client.seen[0][1], client.seen[3][1]
    assert reproduce_tools == ["read_file", "write_file"]
    assert {"edit_file", "run", "delegate"} <= set(fix_tools)


def test_a_tool_name_that_does_not_exist_fails_before_any_model_call(target_repo, tmp_path):
    config = tmp_path / "config"
    write_agent(config, "fix", "description: d\ntools: read_fil")
    client = ScriptedClient([])

    with pytest.raises(HarnessError, match="agent 'fix' lists tool 'read_fil', which does not exist"):
        run_harness(target_repo, tmp_path, lambda root: BUG, client, config_dir=config)
    assert client.seen == []


def test_skills_from_the_repo_and_the_config_folder_are_listed_and_loadable(target_repo, tmp_path):
    write_skill(target_repo / ".agent-harness" / "skills", "house-style", "Naming rules for this repo", "Use snake_case.")
    (target_repo / ".agent-harness" / "skills" / "house-style" / "examples.md").write_text("good_name = 1\n")
    commit(target_repo, "add a repo skill")
    config = tmp_path / "config"
    write_skill(config / "skills", "anti-slop", "Keep changes minimal", "No drive-by refactors.")
    client = ScriptedClient([
        call("skill", name="house-style"),
        call("skill", name="house-style", file="examples.md"),
        call("skill", name="house-style", file="../../../calc.py"),
        *BUGFIX_TURNS,
    ])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client, config_dir=config)

    system = client.seen[0][0]
    assert "- house-style: Naming rules for this repo" in system
    assert "- anti-slop: Keep changes minimal" in system
    results = [event["result"] for event in events(run, "tool") if event["name"] == "skill"]
    assert "Use snake_case." in results[0]
    assert results[1] == "good_name = 1\n"
    assert results[2] == "error: ../../../calc.py is outside the skill"


def test_a_skill_folder_that_an_agent_turns_into_a_link_does_not_lead_out_of_the_checkout(target_repo, tmp_path):
    write_skill(target_repo / ".agent-harness" / "skills", "house-style", "Naming rules", "Use snake_case.")
    commit(target_repo, "add a repo skill")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "key").write_text("s3cret")
    swap = f"rm -r .agent-harness/skills/house-style && ln -s {outside} .agent-harness/skills/house-style"
    client = ScriptedClient([
        call("run", command=swap), *BUGFIX_TURNS[:2],  # the gate sends the link back
        call("skill", name="house-style", file="key"), call("run", command="rm .agent-harness/skills/house-style"),
        DONE, *BUGFIX_TURNS[2:],
    ])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client)

    [result] = [event["result"] for event in events(run, "tool") if event["name"] == "skill"]
    assert result == "error: key is outside the skill"


def test_a_repo_skill_that_links_out_of_the_repository_is_rejected(target_repo, tmp_path):
    write_skill(tmp_path / "elsewhere", "leaky", "d", "body")
    (target_repo / ".agent-harness" / "skills").mkdir(parents=True)
    (target_repo / ".agent-harness" / "skills" / "leaky").symlink_to(tmp_path / "elsewhere" / "leaky")

    with pytest.raises(HarnessError, match="outside the repository"):
        load_definitions(None, target_repo)


def test_delegate_runs_a_subagent_with_its_own_tools_and_model_and_returns_its_answer(target_repo, tmp_path):
    config = tmp_path / "config"
    write_agent(config, "explorer", "description: Finds code\ntools: read_file, search\nmodel: fake:small", "You find code.")
    main = ScriptedClient([call("delegate", agent="explorer", task="Where is add defined?"), *BUGFIX_TURNS])
    small = ScriptedClient([call("delegate", agent="explorer", task="recurse"), Message("assistant", "calc.py line 1")])
    clients = {"fake:default": main, "fake:small": small}

    run = run_harness(target_repo, tmp_path, lambda root: BUG, None, config_dir=config, client_for=lambda model, effort: clients[model])

    system, tools = small.seen[0]
    assert "You find code." in system
    assert tools == ["read_file", "search"]  # no delegate: a subagent cannot delegate further
    delegations = [event["result"] for event in events(run, "tool") if event["name"] == "delegate"]
    assert delegations == ["error: unknown tool delegate", "calc.py line 1"]
    assert {(e["agent"], e["model"]) for e in events(run, "model")} == {
        ("reproduce", "fake:default"), ("repro-check", "fake:default"), ("explorer", "fake:small"),
        ("fix", "fake:default"), ("reviewer", "fake:default"),
    }


def test_mcp_tools_reach_only_the_agents_that_list_them(target_repo, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_SERVER", FAKE_SERVER)
    config = tmp_path / "config"
    config.mkdir()
    (config / "mcp.json").write_text(json.dumps(
        {"mcpServers": {"fake": {"command": sys.executable, "args": ["${FAKE_SERVER}"]}}}
    ))
    write_agent(config, "reproduce", f'description: d\ntools: {EDITING_TOOLS}, "mcp__fake__*"')
    client = ScriptedClient([call("mcp__fake__echo", text="hi"), *BUGFIX_TURNS])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client, config_dir=config)

    assert "mcp__fake__echo" in client.seen[0][1]
    assert "mcp__fake__echo" not in client.seen[4][1]  # the fix agent did not list it
    assert events(run, "tool")[0]["result"] == "echo: hi"


def test_mcp_tool_error_is_reported_to_the_model_and_a_missing_server_stops_the_run(tmp_path):
    server = McpServer(McpServerDef("fake", (sys.executable, FAKE_SERVER), {}), tmp_path / "fake.log")
    [echo] = server.tools()
    try:
        assert echo.parameters["required"] == ["text"]
        with pytest.raises(ToolError, match="text is required"):
            echo.run(wrong="argument")
    finally:
        server.close()

    with pytest.raises(HarnessError, match="MCP server 'gone' could not start"):
        McpServer(McpServerDef("gone", ("no-such-mcp-binary",), {}), tmp_path / "gone.log")


def test_mcp_config_with_an_unset_variable_or_a_remote_url_is_rejected(tmp_path):
    (tmp_path / "mcp.json").write_text(json.dumps({"mcpServers": {"a": {"command": "x", "env": {"T": "${UNSET_TOKEN_VAR}"}}}}))
    with pytest.raises(HarnessError, match="UNSET_TOKEN_VAR"):
        load_definitions(tmp_path, tmp_path)

    (tmp_path / "mcp.json").write_text(json.dumps({"mcpServers": {"a": {"url": "https://example.com/mcp"}}}))
    with pytest.raises(HarnessError, match="Only stdio servers are supported"):
        load_definitions(tmp_path, tmp_path)


def write_settings(config_dir: Path, permissions: dict) -> None:
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "settings.json").write_text(json.dumps({"permissions": permissions}))


def test_settings_come_from_the_config_folder_or_the_built_in_file_and_never_from_the_target_repo(target_repo, tmp_path):
    (target_repo / ".agent-harness").mkdir()
    for inside in (target_repo, target_repo / ".agent-harness"):
        (inside / "settings.json").write_text('{"permissions": {"deny": ["read_file"]}}')
    write_settings(tmp_path / "config", {"deny": ["run(git push *)"]})

    configured = load_definitions(tmp_path / "config", target_repo).permissions
    assert configured == load_permissions(tmp_path / "config" / "settings.json")
    assert load_definitions(None, target_repo).permissions == load_permissions(DEFAULTS / "settings.json")


def test_a_call_the_settings_refuse_reaches_the_agent_as_an_error_and_is_marked_in_the_log(target_repo, tmp_path):
    write_settings(tmp_path / "config", {"agents": {"reproduce": {"deny": ["write_file(blocked.txt)"]}}})
    client = ScriptedClient([call("write_file", path="blocked.txt", content="x"), *BUGFIX_TURNS])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client, config_dir=tmp_path / "config")

    assert client.sent[1][-1].text == "error: not permitted by settings.json: write_file(blocked.txt)"
    assert not (run.root / "blocked.txt").exists()
    assert [event["denied"] for event in events(run, "tool")][:2] == ["write_file(blocked.txt)", ""]


def test_a_rule_that_names_no_real_agent_stops_the_run_before_any_model_call(target_repo, tmp_path):
    write_settings(tmp_path / "config", {"agents": {"reviwer": {"allow": ["run"]}}})
    client = ScriptedClient(BUGFIX_TURNS)

    with pytest.raises(HarnessError, match="reviwer"):
        run_harness(target_repo, tmp_path, lambda root: BUG, client, config_dir=tmp_path / "config")
    assert client.seen == []


def test_rules_on_skill_delegate_and_mcp_tools_are_accepted_and_applied(target_repo, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_SERVER", FAKE_SERVER)
    config = tmp_path / "config"
    write_skill(config / "skills", "anti-slop", "Keep changes minimal", "No drive-by refactors.")
    write_agent(config, "reproduce", f'description: d\ntools: {EDITING_TOOLS}, "mcp__fake__*"\nskills: "*"\nsubagents: explorer')
    (config / "mcp.json").write_text(json.dumps(
        {"mcpServers": {"fake": {"command": sys.executable, "args": ["${FAKE_SERVER}"]}}}
    ))
    write_settings(config, {"deny": ["skill", "delegate", "mcp__fake__echo"]})
    client = ScriptedClient([
        call("skill", name="anti-slop"),
        call("delegate", agent="explorer", task="Where is add defined?"),
        call("mcp__fake__echo", text="hi"),
        *BUGFIX_TURNS,
    ])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client, config_dir=config)

    assert [event["denied"] for event in events(run, "tool")][:3] == ["skill", "delegate", "mcp__fake__echo"]


def test_a_subagent_follows_its_own_rules_and_not_those_of_the_agent_that_called_it(target_repo, tmp_path):
    write_settings(tmp_path / "config", {"agents": {"reproduce": {"deny": ["read_file"]}, "explorer": {"deny": ["search"]}}})
    client = ScriptedClient([
        call("delegate", agent="explorer", task="Where is add defined?"),
        call("read_file", path="calc.py"), call("search", pattern="add"), say("calc.py"),  # the explorer
        call("read_file", path="calc.py"), call("search", pattern="add"),
        *BUGFIX_TURNS,
    ])

    run = run_harness(target_repo, tmp_path, lambda root: BUG, client, config_dir=tmp_path / "config")

    refused = {(e["agent"], e["name"]): e["denied"] for e in events(run, "tool") if e["name"] in ("read_file", "search")}
    assert refused == {
        ("explorer", "read_file"): "", ("explorer", "search"): "search",
        ("reproduce", "read_file"): "read_file", ("reproduce", "search"): "",
    }
