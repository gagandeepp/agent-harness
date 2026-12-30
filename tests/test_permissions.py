import json
import re
import subprocess

import pytest

from agent_harness import HarnessError
from agent_harness.permissions import PermissionDenied, guard, load_permissions
from agent_harness.sandbox import LocalSandbox
from agent_harness.tools import ToolError, build_tools

SETTINGS = {"permissions": {
    "deny": ["write_file(.github/*)", "run(git push *)"],
    "agents": {"reviewer": {"allow": ["run(git diff *)", "run(git log *)", "list_files(src/*)"]}},
}}


@pytest.fixture
def tools_for(tmp_path):
    """`tools_for(agent)`: the built-in tools on a small repo, guarded by SETTINGS for that agent."""
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.py").write_text("x = 1\n")
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "initial"]):
        subprocess.run(["git", *args], cwd=root, check=True)
    file = tmp_path / "settings.json"
    file.write_text(json.dumps(SETTINGS))
    permissions = load_permissions(file)

    def tools_for(agent):
        built = build_tools(root, LocalSandbox(root), tmp_path / "notes.md")
        return {tool.name: tool for tool in guard(built, permissions, agent, root)}

    return tools_for


@pytest.mark.parametrize("command", ["git diff", "git diff HEAD -- src/a.py", "  git log --oneline  "])
def test_an_allow_rule_admits_a_simple_command_that_matches_it(tools_for, command):
    assert tools_for("reviewer")["run"].run(command=command).startswith("exit code 0")


@pytest.mark.parametrize("command", [
    "ls", "git diffx", "git diff; rm -rf .", "git diff && ls", "git diff | sh", "git diff & ls", "git diff $(id)",
    "git diff `id`", "git diff > out.txt", "git diff < in.txt", "git diff\nls", "git diff \\\nls", "git diff {a,b}",
    "FOO=1 git diff",
])
def test_an_allow_rule_never_admits_a_compound_command_or_one_it_does_not_match(tools_for, command):
    with pytest.raises(PermissionDenied) as refused:
        tools_for("reviewer")["run"].run(command=command)

    assert refused.value.rule == "run: not in the allow list"
    assert str(refused.value) == "not permitted by settings.json: run: not in the allow list"


def test_a_tool_that_no_allow_rule_names_is_not_restricted(tools_for):
    assert tools_for("reviewer")["read_file"].run(path="src/a.py") == "x = 1\n"
    assert tools_for("fix")["run"].run(command="ls src").startswith("exit code 0")


@pytest.mark.parametrize("command", ["git push", "git push origin main", "cd src && git push origin main", "ls; git push"])
def test_a_deny_rule_is_tried_on_each_part_of_a_compound_command(tools_for, command):
    with pytest.raises(PermissionDenied) as refused:
        tools_for("fix")["run"].run(command=command)

    assert refused.value.rule == "run(git push *)"


def test_a_deny_rule_does_not_catch_a_command_that_only_starts_the_same(tools_for):
    assert tools_for("fix")["run"].run(command="git pushd").startswith("exit code")


@pytest.mark.parametrize("path", [".github/workflows/ci.yml", "./.github/x", "src/../.github/x", ".GitHub/x", ".github"])
def test_a_path_rule_is_matched_on_where_the_path_leads_whatever_its_spelling(tools_for, path):
    with pytest.raises(PermissionDenied) as refused:
        tools_for("fix")["write_file"].run(path=path, content="x")

    assert refused.value.rule == "write_file(.github/*)"


def test_a_path_rule_leaves_other_paths_and_paths_outside_the_checkout_to_the_tool(tools_for):
    assert tools_for("fix")["write_file"].run(path="github/x", content="x") == "wrote github/x"
    with pytest.raises(ToolError, match="outside the repository") as refused:
        tools_for("fix")["write_file"].run(path="../x", content="x")
    assert not isinstance(refused.value, PermissionDenied)


def test_an_argument_the_agent_left_out_is_matched_as_the_tools_default(tools_for):
    with pytest.raises(PermissionDenied):
        tools_for("reviewer")["list_files"].run()  # the checkout root is not under src/
    assert tools_for("reviewer")["list_files"].run(path="src") == "src/a.py\n"


@pytest.mark.parametrize("content, message", [
    ("not json", "settings.json"),
    ('{"permissions": {"deny": "run"}}', "settings.json"),
    ('{"permissions": {"deny": ["run(git push"]}}', r"run\(git push"),
    ('{"permissions": {"unknown": []}}', "unknown"),
    ('{"deny": ["run"]}', "settings.json: unknown key deny in the file"),
    ('{"permission": {"deny": ["run"]}}', "settings.json: unknown key permission in the file"),
    ('{"permissions": {"deny": ["run"]}, "permissions": {}}', "settings.json: the key permissions appears twice"),
    ('{"permissions": {"deny": ["run"], "deny": []}}', "settings.json: the key deny appears twice"),
    ('{"permissions": {"agents": {"fix": {"deny": ["run"]}, "fix": {}}}}', "settings.json: the key fix appears twice"),
])
def test_a_settings_file_that_cannot_be_read_as_rules_is_rejected_by_name(tmp_path, content, message):
    file = tmp_path / "settings.json"
    file.write_text(content)

    with pytest.raises(HarnessError, match=message):
        load_permissions(file)


@pytest.mark.parametrize("permissions, message", [
    ({"agents": {"reviwer": {"allow": ["run"]}}}, "reviwer"),
    ({"deny": ["runn(git push *)"]}, "runn"),
    ({"deny": ["remember(secret*)"]}, "remember"),
    ({"agents": {"fix": {"deny": ["runn"]}}}, "runn"),
])
def test_a_rule_for_an_agent_or_tool_that_does_not_exist_or_takes_no_pattern_is_rejected(tmp_path, permissions, message):
    file = tmp_path / "settings.json"
    file.write_text(json.dumps({"permissions": permissions}))

    with pytest.raises(HarnessError, match=message):
        load_permissions(file).validate(agents=["reviewer", "fix"], tools=["run", "read_file", "remember"])


@pytest.mark.parametrize("content", ["{}", '{"permissions": {}}'])
def test_a_file_without_rules_changes_nothing(tmp_path, content):
    file = tmp_path / "settings.json"
    file.write_text(content)
    built = build_tools(tmp_path, LocalSandbox(tmp_path), tmp_path / "notes.md")

    assert guard(built, load_permissions(file), "fix", tmp_path) == built


def guarded(tmp_path, permissions):
    """The built-in tools on `tmp_path`, guarded for the agent `fix` by these rules."""
    file = tmp_path / "settings.json"
    file.write_text(json.dumps({"permissions": permissions}))
    built = build_tools(tmp_path, LocalSandbox(tmp_path), tmp_path / "notes.md")
    return {tool.name: tool for tool in guard(built, load_permissions(file), "fix", tmp_path)}


def test_an_allow_rule_without_a_pattern_admits_compound_commands(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)

    assert guarded(tmp_path, {"allow": ["run"]})["run"].run(command="git diff && ls").startswith("exit code 0")


def test_an_agents_own_rules_add_to_the_rules_for_everyone(tmp_path):
    tools = guarded(tmp_path, {"deny": ["run(git push *)"], "agents": {"fix": {"deny": ["read_file"]}}})

    for tool, args, rule in (("run", {"command": "git push"}, "run(git push *)"), ("read_file", {"path": "a"}, "read_file")):
        with pytest.raises(PermissionDenied) as refused:
            tools[tool].run(**args)
        assert refused.value.rule == rule


@pytest.mark.parametrize("args", [{}, {"command": ["git", "diff"]}])
def test_a_call_whose_command_cannot_be_judged_is_refused(tmp_path, args):
    with pytest.raises(PermissionDenied, match="command must be a string"):
        guarded(tmp_path, {"deny": ["run(git push *)"]})["run"].run(**args)


def test_git_pathspec_magic_cannot_get_around_a_rule_for_list_files(tmp_path):
    with pytest.raises(PermissionDenied, match="give a plain path"):
        guarded(tmp_path, {"allow": ["list_files(src/*)"]})["list_files"].run(path=":(exclude)/../src/x")


def test_space_around_a_path_is_not_ignored_by_an_allow_rule_nor_a_way_past_a_deny_rule(tmp_path):
    tools = guarded(tmp_path, {"allow": ["write_file(src/*)"], "deny": ["write_file(src/secret)"]})

    for path in (" src/x", "src/secret "):
        with pytest.raises(PermissionDenied):
            tools["write_file"].run(path=path, content="x")


def test_a_pattern_for_a_tool_without_a_subject_is_rejected_even_if_nothing_validated_it(tmp_path):
    with pytest.raises(HarnessError, match="remember"):
        guarded(tmp_path, {"deny": ["remember(secret*)"]})


@pytest.mark.parametrize("rule", [
    "write_file(.github/)", "write_file(/etc/*)", "write_file(./x/*)", "write_file(a/../b)", "write_file(a//b)",
    "write_file( src/*)", "run(git push * )", "run( git push *)", "search(password )",
])
def test_a_pattern_that_can_never_match_is_rejected(tmp_path, rule):
    with pytest.raises(HarnessError, match=re.escape(rule)):
        guarded(tmp_path, {"deny": [rule]})


def test_an_allow_rule_for_a_compound_command_is_rejected_because_it_would_admit_nothing(tmp_path):
    rule = "run(npm test && npm run lint)"

    with pytest.raises(HarnessError, match=f"settings.json: {re.escape(rule)}: .*one rule for each command"):
        guarded(tmp_path, {"allow": [rule]})


def test_a_deny_rule_for_a_compound_command_loads_and_refuses_it(tmp_path):
    with pytest.raises(PermissionDenied):
        guarded(tmp_path, {"deny": ["run(npm test && npm run lint)"]})["run"].run(command="npm test && npm run lint")


@pytest.mark.parametrize("rule", ["write_file(*)", "list_files(.)", "write_file(.github/*)", "write_file(*/secrets/*)"])
def test_a_path_pattern_spelled_like_the_paths_it_is_matched_against_loads(tmp_path, rule):
    guarded(tmp_path, {"deny": [rule]})


def test_brackets_in_a_path_pattern_name_a_folder_literally(tmp_path):
    tools = guarded(tmp_path, {"deny": ["write_file(app/[id]/*)"]})

    with pytest.raises(PermissionDenied):
        tools["write_file"].run(path="app/[id]/page.tsx", content="x")
    assert tools["write_file"].run(path="app/i/page.tsx", content="x") == "wrote app/i/page.tsx"


@pytest.mark.parametrize("pattern, other", [("echo a?", "echo ab"), ("echo [ab]", "echo a")])
def test_only_a_star_is_a_wildcard_in_a_command_pattern(tmp_path, pattern, other):
    run = guarded(tmp_path, {"deny": [f"run({pattern})"]})["run"].run

    with pytest.raises(PermissionDenied):
        run(command=pattern)
    assert run(command=other).startswith("exit code 0")


@pytest.fixture
def linked_repo(tmp_path):
    """A repo with folders whose names git could read as a pattern, and a link into a subfolder."""
    for folder in ("src/sub", "app/[id]", "app/i", "app/d", "secrets"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "f").write_text("x\n")
    (tmp_path / "link").symlink_to("src/sub")
    for args in (["init", "-q"], ["add", "-A"]):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)
    return tmp_path


@pytest.mark.parametrize("permissions, path", [
    ({"allow": ["list_files(src/*)"]}, "link/.."),
    ({"allow": ["list_files(app/[id]/*)"]}, "app/[id]/*"),
    ({"deny": ["list_files(secrets/*)"]}, "sec*"),
    ({"deny": ["list_files(secrets/*)"]}, "secret?"),
    ({"deny": ["list_files(secrets/*)"]}, "[s]ecrets"),
    ({"deny": ["list_files(secrets/*)"]}, "s\\ecrets"),
])
def test_a_list_files_path_that_git_would_read_differently_from_the_rules_is_refused(linked_repo, permissions, path):
    with pytest.raises(PermissionDenied, match="give a plain path"):
        guarded(linked_repo, permissions)["list_files"].run(path=path)


def test_ordinary_spellings_of_a_path_are_still_judged_by_where_they_lead(linked_repo):
    list_files = guarded(linked_repo, {"allow": ["list_files(src/*)", "list_files(.)"]})["list_files"].run

    for path in ("src", "src/", "./src", "src/../src", str(linked_repo / "src")):
        assert list_files(path=path) == "src/sub/f\n"
    assert "src/sub/f\n" in list_files()
    with pytest.raises(ToolError, match="outside the repository"):
        list_files(path="..")


def test_an_agent_with_no_rule_for_list_files_can_still_pass_a_glob(linked_repo):
    assert guarded(linked_repo, {"deny": ["write_file(src/*)"]})["list_files"].run(path="sec*") == "secrets/f\n"
