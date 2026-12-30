"""Allow and deny rules for agents' tool calls, read from settings.json."""

import dataclasses
import json
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

from agent_harness import HarnessError
from agent_harness.tools import ToolError, confine
from agent_harness.types import ToolSpec

# The argument of each tool that a rule's pattern is matched against. Other tools take no pattern.
SUBJECTS = {
    "run": "command",
    "search": "pattern",
    **dict.fromkeys(("read_file", "write_file", "edit_file", "list_files"), "path"),
}
RULE = re.compile(r"([^()\s*?]+)(?:\((.+)\))?", re.DOTALL)
# What lets one command line run a second command, expand into something else or redirect.
NOT_SIMPLE = frozenset(";&|<>$`(){}[]\\\n")
SEPARATORS = re.compile(r"[;&|\n]")
UNPLAIN_PATH = "list_files: give a plain path, without wildcards or links, so that the rules can judge it"


class PermissionDenied(ToolError):
    def __init__(self, rule: str) -> None:
        super().__init__(f"not permitted by settings.json: {rule}")
        self.rule = rule


@dataclass(frozen=True)
class Rule:
    text: str
    tool: str
    pattern: str | None  # None covers every call to the tool


@dataclass(frozen=True)
class RuleSet:
    allow: tuple[Rule, ...] = ()
    deny: tuple[Rule, ...] = ()


@dataclass(frozen=True)
class Permissions:
    file: Path
    everyone: RuleSet
    agents: Mapping[str, RuleSet]

    def validate(self, agents: Iterable[str], tools: Iterable[str]) -> None:
        """Reject rules for agents or tools that do not exist, which would otherwise never apply."""
        agents, tools = set(agents), set(tools)
        for agent in self.agents:
            if agent not in agents:
                raise HarnessError(f"{self.file}: there is no agent named {agent}")
        for rules in (self.everyone, *self.agents.values()):
            for rule in (*rules.allow, *rules.deny):
                if rule.tool not in tools:
                    raise HarnessError(f"{self.file}: {rule.text}: there is no tool named {rule.tool}")
                _check_pattern(self.file, rule)


def _check_pattern(file: Path, rule: Rule) -> None:
    if rule.pattern is not None and rule.tool not in SUBJECTS:
        raise HarnessError(f"{file}: {rule.text}: {rule.tool} takes no pattern")


def _check_spelling(file: Path, rule: Rule) -> None:
    """Reject a pattern spelled unlike any subject: such a deny rule would silently do nothing."""
    pattern = rule.pattern
    if pattern is None:
        return
    if pattern != pattern.strip():
        raise HarnessError(f"{file}: {rule.text}: write the pattern without spaces around it")
    if SUBJECTS.get(rule.tool) != "path" or pattern == ".":
        return
    # A leading or trailing slash and a doubled one all leave an empty part.
    if any(part in ("", ".", "..") for part in pattern.split("/")):
        raise HarnessError(
            f"{file}: {rule.text}: write a path relative to the repository, such as src/* or src/a.py"
        )


def load_permissions(file: Path) -> Permissions:
    def table(value: object, where: str, keys: tuple[str, ...] | None = None) -> dict:
        if not isinstance(value, dict):
            raise HarnessError(f"{file}: {where} must be an object")
        for key in value:
            if keys is not None and key not in keys:
                raise HarnessError(f"{file}: unknown key {key} in {where}")
        return value

    def rules(entry: dict, key: str, where: str) -> tuple[Rule, ...]:
        texts = entry.get(key, [])
        if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
            raise HarnessError(f"{file}: {where}.{key} must be a list of rules")
        parsed = []
        for text in texts:
            match = RULE.fullmatch(text)
            if not match:
                raise HarnessError(f"{file}: {text} is not a rule; write `tool` or `tool(pattern)`")
            rule = Rule(text, match[1], match[2])
            _check_spelling(file, rule)
            # A deny rule is also tried on the whole command, so only an allow rule is dead this way.
            if key == "allow" and rule.tool == "run" and not NOT_SIMPLE.isdisjoint(rule.pattern or ""):
                raise HarnessError(
                    f"{file}: {text}: an allow rule never admits a compound command (operators, "
                    "redirections, substitutions, brackets, backslashes), so this would admit nothing; "
                    "write one rule for each command"
                )
            parsed.append(rule)
        return tuple(parsed)

    def rule_set(entry: dict, where: str) -> RuleSet:
        return RuleSet(rules(entry, "allow", where), rules(entry, "deny", where))

    def unrepeated(pairs: list[tuple[str, object]]) -> dict:
        entry = {}
        for key, value in pairs:
            if key in entry:  # only the last would be read, so the rules under the others would be lost
                raise ValueError(f"the key {key} appears twice in one object")
            entry[key] = value
        return entry

    try:
        document = json.loads(file.read_text(encoding="utf-8"), object_pairs_hook=unrepeated)
    except (OSError, ValueError) as error:
        raise HarnessError(f"{file}: {error}") from error
    document = table(document, "the file", ("permissions",))  # a misplaced "deny" would otherwise be ignored
    top = table(document.get("permissions", {}), "permissions", ("allow", "deny", "agents"))
    agents = {}
    for agent, value in table(top.get("agents", {}), "permissions.agents").items():
        where = f"permissions.agents.{agent}"
        agents[agent] = rule_set(table(value, where, ("allow", "deny")), where)
    return Permissions(file, rule_set(top, "permissions"), agents)


def _wildcard(subject: str, pattern: str) -> bool:
    """Whether `pattern` covers `subject`, where only `*` is a wildcard."""
    # fnmatch also reads `?` and `[...]`; in a set of their own both are literal.
    return fnmatchcase(subject, pattern.replace("[", "[[]").replace("?", "[?]"))


def _matches(subject: str, pattern: str) -> bool:
    if _wildcard(subject, pattern):
        return True
    # `git push *` also covers `git push`, and `src/*` covers `src`.
    return pattern.endswith((" *", "/*")) and _wildcard(subject, pattern[:-2])


def _subjects(tool: str, args: Mapping[str, object], root: Path) -> tuple[str, list[str], str]:
    """What the allow rules must match, what the deny rules are tried on, and how patterns are folded.

    Raises whatever `confine` raises for a path the tool itself would refuse.
    """
    name = SUBJECTS[tool]
    value = args.get(name, "." if name == "path" else None)
    if name == "path":
        # list_files hands the path to git, which reads a leading colon as magic and these characters as a pattern.
        if tool == "list_files" and isinstance(value, str) and (value.startswith(":") or set("*?[\\") & set(value)):
            raise PermissionDenied(UNPLAIN_PATH)
        target, top = confine(root, value), root.resolve()
        # git also resolves `..` as text, without following links as `confine` does.
        if tool == "list_files" and os.path.normpath(os.path.join(top, value)) != str(target):
            raise PermissionDenied(UNPLAIN_PATH)
        path = target.relative_to(top).as_posix().lower()
        # The tool does not strip a path, so " src/x" is not under src/. Denying tries both spellings.
        return path, [path, path.strip()], name
    if not isinstance(value, str):
        raise PermissionDenied(f"{tool}: {name} must be a string")
    subject = value.strip()
    if tool != "run":
        return subject, [subject], name
    parts = [part.strip() for part in SEPARATORS.split(subject)]
    return subject, [subject, *parts], name


def _check(tool: str, allow: list[Rule], deny: list[Rule], args: Mapping[str, object], root: Path) -> None:
    """Raise PermissionDenied if the rules, all of them for `tool`, do not let this call through."""
    bare_deny = next((rule for rule in deny if rule.pattern is None), None)
    if bare_deny:
        raise PermissionDenied(bare_deny.text)
    bare_allow = any(rule.pattern is None for rule in allow)
    if not deny and (bare_allow or not allow):
        return
    try:
        subject, denied_subjects, kind = _subjects(tool, args, root)
    except PermissionDenied:
        raise
    except Exception:
        return  # only `confine` raises otherwise: the tool calls it too and reports its own error

    def fold(pattern: str) -> str:
        return pattern.lower() if kind == "path" else pattern

    for rule in deny:
        if any(_matches(candidate, fold(rule.pattern)) for candidate in denied_subjects):
            raise PermissionDenied(rule.text)
    if not allow or bare_allow:
        return
    simple = kind != "command" or NOT_SIMPLE.isdisjoint(subject)
    if not (simple and any(_matches(subject, fold(rule.pattern)) for rule in allow)):
        raise PermissionDenied(f"{tool}: not in the allow list")


def guard(tools: list[ToolSpec], permissions: Permissions, agent: str, root: Path) -> list[ToolSpec]:
    """`tools` as `agent` may use them on the checkout at `root`."""
    sets = (permissions.everyone, permissions.agents.get(agent, RuleSet()))

    def guarded(tool: ToolSpec) -> ToolSpec:
        allow = [rule for rules in sets for rule in rules.allow if rule.tool == tool.name]
        deny = [rule for rules in sets for rule in rules.deny if rule.tool == tool.name]
        if not allow and not deny:
            return tool
        for rule in (*allow, *deny):
            _check_pattern(permissions.file, rule)

        def run(**args: object) -> str:
            _check(tool.name, allow, deny, args, root)
            return tool.run(**args)

        return dataclasses.replace(tool, run=run)

    return [guarded(tool) for tool in tools]
