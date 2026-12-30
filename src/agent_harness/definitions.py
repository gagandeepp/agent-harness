"""Loads what the operator configures: agents, skills, and MCP servers.

Built-in agents ship in `defaults/`. A config folder (`--config DIR`) can replace any of them by
file name and add agents, skills, a `system.md`, a `settings.json` (permission rules), and an
`mcp.json`. The target repo can add skills under `.agent-harness/skills/`, and nothing else: agents,
permissions and MCP servers decide what runs on this machine, so they stay with the operator.
"""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from agent_harness import HarnessError
from agent_harness.permissions import Permissions, load_permissions

DEFAULTS = Path(__file__).parent / "defaults"
AGENT_FIELDS = {"name", "description", "tools", "skills", "subagents", "model", "effort"}
EFFORTS = ("low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class AgentDef:
    name: str
    description: str
    prompt: str
    tools: tuple[str, ...]  # names or glob patterns, e.g. "mcp__github__get_*"
    skills: tuple[str, ...]
    subagents: tuple[str, ...]
    model: str  # "provider:model", or "" for the run's default
    effort: str  # one of EFFORTS, or "" to leave it to the provider


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    folder: Path  # resolved at load, so a link an agent puts in its place later leads outside it


@dataclass(frozen=True)
class McpServerDef:
    name: str
    command: tuple[str, ...]
    env: dict[str, str]


@dataclass(frozen=True)
class Definitions:
    system: str
    agents: dict[str, AgentDef]
    skills: dict[str, Skill]
    mcp_servers: list[McpServerDef]
    permissions: Permissions


def load_definitions(config_dir: Path | None, repo_root: Path) -> Definitions:
    if config_dir and not config_dir.is_dir():
        raise HarnessError(f"config folder {config_dir} does not exist; create one with `agent-harness init`")
    layers = [DEFAULTS, config_dir] if config_dir else [DEFAULTS]

    agents = {}
    for layer in layers:
        for file in sorted((layer / "agents").glob("*.md")):
            agents[file.stem] = _load_agent(file)

    skills = {}
    # The operator's folder is read last so its skills win a name clash with the repo's.
    for folder in [repo_root / ".agent-harness" / "skills"] + [layer / "skills" for layer in layers[1:]]:
        for file in sorted(folder.glob("*/SKILL.md")):
            fields, _ = _frontmatter(file)
            if "description" not in fields:
                raise HarnessError(f"{file}: frontmatter needs a description")
            resolved = file.parent.resolve()
            if folder.is_relative_to(repo_root) and not resolved.is_relative_to(repo_root.resolve()):
                raise HarnessError(f"{file.parent} is a link that leads outside the repository")
            skills[file.parent.name] = Skill(file.parent.name, fields["description"], resolved)

    def last(name: str) -> Path:
        return next(layer / name for layer in reversed(layers) if (layer / name).is_file())

    mcp_file = config_dir / "mcp.json" if config_dir else None
    return Definitions(
        last("system.md").read_text().strip(),
        agents,
        skills,
        _load_mcp(mcp_file) if mcp_file and mcp_file.is_file() else [],
        load_permissions(last("settings.json")),
    )


def _load_agent(file: Path) -> AgentDef:
    fields, body = _frontmatter(file)
    unknown = fields.keys() - AGENT_FIELDS
    if unknown or "description" not in fields:
        raise HarnessError(
            f"{file}: frontmatter needs a description and allows only {sorted(AGENT_FIELDS)}; "
            f"unknown: {sorted(unknown)}"
        )
    effort = fields.get("effort", "")
    if effort and effort not in EFFORTS:
        raise HarnessError(f"{file}: effort must be one of {', '.join(EFFORTS)}, not {effort!r}")
    return AgentDef(
        name=file.stem,
        description=fields["description"],
        prompt=body,
        tools=_names(fields.get("tools", "")),
        skills=_names(fields.get("skills", "")),
        subagents=_names(fields.get("subagents", "")),
        model=fields.get("model", ""),
        effort=effort,
    )


def _frontmatter(file: Path) -> tuple[dict[str, str], str]:
    """Parse the flat `key: value` header these files use. Indented lines continue the previous value."""
    text = file.read_text().replace("\r\n", "\n")
    header, separator, body = text.removeprefix("---\n").partition("\n---\n")
    if not text.startswith("---\n") or not separator:
        raise HarnessError(f"{file}: expected a frontmatter block between two --- lines")
    fields: dict[str, str] = {}
    key = ""
    for line in header.splitlines():
        if not line.strip():
            continue
        if line[0].isspace() and key:
            fields[key] = f"{fields[key]} {line.strip()}".strip()
            continue
        key, colon, value = line.partition(":")
        if not colon:
            raise HarnessError(f"{file}: cannot read frontmatter line {line!r}")
        key = key.strip()
        value = value.strip()
        # A YAML block marker means the value is on the indented lines that follow.
        fields[key] = "" if value in (">", "|", ">-", "|-") else value.strip("\"'")
    return fields, body.strip()


def _names(value: str) -> tuple[str, ...]:
    items = (item.strip().strip("\"'") for item in value.strip("[]").split(","))
    return tuple(item for item in items if item)


def _load_mcp(file: Path) -> list[McpServerDef]:
    """Read the standard {"mcpServers": {name: {command, args, env}}} file. ${VAR} is filled from the environment."""

    def expand(value: str) -> str:
        try:
            return re.sub(r"\$\{(\w+)\}", lambda match: os.environ[match.group(1)], value)
        except KeyError as error:
            raise HarnessError(f"{file}: environment variable {error} is not set") from error

    servers = []
    for name, entry in json.loads(file.read_text())["mcpServers"].items():
        if "command" not in entry:
            raise HarnessError(
                f"{file}: server '{name}' has no command. Only stdio servers are supported; "
                "reach a remote server through a stdio bridge."
            )
        command = (entry["command"], *entry.get("args", []))
        servers.append(
            McpServerDef(
                name,
                tuple(expand(part) for part in command),
                {key: expand(value) for key, value in entry.get("env", {}).items()},
            )
        )
    return servers
