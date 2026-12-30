"""A run: the cloned repo, its sandbox, everything the operator configured, and how one agent executes."""

from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

from agent_harness import HarnessError
from agent_harness.definitions import AgentDef, Definitions, Skill, load_definitions
from agent_harness.events import EventLog
from agent_harness.intake import WorkItem
from agent_harness.loop import Limits, run_agent
from agent_harness.mcp import McpServer
from agent_harness.model import ModelClient, check_effort
from agent_harness.permissions import guard
from agent_harness.repo_config import RepoConfig, load_repo_config
from agent_harness.sandbox import DockerSandbox, LocalSandbox, Sandbox
from agent_harness.state import RunState
from agent_harness.tools import ToolError, build_tools
from agent_harness.types import AgentResult, ToolSpec
from agent_harness.workspace import clone, git, start_branch


@dataclass(frozen=True)
class Run:
    run_dir: Path
    state: RunState
    root: Path
    config: RepoConfig
    definitions: Definitions
    tools: list[ToolSpec]  # every tool that exists in this run: built-in plus MCP
    default_model: str
    client_for: Callable[[str, str], ModelClient]  # ("provider:model", effort) -> client
    sandbox: Sandbox
    log: EventLog
    approve: Callable[[Path], str]  # "" to approve, otherwise the reviewer's feedback
    limits: Limits

    @property
    def item(self) -> WorkItem:
        return self.state.item

    @property
    def notes(self) -> Path:
        return self.run_dir / "notes.md"


def create_run(run_dir: Path, repo: str, ref: str | None, load_item: Callable[[Path], WorkItem]) -> None:
    """Start a run folder: clone the target repo, read the work item, branch, and write the first state."""
    run_dir.mkdir(parents=True)
    root = run_dir / "workspace"
    clone(repo, root, ref)
    item = load_item(root)
    start_branch(root, item)
    RunState(item, base=git(root, "rev-parse", "HEAD").strip()).save(run_dir / "state.json")


@contextmanager
def open_run(
    *,
    run_dir: Path,
    default_model: str,
    client_for: Callable[[str, str], ModelClient],
    use_docker: bool,
    approve: Callable[[Path], str],
    config_dir: Path | None = None,
    limits: Limits = Limits(),
) -> Iterator[Run]:
    """Attach to a run folder, new or interrupted, and start its sandbox and MCP servers."""
    if not (run_dir / "state.json").is_file():
        raise HarnessError(f"{run_dir} is not a run folder")
    state = RunState.load(run_dir / "state.json")
    root = (run_dir / "workspace").resolve()
    # An agent must not redefine its own gates, so the repo's config is read only until the baseline
    # passes. A resumed run takes it from the state, because by then an agent may have edited the file.
    if state.completed and not state.config:
        raise HarnessError(f"{run_dir} was made by an older version that did not save its config; start a new run")
    config = state.config = state.config or load_repo_config(root)
    definitions = load_definitions(config_dir, root)
    if use_docker and not config.image:
        raise HarnessError("no sandbox image: set [sandbox] image in .agent-harness.toml, or pass --no-sandbox")
    log = EventLog(run_dir / "events.jsonl")

    def log_stop(kind: object, error: BaseException | None, trace: object) -> None:
        if error:
            log.emit("stopped", {"error": f"{type(error).__name__}: {error}"})

    with ExitStack() as stack:
        stack.push(log_stop)
        sandbox = DockerSandbox(root, config.image) if use_docker else LocalSandbox(root)
        stack.callback(sandbox.close)
        sandbox.setup(config.setup)
        tools = build_tools(root, sandbox, run_dir / "notes.md")
        for server_def in definitions.mcp_servers:
            server = McpServer(server_def, run_dir / f"mcp-{server_def.name}.log")
            stack.callback(server.close)
            tools += server.tools()
        run = Run(
            run_dir, state, root, config, definitions, tools, default_model, client_for,
            sandbox, log, approve, limits,
        )
        definitions.permissions.validate(
            agents=definitions.agents, tools=[*(tool.name for tool in tools), "skill", "delegate"]
        )
        for agent in definitions.agents.values():
            _assemble(run, agent, is_subagent=False)  # fail on a bad definition now, not mid-run
            check_effort(agent.model or default_model, agent.effort)
        yield run


def run_named_agent(run: Run, name: str, task: str, is_subagent: bool = False) -> AgentResult:
    """Run one configured agent on a task in a fresh context."""
    agent = run.definitions.agents[name]
    system, tools = _assemble(run, agent, is_subagent)
    model = agent.model or run.default_model
    # Notes are the run's working memory: the one thing that crosses from one context to the next.
    if run.notes.is_file():
        task += f"\n\n# Notes saved earlier in this run\n\n{run.notes.read_text()}"
    return run_agent(
        run.client_for(model, agent.effort), system, task, tools, run.log, agent=name, model=model, limits=run.limits
    )


def _assemble(run: Run, agent: AgentDef, is_subagent: bool) -> tuple[str, list[ToolSpec]]:
    """The system prompt and tools this agent's definition grants it, under the permission rules."""
    definitions = run.definitions
    allowed = _select((tool.name for tool in run.tools), agent.tools, "tool", agent.name)
    tools = [tool for tool in run.tools if tool.name in allowed]
    system = [definitions.system, agent.prompt, f"The test command is `{run.config.test}`."]

    skills = [definitions.skills[name] for name in _select(definitions.skills, agent.skills, "skill", agent.name)]
    if skills:
        tools.append(_skill_tool(run, skills))
        listing = "\n".join(f"- {skill.name}: {skill.description}" for skill in skills)
        system.append(f"# Skills\n\nBefore doing work a skill covers, load it with the `skill` tool.\n\n{listing}")

    # One level only: a subagent cannot delegate further.
    subagents = _select(definitions.agents, agent.subagents, "subagent", agent.name)
    if subagents and not is_subagent:
        tools.append(_delegate_tool(run, subagents))
        listing = "\n".join(f"- {name}: {definitions.agents[name].description}" for name in subagents)
        system.append(
            "# Subagents\n\nHand a self-contained task to one with the `delegate` tool. It knows nothing "
            f"of this conversation, and only its final answer comes back.\n\n{listing}"
        )
    return "\n\n".join(system), guard(tools, definitions.permissions, agent.name, run.root)


def _select(available: Iterable[str], patterns: tuple[str, ...], kind: str, agent: str) -> list[str]:
    """Names matching the agent's allowlist. A plain name that matches nothing is a typo, so it is an error."""
    names = list(available)
    chosen: list[str] = []
    for pattern in patterns:
        matches = [name for name in names if fnmatchcase(name, pattern)]
        if not matches and not any(char in pattern for char in "*?["):
            raise HarnessError(f"agent '{agent}' lists {kind} '{pattern}', which does not exist")
        chosen += matches
    return list(dict.fromkeys(chosen))


def _skill_tool(run: Run, skills: list[Skill]) -> ToolSpec:
    folders = {skill.name: skill.folder for skill in skills}

    def skill(name: str, file: str = "SKILL.md") -> str:
        if name not in folders:
            raise ToolError(f"unknown skill {name}; choose one of {', '.join(folders)}")
        with run.sandbox.paused():
            target = (folders[name] / file).resolve()
            if not target.is_relative_to(folders[name]):
                raise ToolError(f"{file} is outside the skill")
            return target.read_text()

    return ToolSpec(
        "skill",
        "Load a skill's instructions (its SKILL.md), or another file that the skill refers to.",
        {
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": list(folders)},
                "file": {"type": "string", "description": "Path inside the skill. Default: SKILL.md"},
            },
            "required": ["name"],
        },
        skill,
    )


def _delegate_tool(run: Run, names: list[str]) -> ToolSpec:
    def delegate(agent: str, task: str) -> str:
        if agent not in names:
            raise ToolError(f"cannot delegate to {agent}; choose one of {', '.join(names)}")
        result = run_named_agent(run, agent, task, is_subagent=True)
        return result.answer or f"(the subagent stopped without answering: {result.stop_reason})"

    return ToolSpec(
        "delegate",
        "Run a subagent on a task and get its final answer.",
        {
            "type": "object",
            "properties": {
                "agent": {"type": "string", "enum": names},
                "task": {"type": "string", "description": "Everything the subagent needs to know."},
            },
            "required": ["agent", "task"],
        },
        delegate,
    )
