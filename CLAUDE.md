# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`agent-harness` is a model-agnostic agent harness. It clones a target GitHub repo, takes a Jira bug ticket or an `intent.md`, and works it through a gated pipeline to a tested branch or draft PR. The CLI entry point is `agent-harness` (`src/agent_harness/cli.py`).

`README.md` covers usage and configuration. `docs/HARNESS.md` explains each part of the harness and names the test that demonstrates it; read it before changing `loop.py`, `context.py`, `verify.py` or `pipelines.py`.

## Commands

```sh
uv run --extra dev pytest                      # whole suite, about 233 tests
uv run --extra dev pytest tests/test_harness.py::test_resume_continues_after_the_last_passed_stage
uv run --extra dev pytest -k "reviewer"        # by name
pip install -e ".[dev]"                        # alternative to uv; then run `pytest` and `agent-harness`
```

- There is no linter, formatter or type checker configured. Do not invent one.
- **Run tests from a POSIX shell (Git Bash or WSL), not PowerShell.** `LocalSandbox` runs commands with `sh -c`, and the test fixture's gate is `python3 -B -m unittest`. From PowerShell 14 of the 34 tests fail with `FileNotFoundError`; from Git Bash all pass (slowly, about 3.5 minutes on Windows).
- The checked-in `.venv` is a Linux (WSL) environment. On Windows, point uv elsewhere, e.g. `UV_PROJECT_ENVIRONMENT=<some temp dir> uv run --extra dev pytest`, so it is not replaced.
- The tests need no model, network or Docker: a scripted fake model drives everything.

## Constraints that shape the code

- **No runtime dependencies.** `dependencies = []` in `pyproject.toml`; everything is the standard library (HTTP in `adapters/http.py`, the MCP stdio client in `mcp.py`, a hand-written frontmatter parser in `definitions.py`). Do not add a package to solve a problem. `pytest` is the only dev dependency.
- **Only `adapters/` and `model.make_client` know which vendor is in use.** Everything else speaks `agent_harness.types` (`Message`, `ToolCall`, `ToolSpec`, `ModelResponse`). A new provider is one adapter file plus a branch in `make_client`.
- Built-in agent prompts are package data (`src/agent_harness/defaults/`). A new file type there must be added to `[tool.setuptools.package-data]`.

## Architecture

### How a run flows

1. `runtime.create_run` clones the target repo to `runs/<timestamp>/workspace/`, turns the ticket or intent into a `WorkItem` (`intake.py`), creates the branch, and writes the first `state.json`.
2. `runtime.open_run` attaches to a run folder (new or interrupted). It loads `.agent-harness.toml` (`repo_config.py`) and the agent, skill and MCP definitions (`definitions.py`), starts the sandbox and MCP servers, and yields a frozen `Run` that every other module receives.
3. `pipelines.PIPELINES[item.kind]` runs the stages: `reproduce`, `fix` for a bug; `spec`, `plan`, `implement` for a feature. A stage runs the agent whose file name matches the stage name.
4. `workspace.deliver` commits and, depending on `--mode`, pushes or opens a draft PR.

### The stage loop (`pipelines._stage`)

Run the agent, then run the stage's gate from `verify.py`. If the gate fails, start a new attempt in a fresh context whose task includes the gate's output, at most `MAX_ATTEMPTS` (3) times. A passed stage is appended to `state.completed` and saved, which is what `agent-harness resume` skips over. The green baseline is itself a checkpoint, because the tests are red on purpose after `reproduce`.

### Conventions to keep

- **A gate returns `""` on pass and the failure text otherwise.** That text becomes the next attempt's feedback. The same holds for `Run.approve`. Gates chain with `or`, cheapest and most objective first (`bug_fixed`: restore the reproducing test, then test and lint, then the reviewer agent).
- **The agent's claim to be finished is never a check.** A stop reason of `step_limit`, `token_budget` or `stuck` is not a failure either; the gate alone decides.
- **Tool errors are observations, not exceptions.** Tools raise `ToolError`; `loop._call_tool` turns failures into a result starting with `error:` for the model to read.
- **Every agent starts with an empty conversation**, including retries and subagents. The only thing that crosses contexts is `notes.md`, written by the `remember` tool and appended to each later agent's task in `runtime.run_named_agent`.
- **Repo config and definitions are read in `open_run`, before any agent runs**, so an agent cannot rewrite its own gates. The config is saved in `state.json` with the baseline checkpoint, and a resumed run uses that copy, not the file in the workspace. For the same reason the target repo may contribute skills (`.agent-harness/skills/`) but never agents or MCP servers.
- **Permissions (`settings.json`) are read with the definitions, before any agent runs, and never from the target repo.**
- **Allowlists fail loudly.** In `runtime._select`, a tool, skill or subagent name without a wildcard that matches nothing raises `HarnessError`. `open_run` assembles every agent up front so this happens before any model call.
- **Delegation is one level deep.** `_assemble` withholds the `delegate` tool from a subagent.
- **`events.jsonl` is the only log.** Anything the harness does goes through `EventLog.emit`; `trace.py` and the eval scorecards are built from that file alone.
- File tools act on the checkout directly and are confined by `tools.confine` (nothing outside the checkout or inside `.git`). Anything that executes goes through `sandbox.py`.

## Tests

`src/agent_harness/testing.py` holds the fake model, and `tests/conftest.py` the fixtures to reuse:

- `ScriptedClient` replays a list of assistant turns and records what it was sent (`seen`, `sent`). An `Exception` in the list is a scripted outage.
- `call(name, **args)` and `say(text)` build those turns. In `conftest.py`, `BUGFIX_TURNS` is a complete honest bug run.
- `target_repo` is a small git repo with a buggy `add()`; `run_harness` runs a pipeline against it in shadow mode with no Docker.

Tests are named as sentences describing the behaviour. `docs/HARNESS.md` refers to tests by name and states the test count, so update it when a test it cites is renamed or the count changes.
