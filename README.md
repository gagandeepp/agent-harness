# agent-harness

A model-agnostic agent harness. It clones a GitHub repo, takes a Jira bug ticket or an `intent.md`
from that repo, and works it through a gated pipeline to a tested branch or a draft PR.

It needs Python 3.11+, `git`, and (optionally) `docker` and `gh`. Its only Python dependencies
are the three vendor SDKs the model adapters use: `anthropic`, `openai` and `google-genai`.

## Run it

```sh
pip install -e ".[dev]"

# A Jira bug ticket (needs JIRA_BASE_URL, JIRA_EMAIL, JIRA_API_TOKEN)
agent-harness run --repo owner/name --jira ABC-123 --model anthropic:<model-id>

# A feature, from an intent file committed in the target repo
agent-harness run --repo owner/name --intent docs/kudos/intent.md --model openai:<model-id>

# See what a run did, step by step, and what it cost
agent-harness trace runs/<timestamp>

# Continue a run that crashed or was stopped, after its last passed stage. On a finished run this
# only delivers again: after a failed push, or to take a shadow run further with --mode draft-pr
agent-harness resume runs/<timestamp> --model openai:<model-id>

# Score a model on past tickets, then compare two scorecards
agent-harness eval cases.jsonl --model openai:<model-id> --trials 3
agent-harness compare runs/<a>/scorecard.json runs/<b>/scorecard.json
```

Each run writes `runs/<timestamp>/`: the clone (`workspace/`), every event (`events.jsonl`),
the checkpoints (`state.json`), the agents' shared notes (`notes.md`), the result
(`change.diff`), and one `mcp-<server>.log` per MCP server.

To learn how the harness works inside, read [docs/HARNESS.md](docs/HARNESS.md). It walks through
the loop, tools and sandbox, context and state, verification, observability and evals, each
with the test that demonstrates it.

## Swapping the model

`--model provider:model` sets the model for every agent that does not name its own. An agent on an
`anthropic` model can also set its reasoning `effort` (see the agent fields below).

| Provider | Covers | Environment |
|---|---|---|
| `openai` | Any Chat Completions endpoint: OpenAI, Azure OpenAI v1, Ollama, vLLM | `OPENAI_API_KEY`, `OPENAI_BASE_URL` |
| `anthropic` | Anthropic Messages API | `ANTHROPIC_API_KEY` |
| `gemini` | Gemini API | `GEMINI_API_KEY` |

Each adapter calls its vendor's official SDK. Set the key in the shell that runs `agent-harness`;
no `.env` file is read.

To add a provider, write one file in `src/agent_harness/adapters/` that translates `agent_harness.types`
to and from its SDK, and add it to `make_client`. Nothing else knows which vendor is in use.

## Configuring agents, tools, skills, subagents and MCP

```sh
agent-harness init my-harness    # copies the built-in agents into a folder you can edit
agent-harness run ... --config my-harness
```

```
my-harness/
  system.md            rules every agent gets
  agents/<name>.md     one file per agent
  skills/<name>/SKILL.md
  mcp.json
```

Without `--config` the built-in agents run as they are. With it, a file in your folder replaces
the built-in of the same name, and anything else you add is new.

### Agents

An agent is a markdown file. The body is its prompt; the frontmatter is what it may use.

```markdown
---
description: Bug pipeline, stage 2. Fixes the cause so the reproducing test passes.
tools: read_file, list_files, search, edit_file, run, "mcp__jira__get_*"
skills: "*"
subagents: explorer
model: openai:<model-id>
---
Stage: fix the bug. ...
```

| Field | Meaning |
|---|---|
| `description` | Required. Shown to agents that can delegate to this one |
| `tools` | Allowlist of tool names or glob patterns. Not listed means not available |
| `skills` | Allowlist of skills, same matching. `"*"` is every skill |
| `subagents` | Agents this one may delegate to |
| `model` | Overrides `--model` for this agent only |
| `effort` | Reasoning effort: `low`, `medium`, `high`, `xhigh` or `max`. Anthropic only; an agent that sets it on another provider stops the run |

A name without a wildcard that matches nothing stops the run before any model call, so a typo
cannot silently strip a tool.

The pipelines run the agent whose name matches the stage: `reproduce` and `fix` for bugs;
`spec`, `plan` and `implement` for features. Edit those files to change how a stage behaves.

### Tools

Built-in: `read_file`, `write_file`, `edit_file`, `list_files`, `search`, `run`, and `remember`,
which saves a note that every later agent in the run is shown. An agent that has skills or
subagents also gets `skill` and `delegate`. Every other tool comes from an MCP server.

### Skills

A skill is a folder with a `SKILL.md` whose frontmatter has a `description`. Agents see only
the name and description up front and load the body with the `skill` tool when the work calls
for it, so a long skill costs nothing until it is used. Other files in the folder can be loaded
the same way.

Skills are read from two places: `skills/` in your config folder, and `.agent-harness/skills/` in the
target repo, which is where a repo's own conventions belong. Yours win a name clash.

### Subagents

A subagent is any agent that another agent lists under `subagents`. The caller hands it a task
with the `delegate` tool; it runs in a fresh context with its own tools and model, and only its
final answer returns. This keeps a long search out of the caller's context, and lets a cheap
model do the reading. Delegation is one level deep.

The built-in `explorer` is a read-only search subagent that every stage agent may call. The
built-in `reviewer` and `repro-check` are run by the harness itself: `reviewer` as the last check on
a fix or a feature, `repro-check` to judge whether a failing test shows the reported bug.

### MCP servers

`mcp.json` uses the standard shape. `${VAR}` is filled from the environment, so no secret needs
to be in the file.

```json
{
  "mcpServers": {
    "jira": {
      "command": "npx",
      "args": ["-y", "<an-mcp-server-package>"],
      "env": { "API_TOKEN": "${JIRA_API_TOKEN}" }
    }
  }
}
```

Each server's tools appear as `mcp__<server>__<tool>`. No agent gets them until its `tools`
line lists them, by name or by pattern such as `"mcp__jira__get_*"`.

Two things to know:

- Only stdio servers are supported. Reach a remote (HTTP) server through a stdio bridge such as `mcp-remote`.
- MCP servers run on this machine, outside the sandbox, with the credentials you give them.
  A tool that writes (opens a PR, comments on a ticket) does so even in `shadow` mode. Grant
  read tools by pattern and write tools by exact name.

## The target repo

The harness reads `.agent-harness.toml` from the target repo's root:

```toml
[commands]
setup = "dotnet restore"            # optional; the only step with network access
test  = "dotnet test --no-restore"  # required; this is the gate
lint  = "dotnet format --verify-no-changes"  # optional; also a gate

[sandbox]
image = "mcr.microsoft.com/dotnet/sdk:8.0"
```

Without that file it guesses from the stack (Python, Node, .NET, Go, Rust, Maven). The guesses
are in `repo_config.py`; a `.agent-harness.toml` is more reliable.

Git and GitHub access use whatever `git` and `gh` are already signed in with on this machine.

## Pipelines and gates

| | Stages | Gate after each stage |
|---|---|---|
| Bug ticket | reproduce, fix | After reproduce: the test command fails without timing out, and the `repro-check` agent agrees that the new test fails because of the reported bug. After fix: the reproducing test is restored if it was changed, test and lint pass, and the reviewer agent passes the diff |
| intent.md | spec, plan, implement | A person approves `spec.md` and `plan.md` (written next to the intent). After implement: test and lint pass, and the reviewer agent passes the diff |

Both start by checking that test and lint pass on the untouched repo. A stage that fails its
gate is retried in a fresh context with the failure output, three times at most. Every passed
stage is a checkpoint for `agent-harness resume`.

Each agent run is bounded: 40 steps, a token budget, a stop when it repeats itself, and
compaction when its conversation outgrows the context budget. The limits are in `loop.Limits`.

## Autonomy

| `--mode` | What leaves this machine |
|---|---|
| `shadow` (default) | Nothing from the harness. Local branch and `change.diff` only |
| `branch` | Pushes `agent-harness/<ref>` |
| `draft-pr` | Pushes and opens a draft PR with `gh` |

## Sandbox

Agent shell commands run in one Docker container per run, which is frozen while the harness itself
reads or writes files in the checkout. `.git` is mounted read-only and the
network is disconnected after `setup`. `--no-sandbox` runs commands directly on this machine
instead, with no isolation.

A program that embeds the harness where it cannot start containers can use `UserSandbox`, which
runs each command through `sudo` as a second, unprivileged Unix user and kills everything that
user is running afterwards. It needs that user, used for nothing else, and a sudo rule that lets
the program run commands as them without a password. The CLI does not offer it.

It does less than the Docker sandbox:

- The environment you give it is passed on the command line, so other users of the machine and
  sudo's log can see it. Put nothing secret in it.
- The network stays on.
- Nothing is frozen while the harness touches the checkout: it relies on no process of the user
  outliving a command. That holds only if the user has no way to start work later (cron, `at`,
  systemd user timers), so the machine must not offer those to the user.
- You name its git dir (the `git_dir` argument), and the built-in tools that run git use it. It
  must be a full git dir, and not inside the checkout unless it is the checkout's `.git`, where the
  file tools do not go. The constructor also refuses it unless the user can neither change nor
  replace it:
  - nothing in it is writable by the user;
  - the user owns nothing in it;
  - it holds no symbolic link;
  - the user owns no folder above it, and can write one only if it is sticky.

  The user must be able to read the git dir and the folders above it: the check works by looking as
  that user, and it refuses when it cannot look.
- `workspace.py` and `verify.py` follow the checkout's own `.git` instead, so do not use them on a
  checkout this user can write. The CLI never does: it offers only `LocalSandbox` and
  `DockerSandbox`.

## Evals

Each line of the cases file is one past ticket whose fix is already merged:

```json
{"id": "ABC-123", "repo": "owner/name", "base_sha": "<commit before the fix>", "fix_sha": "<fix commit>",
 "title": "...", "body": "...", "oracle_paths": ["tests/test_thing.py"]}
```

The harness works from `base_sha` without seeing the fix. Its result is then scored by running
the tests the real fix added (`oracle_paths`). `--trials N` runs each case N times, because
agents are not deterministic. The run writes `scorecard.json` with the pass rate, tokens, model
calls and time per case, and how each trial ended. `agent-harness compare` sets two scorecards side by
side and marks regressions, so the same cases compare models and agent configurations alike.

## Layout

```
src/agent_harness/
  types.py        vendor-neutral messages, tool calls, tool specs
  model.py        ModelClient protocol and make_client
  adapters/       one file per provider
  loop.py         the agent loop and its stop conditions
  context.py      conversation compaction
  tools.py        the built-in tools
  mcp.py          stdio MCP client
  definitions.py  loads agents, skills and mcp.json
  runtime.py      a run: assembles each agent's prompt and tools; skill and delegate tools; notes
  state.py        checkpoints for resume
  pipelines.py    stages, retries and checkpoints
  verify.py       the gates
  trace.py        timeline and cost table from events.jsonl
  sandbox.py      Docker and local command execution
  workspace.py    clone, branch, commit, push, draft PR
  repo_config.py  .agent-harness.toml and stack detection
  intake.py       Jira ticket or intent.md to a WorkItem
  evals.py        replay past tickets, scorecards, comparison
  defaults/       built-in agents and system.md
docs/HARNESS.md   how each part works, with the test that shows it
```

## Not built yet

- Parallel tool calls and parallel subagents: everything runs one at a time.
- Mid-stage resume: an interrupted stage restarts from its beginning.
- HTTP MCP transport, and MCP resources and prompts. Tools only.
- Feature evals. Only bug tickets have a history to replay.
