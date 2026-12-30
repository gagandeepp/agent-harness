# How this harness works

A model on its own turns text into text. A harness is everything around it that turns that into
finished work: the loop that lets it act, the tools it acts with, the box it acts in, what it
remembers, how its work is checked, and how you find out what happened. This guide takes those
six parts in order. Each section says what the part is for, where it lives, how this code does
it, and what to change to see it work.

Everything here runs without a model, so you can study it offline:

```sh
pip install -e ".[dev]"
pytest                      # 237 tests; each one drives the harness with a scripted fake model
```

`src/agent_harness/testing.py` holds the fake: `ScriptedClient` replays a list of assistant turns and
records every conversation it was sent. Reading a test next to the module it covers is the
fastest way in.

| Part | Module | Tests |
|---|---|---|
| 1. The loop | `loop.py` | `test_harness.py`, "the loop" |
| 2. Tools and sandbox | `tools.py`, `permissions.py`, `sandbox.py`, `mcp.py` | `test_seams.py`, `test_permissions.py`, `test_configuration.py` |
| 3. Context and state | `context.py`, `state.py`, notes in `runtime.py` | `test_harness.py`, "context" and "state" |
| 4. Verification and feedback | `verify.py`, `pipelines.py` | `test_harness.py`, "verification" |
| 5. Observability | `events.py`, `trace.py` | `test_harness.py`, "observability" |
| 6. Evals | `evals.py` | `test_pipelines.py`, the last test |

## 1. The loop

**What it is for.** A model cannot touch anything. It can only say what it wants done. The loop
is what does it and reports back, over and over, until the model says it has finished.

**How it works here.** `run_agent` in `loop.py` is the whole thing. One pass is one step:

1. **Reason and act.** Send the conversation to the model. The reply has two parts: text (its
   reasoning) and tool calls (its actions). This is the ReAct pattern; modern tool-calling APIs
   return both in one message.
2. **Observe.** Run each tool call and append the result to the conversation as a `tool` message.
3. **Repeat.** A reply with no tool call is the answer, and the loop ends.

The model never sees a Python exception. A bad call (unknown tool, missing argument, missing
file) becomes an observation that starts with `error:`, and the model reads it and adapts. That
one decision, in `_call_tool`, is most of what makes an agent robust.

A reply that hits the model's output limit is thrown away, and the agent is told so. Half a reply
can look like a finished answer, and half a tool call can parse as a whole one: a file write that
stops in the middle of the file.

The rest of the function exists because the loop has no natural end. Four things stop it:

| Stop | Why |
|---|---|
| `answered` | The model replied without a tool call |
| `step_limit` | A hard cap on steps (`Limits.max_steps`) |
| `token_budget` | A hard cap on total tokens for this agent (`Limits.max_tokens`) |
| `stuck` | The agent made the identical calls and got the identical results five steps running. After the third it gets a note telling it so |

None of the last three is treated as a failure. The loop returns an `AgentResult` with the stop
reason, and the stage's gate (part 4) decides whether the work is good enough.

**Try it.** In `test_loop_warns_an_agent_that_repeats_itself_then_stops_it`, change `STUCK_NUDGE`
and watch which conversation first carries the note.

## 2. Tools and sandbox

**What they are for.** Tools are the agent's hands. The sandbox is the room it works in, built
so that a wrong or hostile command costs you nothing.

**Tools.** A tool is a `ToolSpec`: a name, a description, a JSON schema for its arguments, and a
function. The name, description and schema are sent to the model on every call; they are prompt,
so their wording matters as much as the system prompt's. `build_tools` in `tools.py` defines
seven. Things to notice:

- **Paths are confined.** `confine` follows links, then refuses anything outside the checkout or
  inside `.git`, whatever name the disk gives it. The `--intent` file goes through the same check
  (`test_an_intent_file_that_links_to_a_private_file_is_refused`).
- **Output is capped.** `truncate` keeps the head and a larger tail, because a test run reports
  its failures at the end. Uncapped output is the fastest way to fill a context window.
- **`edit_file` demands exactly one match.** The model has to quote enough surrounding text to be
  unambiguous, which stops silent edits to the wrong place.
- **Each agent gets an allowlist.** `runtime._assemble` filters the tools by the agent's
  definition, so a spec-writing agent has no shell at all.

**Permissions.** The allowlist says which tools an agent has; the rules in `settings.json`
(`permissions.py`) limit what it may do with them. `guard` wraps each tool that has a rule, so a
refused call becomes an `error:` observation like any other. A deny rule wins over an allow rule, and
an allow rule on `run` with a pattern never admits a compound command, or `npm test && rm -rf .`
would pass as a test run
(`test_an_allow_rule_never_admits_a_compound_command_or_one_it_does_not_match`). A path rule judges
where the path leads, not how it is spelled
(`test_a_path_rule_is_matched_on_where_the_path_leads_whatever_its_spelling`). Rules on `run` only
compare text, so the sandbox stays the boundary.

MCP (`mcp.py`) is the same idea across a process boundary: the harness asks a server what tools
it has and exposes them as more `ToolSpec`s.

**Sandbox.** File tools act on the checkout directly; anything that executes goes through
`sandbox.py`. `DockerSandbox` is the real one:

- One container per run, with the checkout mounted in.
- `.git` is mounted read-only. The harness later runs `git commit` on your machine, and a
  writable `.git` would let the agent plant a hook that runs there.
- The container is frozen (`docker pause`) while a file tool or a gate touches the checkout from
  outside. Otherwise a process the agent left running could swap a path for a link to one of your
  files, after the path was checked and before it is used.
- A change that contains a git repository of its own is sent back before git looks inside it. Git
  obeys a nested repository's config, which can name a command to run, here on your machine.
  The target repo's own submodules are never entered either, so changes in them are not committed.
- The network is disconnected after the setup command, so nothing can be fetched or sent out
  while the agent works.
- Memory and process limits, and a timeout on every command.

`LocalSandbox` runs commands on your machine. It is there for tests and for trusted repos.

`UserSandbox` is for a program that embeds the harness where it cannot start containers. It runs
each command as a second, unprivileged user and kills everything that user is running afterwards,
so nothing is left to change the checkout while the harness reads it
(`test_user_sandbox_kills_again_while_any_process_of_the_user_is_left`). The harness's git tools
must not follow a `.git` that user could have written, so you name the git dir, and it is refused if
the user could change or replace it
(`test_user_sandbox_refuses_a_git_dir_the_user_could_change_or_replace`). It isolates less than
Docker: the README lists what it leaves open.

**Try it.** `test_file_tools_refuse_paths_outside_the_checkout_and_inside_dot_git` lists the
escapes that are blocked. Add one you think might get through.

## 3. Context and state

**What they are for.** The model remembers nothing between calls: every step resends the whole
conversation. Context management decides what is in that conversation. State is whatever must
outlive it.

There are three layers here, from shortest-lived to longest.

**The conversation (`context.py`).** It grows with every step, and most of the growth is tool
output that stops mattering quickly. When a call's input passes `Limits.context_budget`,
`compact` runs, cheapest tier first:

1. **Clear old observations.** Tool results outside the last few turns are replaced with a
   placeholder. The agent's reasoning and its calls stay, so it still knows what it tried.
2. **Summarise.** If that is not enough, one model call condenses the old turns into a summary,
   which is attached to the task. Only the recent turns are kept verbatim.

Three rules hold throughout. The task is never dropped. A cut never separates a tool call from
its result (the APIs reject that). And a model's thinking, which the Anthropic adapter sends back
with each turn, is dropped when the conversation is compacted, because the API accepts it only
after the exact messages that led to it. There is no tokenizer in this code; `compact` calibrates one
from the token count the model just reported for the same conversation.

**Notes (`remember` tool, `runtime.run_named_agent`).** Every stage, every retry and every
subagent starts with an empty conversation. That is deliberate: a fresh context is cheap and
focused. The cost is rediscovery, so an agent can save a line with `remember`, and the notes file
is added to the task of every agent that runs afterwards. It is the only thing that crosses from
one context to the next.

**Run state (`state.py`).** `state.json` records which checkpoints the pipeline has passed. The
checkout on disk already holds the code, so `agent-harness resume <run>` reattaches and continues after
the last passed stage. A crash, a model outage, or closing your laptop costs one stage at most.

**Try it.** `test_loop_compacts_a_long_run_and_the_agent_continues_from_its_summary` shows the
conversation before and after. `test_resume_continues_after_the_last_passed_stage` kills a run
with a scripted outage and picks it up.

## 4. Verification and feedback

**What it is for.** An agent will tell you it is finished whether or not it is. The harness never
takes its word. A stage is done when a check the harness runs itself says so, and when a check
fails, its output is the most useful thing you can give the next attempt.

**How it works here.** `pipelines._stage` is the control loop: run the agent, run the gate, and
on failure start a fresh attempt whose task includes the gate's output, three times at most.
`verify.py` holds the checks, ordered from objective to subjective:

| Layer | Check | Catches |
|---|---|---|
| Baseline | Tests and lint pass before any change | A repo whose checks cannot be trusted as a gate |
| Reproduction | The test command fails, without timing out, after the reproduce stage added a file | A "fix" for a bug nobody demonstrated |
| Repro-check agent | A second agent reads the new test and its output against the ticket | A test that fails for the wrong reason, such as a syntax error |
| Evidence protection | The reproducing test is restored if the fix stage changed it | Passing by weakening the test |
| Commands | Tests and lint pass | Broken code |
| Reviewer agent | A second agent reads the diff against the ticket | What tests cannot see: scope creep, special-casing |
| Person | Approval of `spec.md` and `plan.md` | Building the wrong thing |

A reviewing agent sees the whole diff or the gate fails: a pass must not cover changes it was not
shown. What it reviews is what the harness staged, and that is also what gets committed.

The reviewer is the weakest layer and it is placed last on purpose: it only runs on work that
already passed everything objective. Give it a different model from the author (`model:` in
`agents/reviewer.md`); a model reviewing its own output shares its blind spots.

**Try it.** `test_a_fix_that_guts_the_reproducing_test_is_undone_and_sent_back` plays an agent
that cheats, and shows the feedback it gets.

## 5. Observability

**What it is for.** An agent run is a long chain of decisions you did not make. When it goes
wrong you need to see every one of them, and when it goes right you need to know what it cost.

**How it works here.** Everything the harness does goes through `EventLog.emit` into one
append-only file, `events.jsonl`: each model call with its reasoning, tokens and latency; each
tool call with arguments, result, success and duration, preceded by a `tool_start` event so that a
slow call shows while it runs, and with the permission rule that refused it in `denied`; each
compaction, stop, stage and gate; and the error that ended a run early. Nothing is logged anywhere
else, so that file is the complete record. A program that embeds the loop can pass any `EventSink`
instead, and gets the loop's events there.

`agent-harness trace <run>` (`trace.py`) reads it back as a timeline and a cost table:

```
00:00.1  STAGE fix (attempt 1)
00:00.1    fix step 1: model call, 10 in / 5 out, 0ms
00:00.1      write_file(path='test_bug.py', content='# removed') -> ok, 0ms
00:00.1    harness restored the reproducing test: test_bug.py
00:00.1  GATE fix FAIL: You changed files written by the reproduce stage (test_bug.py). The harness...
00:00.1  STAGE fix (attempt 2)
...
agent       model            calls   in tok   cached  out tok  tools  errors  model s  tool s
reproduce   fake:default         4       40        0       20      3       0      0.0     0.0
repro-check fake:default         1       10        0        5      0       0      0.0     0.0
fix         fake:default         4       40        0       20      2       0      0.0     0.0
reviewer    fake:default         1       10        0        5      0       0      0.0     0.0
```

The columns to watch on real runs are tool errors (a tool whose description misleads the model),
input tokens per call (context growth), how much of the input was cached (cached tokens are part of
`in tok` and cost much less; none at all on a long run means something changes the conversation
between steps), and attempts per stage (weak prompts or weak gates).

## 6. Evals

**What they are for.** Every other part of this guide is a knob: a prompt, a limit, a tool
description, the model. Evals are how you learn whether turning one made things better.

**How it works here.** A case (`evals.py`) is a real past bug whose fix is already merged. The
harness starts from the commit before the fix. When it finishes, the tests from the real fix,
which it never saw, are checked out over its work and run. Those tests are the oracle.

Three things make the numbers worth reading:

- **Trials.** Agents are not deterministic. `--trials 5` runs each case five times and reports
  a pass rate.
- **Outcome labels.** Each trial ends as `resolved`, as the stage that gave up, or as
  `gates passed but oracle tests fail`. The last one is the most valuable: the harness's own
  verification approved a wrong answer, which means part 4 has a hole.
- **Comparison.** `agent-harness compare before.json after.json` puts two scorecards side by side and
  marks regressions. Change one thing between them.

The scorecard also carries tokens, model calls and seconds per case, so a change that keeps the
pass rate but doubles the cost shows up too.

**Try it.** The last test in `test_pipelines.py` scripts one honest trial and one that
special-cases the test's inputs. The harness's gates pass both; the oracle fails the second.

## What is deliberately simple

Each of these is a real topic that this code handles in the plainest way that works. They are
good next steps once the six parts above are familiar.

- **Parallel tool calls.** Calls in one step run one after another.
- **Mid-stage resume.** Resume restarts the interrupted stage; it does not restore its conversation.
- **Token counting.** Estimated from the model's own reports instead of a tokenizer.
- **Reviewer calibration.** The reviewer's verdicts are not themselves measured against human labels.
- **Feature evals.** Only bug tickets have a history to replay.
