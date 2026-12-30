"""The agent loop (ReAct: reason, act, observe).

One step is one model call. The model's reply carries its reasoning as text and its actions as
tool calls; the harness executes the calls and appends the results as observations; the loop
repeats until the model replies with no tool call. Everything else in this file is what keeps
that loop from running away: a step limit, a token budget, a check for an agent repeating
itself, and compaction when the conversation outgrows the context window.
"""

import time
from dataclasses import dataclass

from agent_harness.context import Context, compact
from agent_harness.events import EventSink
from agent_harness.model import ModelClient
from agent_harness.permissions import PermissionDenied
from agent_harness.tools import ToolError
from agent_harness.types import AgentResult, JsonObject, Message, ToolCall, ToolSpec

STUCK_NUDGE = 2  # identical consecutive steps before the agent is told so
STUCK_STOP = 4  # identical consecutive steps before the loop gives up
NUDGE = (
    "\n\nNote from the harness: you have now made this exact call several times in a row and "
    "got this exact result each time. Repeating it will not change anything. Try a different approach."
)
CUT_OFF = (
    "Note from the harness: your last reply was cut off at the output limit, so it was discarded and none "
    "of its tool calls were run. Do less in one reply, for example by writing a large file in several parts."
)


@dataclass(frozen=True)
class Limits:
    max_steps: int = 40
    max_tokens: int = 2_000_000  # input (cached or not) + output, summed over one agent's whole run
    context_budget: int = 100_000  # input tokens in a single call before compaction
    keep_recent: int = 6  # turns that compaction leaves untouched


def run_agent(
    client: ModelClient,
    system: str,
    task: str,
    tools: list[ToolSpec],
    log: EventSink,
    agent: str,
    model: str,
    limits: Limits = Limits(),
) -> AgentResult:
    """Run one agent on one task in a fresh context. `agent` and `model` only label the events."""
    by_name = {tool.name: tool for tool in tools}
    context = Context(task)
    spent = 0
    previous_step: list[tuple[str, JsonObject, str]] | None = None
    streak = 0

    def emit(kind: str, data: JsonObject) -> None:
        log.emit(kind, {"agent": agent, **data})

    def finish(stop_reason: str, answer: str, steps: int) -> AgentResult:
        emit("agent_end", {"stop_reason": stop_reason, "steps": steps, "tokens": spent})
        return AgentResult(answer, stop_reason, steps)

    for step in range(1, limits.max_steps + 1):
        # Reason and act: one call returns the thought (text) and the actions (tool calls).
        started = time.monotonic()
        response = client.complete(system, context.messages(), tools)
        spent += response.input_tokens + response.output_tokens
        emit("model", {
            "model": model, "step": step, "purpose": "act", "thought": response.message.text,
            "input_tokens": response.input_tokens, "cached_tokens": response.cached_tokens,
            "cache_write_tokens": response.cache_write_tokens,
            "output_tokens": response.output_tokens, "truncated": response.truncated,
            "duration_ms": _elapsed_ms(started),
        })
        calls = response.message.tool_calls
        if response.truncated:
            # Half a reply can look like a finished answer or a whole call, so none of it is used.
            context.add_note(CUT_OFF)
            calls = ()
        else:
            context.add_turn(response.message)
            if not calls:
                return finish("answered", response.message.text, step)

        # Observe: run every action and collect what came back.
        this_step = []
        for call in calls:
            emit("tool_start", {"step": step, "id": call.id, "name": call.name, "args": call.args})
            started = time.monotonic()
            result, ok, denied = _call_tool(by_name, call)
            emit("tool", {
                "step": step, "id": call.id, "name": call.name, "args": call.args, "result": result,
                "ok": ok, "denied": denied, "duration_ms": _elapsed_ms(started),
            })
            this_step.append((call.name, call.args, result))

        streak = streak + 1 if this_step == previous_step else 0
        previous_step = this_step
        if streak >= STUCK_STOP:
            return finish("stuck", "", step)
        for index, call in enumerate(calls):
            result = this_step[index][2]
            if streak >= STUCK_NUDGE and index == len(this_step) - 1:
                result += NUDGE
            context.add_observation(Message("tool", result, tool_call_id=call.id))

        if spent > limits.max_tokens:
            return finish("token_budget", "", step)

        tier, summary_call = compact(
            context, client, response.input_tokens, limits.context_budget, limits.keep_recent
        )
        if summary_call:
            spent += summary_call.input_tokens + summary_call.output_tokens
            emit("model", {
                "model": model, "step": step, "purpose": "compaction", "thought": "",
                "input_tokens": summary_call.input_tokens, "cached_tokens": summary_call.cached_tokens,
                "cache_write_tokens": summary_call.cache_write_tokens,
                "output_tokens": summary_call.output_tokens, "truncated": summary_call.truncated,
                "duration_ms": 0,
            })
        if tier != "none":
            emit("compaction", {"step": step, "tier": tier, "input_tokens": response.input_tokens})

    # None of these stops is an error: the stage's gate decides whether the work is good enough.
    return finish("step_limit", "", limits.max_steps)


def _call_tool(by_name: dict[str, ToolSpec], call: ToolCall) -> tuple[str, bool, str]:
    """Run one tool call. Failures come back as text the model can read and react to.

    Returns the text, whether the call succeeded, and the permission rule that refused it, if one did.
    """
    tool = by_name.get(call.name)
    if tool is None:
        return f"error: unknown tool {call.name}", False, ""
    missing = [name for name in tool.parameters.get("required", []) if name not in call.args]
    if missing:
        return f"error: missing required argument(s): {', '.join(missing)}", False, ""
    try:
        return tool.run(**call.args) or "(empty)", True, ""
    except PermissionDenied as error:
        return f"error: {error}", False, error.rule
    # The model can recover from these: unexpected arguments (TypeError), missing or binary
    # files, and tool-level refusals. Anything else is a harness bug and should crash.
    except (ToolError, TypeError, OSError, UnicodeDecodeError) as error:
        return f"error: {error}", False, ""


def _elapsed_ms(started: float) -> int:
    return round((time.monotonic() - started) * 1000)
