"""Context management: keeping a long agent conversation inside the model's window.

Every model call resends the whole conversation, so its size grows with every step, and most of
that growth is tool output that stops mattering a few steps later. When a call's input passes
the budget, `compact` shrinks the conversation in two tiers, cheapest first:

1. Clear old observations. Tool results outside the most recent turns are replaced by a
   placeholder. The record of what the agent did (its reasoning and its calls) stays, so it
   knows what it already tried and can call a tool again if it needs the output back.
2. Summarise. If that is not enough, a model call condenses everything but the most recent
   turns into a summary that is attached to the task.

The task itself is never dropped, and a cut never falls between a tool call and its result.
"""

import json
from dataclasses import replace

from agent_harness.model import ModelClient
from agent_harness.types import Message, ModelResponse

CLEARED = "[output cleared to save context; call the tool again if you need it]"
TARGET = 0.7  # compact down to this fraction of the budget, or the next step triggers it again

SUMMARY_SYSTEM = (
    "You compress the work log of a coding agent so that it can continue with less context. "
    "Write for the agent itself. Keep: what it has established about the task, each file it "
    "changed and why, commands it ran and how they came out, approaches that failed, and what "
    "is left to do. Leave out anything it would not need in order to continue. Reply with the "
    "summary only."
)


class Context:
    """What the agent sees: its task, a summary of compacted work, and the turns since.

    A turn is one assistant message followed by the results of the tool calls it made, or a note
    from the harness.
    """

    def __init__(self, task: str) -> None:
        self.task = task
        self.summary = ""
        self.turns: list[list[Message]] = []

    def messages(self) -> list[Message]:
        head = self.task
        if self.summary:
            head += (
                "\n\n# Your progress so far\n\nEarlier turns were removed to save context. "
                f"This is your own summary of them:\n\n{self.summary}"
            )
        return [Message("user", head), *(message for turn in self.turns for message in turn)]

    def add_turn(self, assistant: Message) -> None:
        self.turns.append([assistant])

    def add_note(self, text: str) -> None:
        self.turns.append([Message("user", text)])

    def add_observation(self, result: Message) -> None:
        self.turns[-1].append(result)


def compact(
    context: Context, client: ModelClient, input_tokens: int, budget: int, keep_recent: int
) -> tuple[str, ModelResponse | None]:
    """Shrink `context` if the last call's `input_tokens` passed `budget`.

    Returns the tier that ran ("none", "cleared" or "summarised") and the summary call, if one
    was made, so the caller can count its tokens.

    Both tiers change earlier messages, and a model's thinking is only valid after the exact
    messages that led to it, so they also drop what the adapter recorded with each turn.
    """
    old = context.turns[:-keep_recent]
    if input_tokens <= budget or not old:
        return "none", None
    recent = [[replace(message, extra=None) for message in turn] for turn in context.turns[-keep_recent:]]
    # There is no tokenizer here, so calibrate one from the call just made: the model reported
    # how many tokens this exact conversation cost.
    tokens_per_char = input_tokens / _size(context.messages())

    cleared = [
        [replace(message, text=CLEARED) if message.role == "tool" else replace(message, extra=None) for message in turn]
        for turn in old
    ]
    head = context.messages()[:1]
    if _size(head + _flatten(cleared + recent)) * tokens_per_char <= budget * TARGET:
        context.turns = cleared + recent
        return "cleared", None

    # Summarise from the original turns, not the cleared ones: the summary needs the outputs.
    log = "\n\n".join(_render(message) for message in _flatten(old))
    earlier = f"# Summary of still earlier work\n\n{context.summary}\n\n" if context.summary else ""
    response = client.complete(
        SUMMARY_SYSTEM,
        [Message("user", f"# The task\n\n{context.task}\n\n{earlier}# Work log to compress\n\n{log}")],
        [],
    )
    if response.truncated or not response.message.text:  # half a summary would lose the rest of the work
        context.turns = cleared + recent
        return "cleared", response
    context.summary = response.message.text
    context.turns = recent
    return "summarised", response


def _flatten(turns: list[list[Message]]) -> list[Message]:
    return [message for turn in turns for message in turn]


def _size(messages: list[Message]) -> int:
    return sum(
        len(message.text) + sum(len(json.dumps(call.args)) for call in message.tool_calls)
        for message in messages
    ) or 1


def _render(message: Message) -> str:
    if message.role == "tool":
        return f"RESULT: {message.text[:1500]}"
    if message.role == "user":
        return f"HARNESS: {message.text}"
    calls = "\n".join(f"CALL: {call.name} {json.dumps(call.args)[:500]}" for call in message.tool_calls)
    return f"AGENT: {message.text}\n{calls}".strip()
