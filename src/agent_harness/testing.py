"""A scripted fake model for tests. Embedders use it to drive the harness without a real model, network or key."""

from agent_harness.types import Message, ModelResponse, ToolCall


class ScriptedClient:
    """Stands in for the LLM: replays a fixed list of assistant turns and records what it was sent."""

    def __init__(self, turns: list[Message | ModelResponse | Exception], input_tokens: int = 10) -> None:
        self.turns = iter(turns)
        self.input_tokens = input_tokens
        self.seen: list[tuple[str, list[str]]] = []  # (system prompt, tool names) per call
        self.sent: list[list[Message]] = []  # the conversation per call

    def complete(self, system, messages, tools) -> ModelResponse:
        self.seen.append((system, [tool.name for tool in tools]))
        self.sent.append(list(messages))
        turn = next(self.turns)
        if isinstance(turn, Exception):  # a scripted outage
            raise turn
        if isinstance(turn, ModelResponse):
            return turn
        return ModelResponse(turn, input_tokens=self.input_tokens, output_tokens=5)


def call(name: str, /, **args: str) -> Message:
    return Message("assistant", tool_calls=(ToolCall(f"call-{name}", name, args),))


def say(text: str) -> Message:
    return Message("assistant", text)
