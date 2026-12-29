"""The vendor-neutral conversation format. Adapters translate to and from it; nothing else does."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

JsonObject = dict[str, object]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    args: JsonObject
    # Opaque to everything but the adapter that produced the call, which gets it back on replay.
    extra: object = None


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant", "tool"]
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str = ""  # set when role == "tool"
    # The adapter's own record of an assistant turn, such as the model's thinking, which it gets back
    # on replay. It holds only while everything before it is unchanged, so compaction drops it.
    extra: object = None


@dataclass(frozen=True)
class ModelResponse:
    message: Message
    input_tokens: int  # the whole prompt, including what came from a cache
    output_tokens: int
    cached_tokens: int = 0  # the part of input_tokens that was read from a cache, at a lower price
    cache_write_tokens: int = 0  # the part of input_tokens that was written to a cache, at a higher price
    truncated: bool = False  # the reply hit an output limit, so it is no answer and its calls may be incomplete


@dataclass(frozen=True)
class AgentResult:
    answer: str  # the final text; empty unless stop_reason is "answered"
    stop_reason: Literal["answered", "step_limit", "token_budget", "stuck"]
    steps: int


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: JsonObject  # JSON schema
    run: Callable[..., str]
