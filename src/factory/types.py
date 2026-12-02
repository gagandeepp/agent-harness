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


@dataclass(frozen=True)
class ModelResponse:
    message: Message
    input_tokens: int
    output_tokens: int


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
