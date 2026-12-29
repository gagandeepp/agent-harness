"""Anthropic Messages API adapter, on the official `anthropic` SDK."""

from anthropic import Anthropic
from anthropic.types import Message as Reply

from agent_harness import HarnessError, require_env
from agent_harness.types import JsonObject, Message, ModelResponse, ToolCall, ToolSpec

MAX_OUTPUT_TOKENS = 64_000  # the model's thinking counts towards this as well as its reply
TIMEOUT_SECONDS = 600
STREAM_ATTEMPTS = 3
CUT_OFF = ("max_tokens", "model_context_window_exceeded")


def to_payload(
    model: str, system: str, messages: list[Message], tools: list[ToolSpec], effort: str = ""
) -> JsonObject:
    out: list[JsonObject] = []
    for message in messages:
        if message.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": message.tool_call_id,
                "content": message.text,
            }
            # The API wants every result for one assistant turn in a single user message.
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        elif message.role == "assistant":
            out.append({"role": "assistant", "content": message.extra or _content(message)})
        else:
            out.append({"role": "user", "content": message.text})
    payload: JsonObject = {
        "model": model,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "system": system,
        "messages": out,
    }
    if effort:
        payload["output_config"] = {"effort": effort}
    if tools:
        payload["tools"] = [
            {"name": tool.name, "description": tool.description, "input_schema": tool.parameters}
            for tool in tools
        ]
        # Each step resends the conversation so far, so have it cached. A call without tools is not
        # one of a series, and writing a cache that nothing reads costs extra.
        payload["cache_control"] = {"type": "ephemeral"}
    return payload


def _content(message: Message) -> list[JsonObject]:
    text = [{"type": "text", "text": message.text}] if message.text else []
    return text + [
        {"type": "tool_use", "id": call.id, "name": call.name, "input": call.args}
        for call in message.tool_calls
    ]


def parse_response(reply: Reply) -> ModelResponse:
    text = "".join(block.text for block in reply.content if block.type == "text")
    calls = tuple(
        ToolCall(block.id, block.name, block.input) for block in reply.content if block.type == "tool_use"
    )
    usage = reply.usage
    cached = usage.cache_read_input_tokens or 0
    written = usage.cache_creation_input_tokens or 0
    return ModelResponse(
        # The content goes back as it came: the API wants the thinking in it unchanged.
        Message("assistant", text, calls, extra=reply.content),
        # The API's own input_tokens leaves out what was read from or written to the cache.
        input_tokens=usage.input_tokens + written + cached,
        output_tokens=usage.output_tokens,
        cached_tokens=cached,
        cache_write_tokens=written,
        truncated=reply.stop_reason in CUT_OFF,
    )


class AnthropicClient:
    def __init__(self, model: str, api_key: str | None = None, effort: str = "") -> None:
        self.model = model
        self.effort = effort
        if api_key is None:
            api_key = require_env("ANTHROPIC_API_KEY")
        self.client = Anthropic(api_key=api_key, timeout=TIMEOUT_SECONDS)

    def complete(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> ModelResponse:
        try:
            reply = self._stream(to_payload(self.model, system, messages, tools, self.effort))
        # Broad because errors while a reply streams in come from the SDK's HTTP library, unwrapped.
        except Exception as error:
            raise HarnessError(f"the call to anthropic:{self.model} failed: {error}") from error
        if reply.stop_reason == "refusal":
            why = reply.stop_details
            detail = f" ({why.category}): {why.explanation}" if why else ""
            raise HarnessError(f"anthropic:{self.model} declined the request{detail}")
        return parse_response(reply)

    def _stream(self, payload: JsonObject) -> Reply:
        """Send one request. The reply is streamed because the SDK refuses to ask for long ones otherwise."""
        for attempt in range(1, STREAM_ATTEMPTS + 1):
            with self.client.messages.stream(**payload) as stream:  # the SDK retries failures up to here
                try:
                    reply = stream.get_final_message()
                    if reply.stop_reason is None:
                        raise ConnectionError("the reply ended before it was complete")
                    return reply
                except Exception:
                    if attempt == STREAM_ATTEMPTS:
                        raise
