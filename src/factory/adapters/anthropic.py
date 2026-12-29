"""Anthropic Messages API adapter, on the official `anthropic` SDK."""

from anthropic import Anthropic, AnthropicError

from factory import FactoryError, require_env
from factory.types import JsonObject, Message, ModelResponse, ToolCall, ToolSpec

MAX_OUTPUT_TOKENS = 8192
TIMEOUT_SECONDS = 600


def to_payload(
    model: str, system: str, messages: list[Message], tools: list[ToolSpec]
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
            content: list[JsonObject] = []
            if message.text:
                content.append({"type": "text", "text": message.text})
            for call in message.tool_calls:
                content.append(
                    {"type": "tool_use", "id": call.id, "name": call.name, "input": call.args}
                )
            out.append({"role": "assistant", "content": content})
        else:
            out.append({"role": "user", "content": message.text})
    payload: JsonObject = {
        "model": model,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "system": system,
        "messages": out,
    }
    if tools:
        payload["tools"] = [
            {"name": tool.name, "description": tool.description, "input_schema": tool.parameters}
            for tool in tools
        ]
    return payload


def parse_response(data: JsonObject) -> ModelResponse:
    text = ""
    calls = []
    for block in data["content"]:
        if block["type"] == "text":
            text += block["text"]
        elif block["type"] == "tool_use":
            calls.append(ToolCall(block["id"], block["name"], block["input"]))
    usage = data["usage"]
    return ModelResponse(
        Message("assistant", text, tuple(calls)), usage["input_tokens"], usage["output_tokens"]
    )


class AnthropicClient:
    def __init__(self, model: str) -> None:
        self.model = model
        self.client = Anthropic(api_key=require_env("ANTHROPIC_API_KEY"), timeout=TIMEOUT_SECONDS)

    def complete(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> ModelResponse:
        payload = to_payload(self.model, system, messages, tools)
        try:
            response = self.client.messages.create(**payload)
        except AnthropicError as error:
            raise FactoryError(f"the call to anthropic:{self.model} failed: {error}") from error
        return parse_response(response.model_dump())
