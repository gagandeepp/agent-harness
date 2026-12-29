"""Chat Completions adapter, on the official `openai` SDK. Works with any endpoint that speaks
that API: OpenAI, Azure OpenAI's v1 endpoint, Ollama, vLLM. Point OPENAI_BASE_URL at it."""

import json
import os

from openai import OpenAI, OpenAIError

from agent_harness import HarnessError
from agent_harness.types import JsonObject, Message, ModelResponse, ToolCall, ToolSpec

TIMEOUT_SECONDS = 600
NO_KEY = "no-key"


def to_payload(
    model: str, system: str, messages: list[Message], tools: list[ToolSpec]
) -> JsonObject:
    out: list[JsonObject] = [{"role": "system", "content": system}]
    for message in messages:
        if message.role == "tool":
            out.append(
                {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.text}
            )
        elif message.role == "assistant":
            entry: JsonObject = {"role": "assistant", "content": message.text or None}
            if message.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": json.dumps(call.args)},
                    }
                    for call in message.tool_calls
                ]
            out.append(entry)
        else:
            out.append({"role": "user", "content": message.text})
    payload: JsonObject = {"model": model, "messages": out}
    if tools:  # the API rejects an empty list
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]
    return payload


def parse_response(data: JsonObject) -> ModelResponse:
    choice = data["choices"][0]
    message = choice["message"]
    truncated = choice.get("finish_reason") == "length"
    calls = []
    # The arguments of a call that was cut off are usually not valid JSON.
    for call in [] if truncated else message.get("tool_calls") or []:
        raw = call["function"]["arguments"]
        try:
            args = json.loads(raw)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"model returned non-JSON tool arguments: {raw!r}") from error
        calls.append(ToolCall(call["id"], call["function"]["name"], args))
    usage = data["usage"]
    return ModelResponse(
        Message("assistant", message.get("content") or "", tuple(calls)),
        usage["prompt_tokens"],
        usage["completion_tokens"],
        cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
        truncated=truncated,
    )


class OpenAICompatClient:
    def __init__(self, model: str) -> None:
        self.model = model
        self.client = OpenAI(
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            # Local servers such as Ollama take no key, but the SDK will not start without one.
            api_key=os.environ.get("OPENAI_API_KEY") or NO_KEY,
            timeout=TIMEOUT_SECONDS,
        )

    def complete(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> ModelResponse:
        payload = to_payload(self.model, system, messages, tools)
        try:
            response = self.client.chat.completions.create(**payload)
        except OpenAIError as error:
            raise HarnessError(f"the call to openai:{self.model} failed: {error}") from error
        return parse_response(response.model_dump())
