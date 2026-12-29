"""Gemini API adapter, on the official `google-genai` SDK."""

import uuid

from google import genai
from google.genai import types

from agent_harness import HarnessError, require_env
from agent_harness.types import Message, ModelResponse, ToolCall, ToolSpec

TIMEOUT_MS = 600_000
RETRY_ATTEMPTS = 3


def to_contents(messages: list[Message]) -> list[types.Content]:
    out: list[types.Content] = []
    names: dict[str, str] = {}  # tool call id -> function name; Gemini answers by name
    answering = False  # whether the last content is a run of tool results
    for message in messages:
        if message.role == "tool":
            part = types.Part.from_function_response(
                name=names[message.tool_call_id], response={"result": message.text}
            )
            part.function_response.id = message.tool_call_id
            # The API wants every result for one model turn in a single user content.
            if answering:
                out[-1].parts.append(part)
            else:
                out.append(types.Content(role="user", parts=[part]))
            answering = True
            continue
        answering = False
        if message.role == "assistant":
            parts = [types.Part(text=message.text)] if message.text else []
            for call in message.tool_calls:
                names[call.id] = call.name
                parts.append(
                    types.Part(
                        function_call=types.FunctionCall(
                            id=call.id, name=call.name, args=call.args
                        ),
                        # Gemini rejects a replayed call that has lost its signature.
                        thought_signature=call.extra,
                    )
                )
            out.append(types.Content(role="model", parts=parts))
        else:
            out.append(types.Content(role="user", parts=[types.Part(text=message.text)]))
    return out


def to_config(system: str, tools: list[ToolSpec]) -> types.GenerateContentConfig:
    config = types.GenerateContentConfig(
        system_instruction=system,
        # The harness loop runs the tools; the SDK must not.
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    if tools:
        config.tools = [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name=tool.name,
                        description=tool.description,
                        parameters_json_schema=tool.parameters,
                    )
                    for tool in tools
                ]
            )
        ]
    return config


def parse_response(response: types.GenerateContentResponse) -> ModelResponse:
    candidate = response.candidates[0] if response.candidates else None
    truncated = candidate is not None and candidate.finish_reason == types.FinishReason.MAX_TOKENS
    if candidate is None or (candidate.content is None and not truncated):
        reason = candidate.finish_reason if candidate else response.prompt_feedback
        raise HarnessError(f"Gemini returned no content: {reason}")
    text = ""
    calls = []
    for part in (candidate.content.parts if candidate.content else None) or []:
        if part.function_call:
            call = part.function_call
            # Gemini may send no id, and the loop pairs results to calls by id.
            call_id = call.id or f"call-{uuid.uuid4().hex[:12]}"
            calls.append(
                ToolCall(call_id, call.name, dict(call.args or {}), part.thought_signature)
            )
        elif part.text and not part.thought:
            text += part.text
    usage = response.usage_metadata
    return ModelResponse(
        Message("assistant", text, tuple(calls)),
        (usage.prompt_token_count or 0) if usage else 0,
        ((usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)) if usage else 0,
        cached_tokens=(usage.cached_content_token_count or 0) if usage else 0,
        truncated=truncated,
    )


class GeminiClient:
    def __init__(self, model: str) -> None:
        self.model = model
        self.client = genai.Client(
            api_key=require_env("GEMINI_API_KEY"),
            http_options=types.HttpOptions(
                timeout=TIMEOUT_MS,
                retry_options=types.HttpRetryOptions(attempts=RETRY_ATTEMPTS),
            ),
        )

    def complete(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> ModelResponse:
        contents, config = to_contents(messages), to_config(system, tools)
        try:
            response = self.client.models.generate_content(
                model=self.model, contents=contents, config=config
            )
        # Broad because the SDK does not wrap its HTTP library's errors, and that library has changed.
        except Exception as error:
            raise HarnessError(f"the call to gemini:{self.model} failed: {error}") from error
        return parse_response(response)
