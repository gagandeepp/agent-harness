from typing import Protocol

from agent_harness import HarnessError
from agent_harness.types import Message, ModelResponse, ToolSpec


class ModelClient(Protocol):
    def complete(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> ModelResponse: ...


def check_effort(spec: str, effort: str) -> None:
    """Refuse an effort for a provider known to take none. An unknown provider is left to `make_client`."""
    provider = spec.partition(":")[0]
    if effort and provider in ("openai", "gemini"):
        raise HarnessError(f"provider {provider!r} takes no effort setting; only 'anthropic' does")


def make_client(spec: str, effort: str = "") -> ModelClient:
    """Build a client from "provider:model", e.g. "openai:<model-id>" or "gemini:<model-id>"."""
    provider, _, model = spec.partition(":")
    if not model:
        raise HarnessError(f"model must be 'provider:model', got {spec!r}")
    check_effort(spec, effort)
    # Each SDK is imported only when its provider is asked for; they are slow to load.
    if provider == "openai":
        from agent_harness.adapters.openai_compat import OpenAICompatClient

        return OpenAICompatClient(model)
    if provider == "anthropic":
        from agent_harness.adapters.anthropic import AnthropicClient

        return AnthropicClient(model, effort=effort)
    if provider == "gemini":
        from agent_harness.adapters.gemini import GeminiClient

        return GeminiClient(model)
    raise HarnessError(
        f"unknown provider {provider!r}; expected 'openai', 'anthropic' or 'gemini'"
    )
