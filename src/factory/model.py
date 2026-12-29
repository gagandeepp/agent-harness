from typing import Protocol

from factory import FactoryError
from factory.types import Message, ModelResponse, ToolSpec


class ModelClient(Protocol):
    def complete(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> ModelResponse: ...


def make_client(spec: str) -> ModelClient:
    """Build a client from "provider:model", e.g. "openai:<model-id>" or "gemini:<model-id>"."""
    provider, _, model = spec.partition(":")
    if not model:
        raise FactoryError(f"model must be 'provider:model', got {spec!r}")
    # Each SDK is imported only when its provider is asked for; they are slow to load.
    if provider == "openai":
        from factory.adapters.openai_compat import OpenAICompatClient

        return OpenAICompatClient(model)
    if provider == "anthropic":
        from factory.adapters.anthropic import AnthropicClient

        return AnthropicClient(model)
    if provider == "gemini":
        from factory.adapters.gemini import GeminiClient

        return GeminiClient(model)
    raise FactoryError(
        f"unknown provider {provider!r}; expected 'openai', 'anthropic' or 'gemini'"
    )
