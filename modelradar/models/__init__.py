"""Model drivers for various AI providers."""

from .base import BaseModel, ModelResponse
from .openai_model import OpenAIModel
from .anthropic_model import AnthropicModel
from .deepseek_model import DeepSeekModel
from .gemini_model import GeminiModel

MODEL_REGISTRY = {
    "openai/gpt-4o": OpenAIModel,
    "openai/gpt-4o-mini": OpenAIModel,
    "openai/gpt-4-turbo": OpenAIModel,
    "anthropic/claude-3-5-sonnet": AnthropicModel,
    "anthropic/claude-3-5-haiku": AnthropicModel,
    "deepseek/deepseek-chat": DeepSeekModel,
    "gemini/gemini-2.0-flash": GeminiModel,
}


def get_model(model_id: str) -> BaseModel:
    """Resolve model ID to model instance."""
    provider, model_name = model_id.split("/", 1)
    for key, cls in MODEL_REGISTRY.items():
        p, m = key.split("/", 1)
        if p == provider and model_name.startswith(m.split("-")[0]):
            return cls(model_id)
    # Default fallback
    if provider == "openai":
        return OpenAIModel(model_id)
    elif provider == "anthropic":
        return AnthropicModel(model_id)
    elif provider == "deepseek":
        return DeepSeekModel(model_id)
    elif provider == "gemini":
        return GeminiModel(model_id)
    raise ValueError(f"Unknown model provider: {provider}")
