"""Base model interface."""

from __future__ import annotations
from dataclasses import dataclass
from abc import ABC, abstractmethod
from typing import Optional


@dataclass
class ModelResponse:
    """Standardized model response."""

    content: str
    model_id: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    latency_ms: float
    raw_response: Optional[object] = None


class BaseModel(ABC):
    """Abstract base class for all model providers."""

    def __init__(self, model_id: str):
        self.model_id = model_id

    @abstractmethod
    async def chat(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> ModelResponse:
        """Send a chat request and return standardized response."""
        pass

    @abstractmethod
    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Estimate cost in USD for given token counts."""
        pass

    def get_pricing(self) -> dict[str, float]:
        """Return pricing info: {input_cost_per_1m, output_cost_per_1m}."""
        return {"input_per_1m": 0.0, "output_per_1m": 0.0}
