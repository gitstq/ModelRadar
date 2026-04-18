"""OpenAI model driver."""

import os
import time
import httpx
from .base import BaseModel, ModelResponse

OPENAI_PRICING = {
    "gpt-4o-mini": (0.15, 0.6),
    "gpt-4o": (2.5, 10.0),
    "gpt-4-turbo": (10.0, 30.0),
    "gpt-4": (30.0, 60.0),
}


class OpenAIModel(BaseModel):
    """OpenAI API model driver."""

    def __init__(self, model_id: str):
        super().__init__(model_id)
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.api_key = os.getenv("OPENAI_API_KEY", "")

    def _get_pricing_tuple(self) -> tuple[float, float]:
        model_name = self.model_id.split("/")[-1]
        # Sort keys by length descending to match longer (more specific) names first
        sorted_keys = sorted(OPENAI_PRICING.keys(), key=len, reverse=True)
        for key in sorted_keys:
            if model_name == key or model_name.startswith(key + "-"):
                return OPENAI_PRICING[key]
        return (2.5, 10.0)  # Default to GPT-4o pricing

    async def chat(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> ModelResponse:
        start = time.perf_counter()
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model_id.split("/")[-1],
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
            )
            resp.raise_for_status()
            data = resp.json()

        latency_ms = (time.perf_counter() - start) * 1000
        usage = data.get("usage", {})
        pt = usage.get("prompt_tokens", 0)
        ct = usage.get("completion_tokens", 0)
        tt = usage.get("total_tokens", pt + ct)
        cost = self.estimate_cost(pt, ct)

        return ModelResponse(
            content=data["choices"][0]["message"]["content"],
            model_id=self.model_id,
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=tt,
            cost_usd=cost,
            latency_ms=latency_ms,
            raw_response=data,
        )

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        inp, out = self._get_pricing_tuple()
        return (prompt_tokens * inp + completion_tokens * out) / 1_000_000

    def get_pricing(self) -> dict[str, float]:
        inp, out = self._get_pricing_tuple()
        return {"input_per_1m": inp, "output_per_1m": out}
