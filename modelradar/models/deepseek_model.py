"""DeepSeek model driver."""

import os
import time
import httpx
from .base import BaseModel, ModelResponse


class DeepSeekModel(BaseModel):
    """DeepSeek API model driver."""

    PRICING_INPUT = 0.27  # $0.27 / 1M input
    PRICING_OUTPUT = 2.19  # $2.19 / 1M output

    def __init__(self, model_id: str):
        super().__init__(model_id)
        self.api_key = os.getenv("DEEPSEEK_API_KEY", "")

    async def chat(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> ModelResponse:
        start = time.perf_counter()
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                "https://api.deepseek.com/chat/completions",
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
        return (
            prompt_tokens * self.PRICING_INPUT + completion_tokens * self.PRICING_OUTPUT
        ) / 1_000_000

    def get_pricing(self) -> dict[str, float]:
        return {"input_per_1m": self.PRICING_INPUT, "output_per_1m": self.PRICING_OUTPUT}
