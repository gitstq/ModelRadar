"""Anthropic Claude model driver."""

import os
import time
import httpx
from .base import BaseModel, ModelResponse

ANTHROPIC_PRICING = {
    "claude-3-5-sonnet": (3.0, 15.0),
    "claude-3-5-haiku": (0.8, 4.0),
    "claude-3-opus": (15.0, 75.0),
    "claude-3-sonnet": (3.0, 15.0),
}


class AnthropicModel(BaseModel):
    """Anthropic Claude API model driver."""

    def __init__(self, model_id: str):
        super().__init__(model_id)
        self.api_key = os.getenv("ANTHROPIC_API_KEY", "")

    def _get_pricing_tuple(self) -> tuple[float, float]:
        model_name = self.model_id.split("/")[-1]
        for key, prices in ANTHROPIC_PRICING.items():
            if key in model_name:
                return prices
        return (3.0, 15.0)

    def _convert_messages(self, messages: list[dict]) -> str:
        """Convert chat messages to Anthropic message format."""
        system = ""
        converted = []
        for msg in messages:
            if msg.get("role") == "system":
                system = msg.get("content", "")
            else:
                converted.append(msg)
        return system, converted

    async def chat(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> ModelResponse:
        system_prompt, chat_msgs = self._convert_messages(messages)
        start = time.perf_counter()
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        body: dict[str, object] = {
            "model": self.model_id.split("/")[-1],
            "messages": chat_msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if system_prompt:
            body["system"] = system_prompt

        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers=headers,
                json=body,
            )
            resp.raise_for_status()
            data = resp.json()

        latency_ms = (time.perf_counter() - start) * 1000
        pt = data.get("usage", {}).get("input_tokens", 0)
        ct = data.get("usage", {}).get("output_tokens", 0)
        cost = self.estimate_cost(pt, ct)

        return ModelResponse(
            content=data["content"][0]["text"],
            model_id=self.model_id,
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=pt + ct,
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
