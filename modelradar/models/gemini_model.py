"""Google Gemini model driver."""

import os
import time
import httpx
from .base import BaseModel, ModelResponse


class GeminiModel(BaseModel):
    """Google Gemini API model driver."""

    PRICING_INPUT = 0.0  # Free tier for Gemini 2.0 Flash
    PRICING_OUTPUT = 0.0

    def __init__(self, model_id: str):
        super().__init__(model_id)
        self.api_key = os.getenv("GOOGLE_API_KEY", "")

    async def chat(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> ModelResponse:
        model_name = self.model_id.split("/")[-1]
        start = time.perf_counter()

        # Convert messages to Gemini format
        contents = []
        for msg in messages:
            if msg.get("role") == "user":
                contents.append({"role": "user", "parts": [{"text": msg.get("content", "")}]})
            elif msg.get("role") == "assistant":
                contents.append({"role": "model", "parts": [{"text": msg.get("content", "")}]})

        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent",
                params={"key": self.api_key},
                json={
                    "contents": contents,
                    "generationConfig": {
                        "temperature": temperature,
                        "maxOutputTokens": max_tokens,
                    },
                },
            )
            resp.raise_for_status()
            data = resp.json()

        latency_ms = (time.perf_counter() - start) * 1000
        content = data["candidates"][0]["content"]["parts"][0]["text"]
        usage = data.get("usageMetadata", {})
        pt = usage.get("promptTokenCount", 0)
        ct = usage.get("candidatesTokenCount", 0)

        return ModelResponse(
            content=content,
            model_id=self.model_id,
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=pt + ct,
            cost_usd=0.0,
            latency_ms=latency_ms,
            raw_response=data,
        )

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return 0.0  # Gemini 2.0 Flash is free

    def get_pricing(self) -> dict[str, float]:
        return {"input_per_1m": self.PRICING_INPUT, "output_per_1m": self.PRICING_OUTPUT}
