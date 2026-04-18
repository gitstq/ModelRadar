"""LLM-based judge evaluator - uses another model to score responses."""

from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modelradar.models.base import ModelResponse


@dataclass
class JudgeScore:
    """Score from LLM judge."""

    score: float  # 0-10
    reasoning: str
    aspect_scores: dict[str, float]


class LLMJudge:
    """Use an LLM (e.g. GPT-4o) to judge another model's response quality."""

    DEFAULT_JUDGE_MODEL = "openai/gpt-4o"

    def __init__(self, judge_model_id: str | None = None):
        self.judge_model_id = judge_model_id or self.DEFAULT_JUDGE_MODEL

    async def evaluate(
        self,
        task_prompt: str,
        reference_answer: str | None,
        model_response: ModelResponse,
        aspect: str = "general",
    ) -> JudgeScore:
        """Judge a model response using the configured judge model."""
        from modelradar.models import get_model

        judge_model = get_model(self.judge_model_id)

        judge_prompt = self._build_judge_prompt(
            task_prompt, reference_answer, model_response.content, aspect
        )

        result = await judge_model.chat(
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert AI evaluator. Score the response objectively from 0-10. Return JSON: {\"score\": X.X, \"reasoning\": \"...\", \"aspect_scores\": {\"accuracy\": X.X, \"relevance\": X.X, \"clarity\": X.X}}",
                },
                {"role": "user", "content": judge_prompt},
            ],
            temperature=0.3,
            max_tokens=512,
        )

        return self._parse_judge_response(result.content)

    def _build_judge_prompt(
        self,
        task_prompt: str,
        reference_answer: str | None,
        model_response: str,
        aspect: str,
    ) -> str:
        ref_section = f"\n\nReference Answer:\n{reference_answer}" if reference_answer else ""
        return f"""Task: {task_prompt}{ref_section}

Model Response to Evaluate:
{model_response}

Evaluate the response on aspect: {aspect}

Consider: accuracy, relevance, completeness, and clarity.
"""

    def _parse_judge_response(self, content: str) -> JudgeScore:
        """Parse JSON from judge response."""
        import json, re

        # Try to extract JSON from the content
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
                return JudgeScore(
                    score=float(data.get("score", 0)),
                    reasoning=data.get("reasoning", ""),
                    aspect_scores=data.get("aspect_scores", {}),
                )
            except (json.JSONDecodeError, ValueError):
                pass

        # Fallback: extract score from text
        import re

        score_match = re.search(r"score[:\s]+(\d+\.?\d*)", content, re.IGNORECASE)
        score = float(score_match.group(1)) if score_match else 5.0
        return JudgeScore(score=score, reasoning=content[:200], aspect_scores={})
