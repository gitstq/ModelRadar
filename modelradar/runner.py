"""Benchmark runner engine."""

from __future__ import annotations
import uuid
import asyncio
from typing import TYPE_CHECKING

from modelradar.config import Config, Task
from modelradar.models import get_model
from modelradar.storage import Storage, BenchmarkResult
from modelradar.evaluators import LLMJudge, ExactMatch

if TYPE_CHECKING:
    from modelradar.models.base import ModelResponse


class Runner:
    """Benchmark execution engine."""

    def __init__(self, config: Config):
        self.config = config
        self.storage = Storage(config.output)
        self.run_id = str(uuid.uuid4())[:8]

    async def run(self) -> list[BenchmarkResult]:
        """Run benchmark across all models and tasks."""
        print(f"Starting ModelRadar benchmark run [{self.run_id}]")
        print(f"Models: {', '.join(self.config.models)}")
        print(f"Tasks: {len(self.config.tasks)}")
        print("-" * 60)

        all_results: list[BenchmarkResult] = []
        total_cost = 0.0

        for task in self.config.tasks:
            print(f"\n▶ Task: {task.name}")
            for model_id in self.config.models:
                if (
                    self.config.cost_limit
                    and total_cost >= self.config.cost_limit
                ):
                    print(f"  ⏹ Cost limit reached (${total_cost:.4f}), skipping {model_id}")
                    continue

                try:
                    result = await self._run_single(model_id, task)
                    self.storage.save_result(result)
                    all_results.append(result)
                    total_cost += result.cost_usd
                    score_str = (
                        f"✓ Score: {result.score:.2f} | "
                        f"Cost: ${result.cost_usd:.4f} | "
                        f"Latency: {result.latency_ms:.0f}ms | "
                        f"Tokens: {result.total_tokens}"
                    )
                    print(f"  ✅ {model_id} → {score_str}")
                except Exception as e:
                    print(f"  ❌ {model_id} → ERROR: {e}")

        return all_results

    async def _run_single(
        self, model_id: str, task: Task
    ) -> BenchmarkResult:
        """Run a single model + task evaluation."""
        model = get_model(model_id)

        # Execute model
        messages = [{"role": "user", "content": task.prompt}]
        response: ModelResponse = await model.chat(
            messages=messages,
            temperature=task.temperature,
            max_tokens=task.max_tokens,
        )

        # Evaluate
        score, details = await self._evaluate(task, response)

        return BenchmarkResult(
            id=None,
            run_id=self.run_id,
            model_id=model_id,
            task_name=task.name,
            task_prompt=task.prompt,
            response_content=response.content,
            score=score,
            latency_ms=response.latency_ms,
            cost_usd=response.cost_usd,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            total_tokens=response.total_tokens,
            evaluator_type=task.evaluator,
            evaluator_details=details,
            created_at="",
        )

    async def _evaluate(
        self, task: Task, response: "ModelResponse"
    ) -> tuple[float, str]:
        """Evaluate a model response."""
        if task.evaluator == "llm_judge":
            judge = LLMJudge(self.config.judge_model)
            js = await judge.evaluate(
                task.prompt,
                task.reference_answer,
                response,
            )
            return js.score, js.reasoning

        # exact_match
        evaluator = ExactMatch()
        ems = evaluator.evaluate(
            response,
            expected_pattern=task.expected_pattern,
            forbidden_pattern=task.forbidden_pattern,
            contains_keywords=task.contains_keywords,
        )
        return ems.score * 10, ems.details  # Normalize to 0-10
