"""Tests for storage."""

import pytest
import tempfile
import os
from pathlib import Path

from modelradar.storage import Storage, BenchmarkResult


@pytest.fixture
def db_path(tmp_path):
    """Provide a db path in pytest tmp_path (auto-cleaned)."""
    return str(tmp_path / "test.db")


class TestStorage:
    def test_storage_init_creates_db(self, db_path):
        storage = Storage(db_path)
        assert Path(db_path).exists()
        storage.close()

    def test_save_and_retrieve_result(self, db_path):
        storage = Storage(db_path)

        result = BenchmarkResult(
            id=None,
            run_id="test123",
            model_id="openai/gpt-4o",
            task_name="test_task",
            task_prompt="Say hello",
            response_content="Hello!",
            score=8.5,
            latency_ms=500.0,
            cost_usd=0.001,
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            evaluator_type="exact_match",
            evaluator_details="matched",
            created_at="",
        )

        storage.save_result(result)

        results = storage.get_results_by_run("test123")
        assert len(results) == 1
        assert results[0].model_id == "openai/gpt-4o"
        assert results[0].score == 8.5

    def test_get_history(self, db_path):
        storage = Storage(db_path)

        for i in range(3):
            result = BenchmarkResult(
                id=None,
                run_id=f"run_{i}",
                model_id="openai/gpt-4o",
                task_name="task1",
                task_prompt="prompt",
                response_content="response",
                score=7.0 + i,
                latency_ms=100.0,
                cost_usd=0.001,
                prompt_tokens=10,
                completion_tokens=10,
                total_tokens=20,
                evaluator_type="exact_match",
                evaluator_details="ok",
                created_at="",
            )
            storage.save_result(result)

        history = storage.get_history(limit=10)
        assert len(history) >= 3

    def test_get_history_by_model(self, db_path):
        storage = Storage(db_path)

        result1 = BenchmarkResult(
            id=None, run_id="r1", model_id="openai/gpt-4o",
            task_name="t1", task_prompt="p", response_content="c",
            score=8.0, latency_ms=100, cost_usd=0.001,
            prompt_tokens=10, completion_tokens=10, total_tokens=20,
            evaluator_type="exact_match", evaluator_details="", created_at="",
        )
        result2 = BenchmarkResult(
            id=None, run_id="r2", model_id="anthropic/claude-3-5-sonnet",
            task_name="t1", task_prompt="p", response_content="c",
            score=9.0, latency_ms=100, cost_usd=0.002,
            prompt_tokens=10, completion_tokens=10, total_tokens=20,
            evaluator_type="exact_match", evaluator_details="", created_at="",
        )
        storage.save_result(result1)
        storage.save_result(result2)

        gpt_history = storage.get_history(model_id="openai/gpt-4o", limit=10)
        assert all(r["model_id"] == "openai/gpt-4o" for r in gpt_history)
