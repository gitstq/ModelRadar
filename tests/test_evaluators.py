"""Tests for evaluators."""

import pytest
from modelradar.evaluators.exact_match import ExactMatch, ExactMatchScore
from modelradar.models.base import ModelResponse


class TestExactMatchEvaluator:
    def test_pattern_found(self):
        resp = ModelResponse(
            content="def is_palindrome(s: str) -> bool:\n    return s == s[::-1]",
            model_id="test",
            prompt_tokens=10,
            completion_tokens=50,
            total_tokens=60,
            cost_usd=0.0001,
            latency_ms=200,
        )
        evaluator = ExactMatch()
        result = evaluator.evaluate(
            resp,
            expected_pattern=r"def\s+is_palindrome",
            contains_keywords=["def", "return"],
        )
        assert result.passed is True
        assert result.score == 1.0

    def test_pattern_missing(self):
        resp = ModelResponse(
            content="This is not code.",
            model_id="test",
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0001,
            latency_ms=100,
        )
        evaluator = ExactMatch()
        result = evaluator.evaluate(
            resp,
            expected_pattern=r"def\s+is_palindrome",
            contains_keywords=["def", "return"],
        )
        assert result.passed is False
        assert result.score < 1.0

    def test_forbidden_pattern(self):
        resp = ModelResponse(
            content="import pdb; pdb.set_trace()",
            model_id="test",
            prompt_tokens=10,
            completion_tokens=10,
            total_tokens=20,
            cost_usd=0.0001,
            latency_ms=100,
        )
        evaluator = ExactMatch()
        result = evaluator.evaluate(
            resp,
            forbidden_pattern=r"pdb\.set_trace",
        )
        assert result.passed is False
        assert "forbidden" in result.details.lower()

    def test_all_keywords_found(self):
        resp = ModelResponse(
            content="SELECT name, salary FROM employees ORDER BY salary DESC LIMIT 3",
            model_id="test",
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
            cost_usd=0.0001,
            latency_ms=100,
        )
        evaluator = ExactMatch()
        result = evaluator.evaluate(
            resp,
            contains_keywords=["SELECT", "GROUP BY", "LIMIT"],
        )
        assert "Missing keywords" in result.details
        assert result.score < 1.0

    def test_empty_response(self):
        resp = ModelResponse(
            content="",
            model_id="test",
            prompt_tokens=10,
            completion_tokens=0,
            total_tokens=10,
            cost_usd=0.0,
            latency_ms=50,
        )
        evaluator = ExactMatch()
        result = evaluator.evaluate(resp, contains_keywords=["foo"])
        assert result.score == 0.9  # 0.1 penalty for missing keyword
