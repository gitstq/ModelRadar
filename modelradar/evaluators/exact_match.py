"""Exact match and pattern-based evaluator."""

from __future__ import annotations
from dataclasses import dataclass
import re

from modelradar.models.base import ModelResponse


@dataclass
class ExactMatchScore:
    """Exact match evaluation result."""

    passed: bool
    score: float  # 0.0 - 1.0
    details: str


class ExactMatch:
    """Simple exact match or pattern-based evaluator for code outputs."""

    def evaluate(
        self,
        model_response: ModelResponse,
        expected_pattern: str | None = None,
        forbidden_pattern: str | None = None,
        contains_keywords: list[str] | None = None,
    ) -> ExactMatchScore:
        """Evaluate response against expected/forbidden patterns."""
        content = model_response.content
        passed = True
        score = 1.0
        details = []

        if expected_pattern:
            if re.search(expected_pattern, content):
                details.append(f"✓ Found expected pattern: {expected_pattern}")
            else:
                passed = False
                score -= 0.5
                details.append(f"✗ Missing expected pattern: {expected_pattern}")

        if forbidden_pattern:
            matches = re.findall(forbidden_pattern, content)
            if matches:
                passed = False
                score -= 0.3 * len(matches)
                details.append(f"✗ Found forbidden pattern: {forbidden_pattern}")

        if contains_keywords:
            found = [kw for kw in contains_keywords if kw.lower() in content.lower()]
            missing = [kw for kw in contains_keywords if kw.lower() not in content.lower()]
            if missing:
                score -= 0.1 * len(missing)
                details.append(f"⊘ Missing keywords: {missing}")
            if found:
                details.append(f"✓ Found keywords: {found}")

        return ExactMatchScore(
            passed=passed,
            score=max(0.0, score),
            details="; ".join(details),
        )
