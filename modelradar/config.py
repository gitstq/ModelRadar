"""Configuration management."""

from __future__ import annotations
import os
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Task:
    """Single benchmark task definition."""

    name: str
    prompt: str
    evaluator: str = "exact_match"
    expected_pattern: str | None = None
    forbidden_pattern: str | None = None
    contains_keywords: list[str] = field(default_factory=list)
    reference_answer: str | None = None
    temperature: float = 0.7
    max_tokens: int = 2048


@dataclass
class Config:
    """Global configuration."""

    models: list[str]
    tasks: list[Task]
    judge_model: str = "openai/gpt-4o"
    temperature: float = 0.7
    max_tokens: int = 2048
    cost_limit: float | None = None
    output: str = "results.db"
    report_html: str | None = None

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """Load configuration from YAML file."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        tasks = [
            Task(
                name=t["name"],
                prompt=t["prompt"],
                evaluator=t.get("evaluator", "exact_match"),
                expected_pattern=t.get("expected_pattern"),
                forbidden_pattern=t.get("forbidden_pattern"),
                contains_keywords=t.get("contains_keywords", []),
                reference_answer=t.get("reference_answer"),
                temperature=t.get("temperature", 0.7),
                max_tokens=t.get("max_tokens", 2048),
            )
            for t in data.get("tasks", [])
        ]
        return cls(
            models=data.get("models", []),
            tasks=tasks,
            judge_model=data.get("judge_model", "openai/gpt-4o"),
            temperature=data.get("temperature", 0.7),
            max_tokens=data.get("max_tokens", 2048),
            cost_limit=data.get("cost_limit"),
            output=data.get("output", "results.db"),
            report_html=data.get("report_html"),
        )

    @classmethod
    def from_args(cls, models: list[str], task_file: str | None = None) -> "Config":
        """Build config from CLI args + default task set."""
        tasks = []
        if task_file and Path(task_file).exists():
            tasks = cls.from_yaml(task_file).tasks
        else:
            # Load default tasks
            default_tasks_path = Path(__file__).parent.parent / "tasks" / "default.yaml"
            if default_tasks_path.exists():
                tasks = cls.from_yaml(str(default_tasks_path)).tasks
            else:
                tasks = _get_default_tasks()

        return cls(models=models, tasks=tasks)


def _get_default_tasks() -> list[Task]:
    """Built-in default task set."""
    return [
        Task(
            name="code_python_function",
            prompt="Write a Python function that checks if a string is a palindrome. Include docstring and type hints.",
            evaluator="exact_match",
            expected_pattern=r"def\s+is_palindrome",
            contains_keywords=["def", "return", "=="],
        ),
        Task(
            name="code_bug_fix",
            prompt="Fix this buggy code: def add(a,b): return a+b. Add input validation.",
            evaluator="llm_judge",
            reference_answer="A function with input validation checking type and handling None.",
        ),
        Task(
            name="write_sql_query",
            prompt="Write a SQL query to find the top 3 highest-paid employees in each department.",
            evaluator="exact_match",
            expected_pattern=r"SELECT.*FROM.*ORDER BY",
            contains_keywords=["SELECT", "GROUP BY", "LIMIT"],
        ),
        Task(
            name="write_markdown_docs",
            prompt="Write a README section for a CLI tool called 'ModelRadar'. Include: overview, installation, and usage example.",
            evaluator="llm_judge",
            reference_answer="A well-structured markdown section with code blocks.",
        ),
        Task(
            name="data_analysis",
            prompt="Given a list of sales figures [100, 200, 150, 300, 250], calculate the mean, median, and standard deviation without using statistics library.",
            evaluator="exact_match",
            expected_pattern=r"mean.*[=:].*200",
            contains_keywords=["mean", "median", "std"],
        ),
    ]
