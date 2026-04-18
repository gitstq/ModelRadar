"""Tests for config."""

import pytest
import tempfile
import os
from pathlib import Path

from modelradar.config import Config, Task, _get_default_tasks


class TestTask:
    def test_task_creation(self):
        task = Task(
            name="test_task",
            prompt="Do something",
            evaluator="exact_match",
            expected_pattern=r"\d+",
            contains_keywords=["foo", "bar"],
        )
        assert task.name == "test_task"
        assert task.evaluator == "exact_match"
        assert len(task.contains_keywords) == 2


class TestConfig:
    def test_config_from_args_default_tasks(self):
        config = Config.from_args(["openai/gpt-4o"])
        assert "openai/gpt-4o" in config.models
        assert len(config.tasks) > 0

    def test_config_from_yaml(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_content = """
models:
  - openai/gpt-4o
  - anthropic/claude-3-5-sonnet

tasks:
  - name: my_task
    prompt: "Test prompt"
    evaluator: exact_match
    expected_pattern: "test"
    contains_keywords:
      - "foo"
      - "bar"
"""
            yaml_path = os.path.join(tmpdir, "config.yaml")
            Path(yaml_path).write_text(yaml_content, encoding="utf-8")

            config = Config.from_yaml(yaml_path)
            assert len(config.models) == 2
            assert len(config.tasks) == 1
            assert config.tasks[0].name == "my_task"
            assert config.tasks[0].contains_keywords == ["foo", "bar"]


class TestDefaultTasks:
    def test_default_tasks_exist(self):
        tasks = _get_default_tasks()
        assert len(tasks) >= 5
        names = [t.name for t in tasks]
        assert "code_python_function" in names
        assert "code_bug_fix" in names
        assert "write_sql_query" in names

    def test_default_tasks_have_evaluators(self):
        tasks = _get_default_tasks()
        for task in tasks:
            assert task.evaluator in ("exact_match", "llm_judge")
            assert task.prompt
