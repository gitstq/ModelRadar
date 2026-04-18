"""SQLite storage for benchmark results."""

from __future__ import annotations
import os
import sqlite3
import json
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path


@dataclass
class BenchmarkResult:
    """Stored benchmark result."""

    id: int | None
    run_id: str
    model_id: str
    task_name: str
    task_prompt: str
    response_content: str
    score: float
    latency_ms: float
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    evaluator_type: str
    evaluator_details: str
    created_at: str


class Storage:
    """SQLite-based result storage."""

    def __init__(self, db_path: str | None = None):
        if db_path is None:
            db_path = os.getenv("DATABASE_PATH", "./results.db")
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS benchmark_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    task_name TEXT NOT NULL,
                    task_prompt TEXT NOT NULL,
                    response_content TEXT NOT NULL,
                    score REAL,
                    latency_ms REAL,
                    cost_usd REAL,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    total_tokens INTEGER,
                    evaluator_type TEXT,
                    evaluator_details TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT UNIQUE NOT NULL,
                    models TEXT NOT NULL,
                    task_count INTEGER,
                    total_cost_usd REAL,
                    total_tokens INTEGER,
                    started_at TEXT,
                    finished_at TEXT
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_results_run ON benchmark_results(run_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_results_model ON benchmark_results(model_id)"
            )
        finally:
            conn.close()

    def close(self):
        """Explicitly close any SQLite connections."""
        pass

    def save_result(self, result: BenchmarkResult):
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                """
                INSERT INTO benchmark_results (
                    run_id, model_id, task_name, task_prompt, response_content,
                    score, latency_ms, cost_usd, prompt_tokens, completion_tokens,
                    total_tokens, evaluator_type, evaluator_details
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.run_id,
                    result.model_id,
                    result.task_name,
                    result.task_prompt,
                    result.response_content,
                    result.score,
                    result.latency_ms,
                    result.cost_usd,
                    result.prompt_tokens,
                    result.completion_tokens,
                    result.total_tokens,
                    result.evaluator_type,
                    result.evaluator_details,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def get_results_by_run(self, run_id: str) -> list[BenchmarkResult]:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM benchmark_results WHERE run_id = ? ORDER BY model_id, task_name",
                (run_id,),
            ).fetchall()
            return [BenchmarkResult(**dict(r)) for r in rows]
        finally:
            conn.close()

    def get_history(self, model_id: str | None = None, limit: int = 100) -> list[dict]:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            if model_id:
                rows = conn.execute(
                    """SELECT run_id, model_id, AVG(score) as avg_score,
                       SUM(cost_usd) as total_cost, COUNT(*) as task_count,
                       created_at FROM benchmark_results
                       WHERE model_id = ? GROUP BY run_id, model_id
                       ORDER BY created_at DESC LIMIT ?""",
                    (model_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT run_id, model_id, AVG(score) as avg_score,
                       SUM(cost_usd) as total_cost, COUNT(*) as task_count,
                       created_at FROM benchmark_results
                       GROUP BY run_id, model_id
                       ORDER BY created_at DESC LIMIT ?""",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()
