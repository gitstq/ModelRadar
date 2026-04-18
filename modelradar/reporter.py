"""Report generation - Rich TUI + HTML export."""

from __future__ import annotations
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box
from pathlib import Path
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modelradar.storage import BenchmarkResult


class Reporter:
    """Generate benchmark reports in various formats."""

    def __init__(self):
        self.console = Console()

    def print_summary(
        self,
        results: list[BenchmarkResult],
        models: list[str],
        tasks: list[str],
    ):
        """Print a rich summary table to console."""
        # Group results by model
        model_stats: dict[str, dict] = {}
        for m in models:
            model_stats[m] = {"scores": [], "costs": [], "latencies": [], "tokens": []}

        for r in results:
            ms = model_stats.get(r.model_id, {})
            ms.setdefault("scores", []).append(r.score)
            ms.setdefault("costs", []).append(r.cost_usd)
            ms.setdefault("latencies", []).append(r.latency_ms)
            ms.setdefault("tokens", []).append(r.total_tokens)

        table = Table(
            title="ModelRadar Benchmark Results",
            box=box.ROUNDED,
            show_header=True,
            header_style="bold cyan",
        )
        table.add_column("Model", style="bold green", min_width=25)
        table.add_column("Avg Score", justify="right", min_width=10)
        table.add_column("Avg Cost", justify="right", min_width=10)
        table.add_column("Avg Latency", justify="right", min_width=12)
        table.add_column("Total Tokens", justify="right", min_width=12)
        table.add_column("Tasks", justify="right", min_width=6)

        for model_id, stats in model_stats.items():
            scores = stats.get("scores", [])
            costs = stats.get("costs", [])
            latencies = stats.get("latencies", [])
            tokens = stats.get("tokens", [])
            n = len(scores) if scores else 1
            avg_score = sum(scores) / n if scores else 0
            avg_cost = sum(costs) / n if costs else 0
            avg_lat = sum(latencies) / n if latencies else 0
            total_tok = sum(tokens) if tokens else 0
            score_color = (
                "green" if avg_score >= 8 else "yellow" if avg_score >= 6 else "red"
            )
            table.add_row(
                model_id,
                f"[{score_color}]{avg_score:.2f}[/{score_color}]",
                f"${avg_cost:.4f}",
                f"{avg_lat:.0f}ms",
                f"{total_tok:,}",
                str(n),
            )

        self.console.print(table)

        # Summary panel
        total_cost = sum(r.cost_usd for r in results)
        total_tokens = sum(r.total_tokens for r in results)
        avg_all = sum(r.score for r in results) / len(results) if results else 0
        Panel(
            f"[bold]Total Results:[/bold] {len(results)}  "
            f"[bold]Models:[/bold] {len(models)}  "
            f"[bold]Tasks:[/bold] {len(tasks)}\n"
            f"[bold]Avg Score:[/bold] {avg_all:.2f}  "
            f"[bold]Total Cost:[/bold] ${total_cost:.4f}  "
            f"[bold]Total Tokens:[/bold] {total_tokens:,}",
            title="Summary",
            border_style="blue",
        )

    def print_detailed(self, results: list[BenchmarkResult]):
        """Print detailed per-task breakdown."""
        from rich.table import Table

        table = Table(
            title="Detailed Task Results",
            box=box.SIMPLE,
            show_header=True,
            header_style="bold magenta",
        )
        table.add_column("Task", style="cyan", min_width=20)
        table.add_column("Model", style="green", min_width=25)
        table.add_column("Score", justify="right", min_width=8)
        table.add_column("Latency", justify="right", min_width=10)
        table.add_column("Cost", justify="right", min_width=10)
        table.add_column("Tokens", justify="right", min_width=10)

        for r in sorted(results, key=lambda x: (x.task_name, x.model_id)):
            table.add_row(
                r.task_name,
                r.model_id,
                f"{r.score:.2f}",
                f"{r.latency_ms:.0f}ms",
                f"${r.cost_usd:.4f}",
                f"{r.total_tokens:,}",
            )

        self.console.print(table)

    def export_html(
        self,
        results: list[BenchmarkResult],
        models: list[str],
        tasks: list[str],
        output_path: str = "benchmark_report.html",
    ) -> str:
        """Export results as a self-contained HTML report."""
        from jinja2 import Template

        model_stats: dict[str, dict] = {}
        for m in models:
            model_stats[m] = {"scores": [], "costs": [], "latencies": [], "tokens": []}
        for r in results:
            ms = model_stats.get(r.model_id, {})
            ms.setdefault("scores", []).append(r.score)
            ms.setdefault("costs", []).append(r.cost_usd)
            ms.setdefault("latencies", []).append(r.latency_ms)
            ms.setdefault("tokens", []).append(r.total_tokens)

        summary = []
        for model_id, stats in model_stats.items():
            scores = stats.get("scores", [])
            costs = stats.get("costs", [])
            latencies = stats.get("latencies", [])
            tokens = stats.get("tokens", [])
            n = len(scores) if scores else 1
            summary.append(
                {
                    "model": model_id,
                    "avg_score": sum(scores) / n if scores else 0,
                    "avg_cost": sum(costs) / n if costs else 0,
                    "avg_latency": sum(latencies) / n if latencies else 0,
                    "total_tokens": sum(tokens),
                    "task_count": n,
                }
            )

        summary.sort(key=lambda x: x["avg_score"], reverse=True)
        total_cost = sum(r.cost_usd for r in results)
        total_tokens = sum(r.total_tokens for r in results)

        template = Template(_HTML_TEMPLATE)
        html = template.render(
            title="ModelRadar Benchmark Report",
            generated_at=datetime.now().isoformat(),
            models=models,
            tasks=tasks,
            results=results,
            summary=summary,
            total_cost=total_cost,
            total_tokens=total_tokens,
        )
        Path(output_path).write_text(html, encoding="utf-8")
        return output_path


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{{ title }}</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#0f172a;color:#e2e8f0;padding:2rem}
h1{color:#38bdf8;margin-bottom:.5rem}h2{color:#94a3b8;margin:1.5rem 0 .5rem;font-size:1rem;text-transform:uppercase;letter-spacing:.05em}
.container{max-width:1200px;margin:0 auto}
.summary-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:1rem;margin-bottom:2rem}
.stat-card{background:#1e293b;border-radius:12px;padding:1.5rem;text-align:center}
.stat-card .label{color:#64748b;font-size:.75rem;text-transform:uppercase;letter-spacing:.05em}
.stat-card .value{color:#38bdf8;font-size:1.75rem;font-weight:700;margin-top:.5rem}
table{width:100%;border-collapse:collapse;background:#1e293b;border-radius:12px;overflow:hidden}
th{background:#334155;color:#94a3b8;text-align:left;padding:.75rem 1rem;font-size:.75rem;text-transform:uppercase;letter-spacing:.05em}
td{padding:.75rem 1rem;border-top:1px solid #334155}
tr:hover{background:#263244}
.score{font-weight:700}
.score.high{color:#4ade80}.score.mid{color:#fbbf24}.score.low{color:#f87171}
.task-detail{margin-top:2rem;background:#1e293b;border-radius:12px;overflow:hidden}
.task-detail h3{color:#38bdf8;padding:1rem;font-size:.9rem}
.footer{text-align:center;color:#475569;font-size:.75rem;margin-top:2rem}
</style>
</head>
<body>
<div class="container">
<h1>🔭 ModelRadar Benchmark Report</h1>
<p style="color:#64748b">Generated: {{ generated_at }}</p>

<div class="summary-grid">
<div class="stat-card"><div class="label">Models Tested</div><div class="value">{{ models|length }}</div></div>
<div class="stat-card"><div class="label">Tasks</div><div class="value">{{ tasks|length }}</div></div>
<div class="stat-card"><div class="label">Total Results</div><div class="value">{{ results|length }}</div></div>
<div class="stat-card"><div class="label">Total Cost</div><div class="value">${{ "%.4f"|format(total_cost) }}</div></div>
</div>

<h2>Summary Rankings</h2>
<table>
<tr><th>Rank</th><th>Model</th><th>Avg Score</th><th>Avg Cost</th><th>Avg Latency</th><th>Total Tokens</th><th>Tasks</th></tr>
{% for item in summary %}
<tr>
<td>#{{ loop.index }}</td>
<td>{{ item.model }}</td>
<td class="score {{ 'high' if item.avg_score>=8 else 'mid' if item.avg_score>=6 else 'low' }}">{{ "%.2f"|format(item.avg_score) }}</td>
<td>${{ "%.4f"|format(item.avg_cost) }}</td>
<td>{{ "%.0f"|format(item.avg_latency) }}ms</td>
<td>{{ item.total_tokens|default(0)|int|format }}</td>
<td>{{ item.task_count }}</td>
</tr>
{% endfor %}
</table>

<h2>Detailed Results</h2>
<table>
<tr><th>Task</th><th>Model</th><th>Score</th><th>Latency</th><th>Cost</th><th>Tokens</th></tr>
{% for r in results|sort(attribute='task_name') %}
<tr>
<td>{{ r.task_name }}</td>
<td>{{ r.model_id }}</td>
<td class="score {{ 'high' if r.score>=8 else 'mid' if r.score>=6 else 'low' }}">{{ "%.2f"|format(r.score) }}</td>
<td>{{ "%.0f"|format(r.latency_ms) }}ms</td>
<td>${{ "%.4f"|format(r.cost_usd) }}</td>
<td>{{ r.total_tokens|default(0)|int|format }}</td>
</tr>
{% endfor %}
</table>
<div class="footer">Generated by ModelRadar v1.0.0 | AI Model Benchmarking Tool</div>
</div>
</body>
</html>"""
