"""ModelRadar CLI - Main entry point."""

from __future__ import annotations
import sys
import asyncio
from pathlib import Path
import typer
from typing import Optional

from modelradar import __version__
from modelradar.config import Config
from modelradar.runner import Runner
from modelradar.reporter import Reporter
from modelradar.storage import Storage

app = typer.Typer(
    name="modelradar",
    help="ModelRadar - CLI-first AI Model Benchmarking & Comparison Tool",
    add_completion=False,
)

RUNNER_STATE: dict = {}


@app.command("run")
def run_cmd(
    models: str = typer.Option(..., "--models", "-m", help="Comma-separated model IDs (e.g. openai/gpt-4o,anthropic/claude-3-5-sonnet)"),
    tasks_file: Optional[str] = typer.Option(None, "--tasks", "-t", help="Path to tasks YAML file"),
    judge_model: Optional[str] = typer.Option(None, "--judge", help="Judge model for LLM-based evaluation"),
    cost_limit: Optional[float] = typer.Option(None, "--cost-limit", help="Max cost per run (USD)"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output database path"),
    report: Optional[str] = typer.Option(None, "--report", help="Export HTML report to path"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Run a model benchmarking benchmark."""
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    if not model_list:
        typer.secho("Error: At least one model required", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)

    config = Config.from_args(model_list, tasks_file)
    if judge_model:
        config.judge_model = judge_model
    if cost_limit is not None:
        config.cost_limit = cost_limit
    if output:
        config.output = output
    if report:
        config.report_html = report

    typer.secho(f"ModelRadar v{__version__}", fg=typer.colors.CYAN, bold=True)
    typer.secho(f"Models: {', '.join(model_list)}", fg=typer.colors.WHITE)
    typer.secho(f"Tasks: {len(config.tasks)}", fg=typer.colors.WHITE)

    runner = Runner(config)
    results = asyncio.run(runner.run())

    if not results:
        typer.secho("No results collected. Check API keys and configuration.", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)

    reporter = Reporter()
    typer.secho("\n" + "=" * 60, fg=typer.colors.CYAN)
    reporter.print_summary(results, model_list, [t.name for t in config.tasks])

    if config.report_html or report:
        path = reporter.export_html(
            results, model_list, [t.name for t in config.tasks],
            output_path=config.report_html or "benchmark_report.html",
        )
        typer.secho(f"\n[HTML Report] {path}", fg=typer.colors.GREEN)

    typer.secho(f"\n✅ Run complete! Results saved to: {config.output}", fg=typer.colors.GREEN)


@app.command("report")
def report_cmd(
    db_path: str = typer.Option("results.db", "--db", help="Database path"),
    export_html: Optional[str] = typer.Option(None, "--export", help="Export HTML report"),
    run_id: Optional[str] = typer.Option(None, "--run-id", help="Filter by run ID"),
):
    """View or export past benchmark results."""
    storage = Storage(db_path)
    history = storage.get_history(limit=500)

    if not history:
        typer.secho("No results found.", fg=typer.colors.YELLOW)
        raise typer.Exit(0)

    reporter = Reporter()

    # Show recent runs summary
    from rich.table import Table
    from rich import box

    table = Table(title="Recent Benchmark Runs", box=box.ROUNDED)
    table.add_column("Run ID", style="cyan")
    table.add_column("Model", style="green")
    table.add_column("Avg Score", justify="right")
    table.add_column("Tasks", justify="right")
    table.add_column("Cost", justify="right")
    table.add_column("Created", style="dim")

    for row in history[:20]:
        score = row.get("avg_score", 0)
        color = "green" if score >= 8 else "yellow" if score >= 6 else "red"
        table.add_row(
            row["run_id"][:8],
            row["model_id"],
            f"[{color}]{score:.2f}[/{color}]",
            str(row.get("task_count", 0)),
            f"${row.get('total_cost', 0):.4f}",
            row.get("created_at", "")[:10],
        )

    reporter.console.print(table)

    if export_html:
        typer.secho("Exporting full history to HTML... (not yet implemented for history-only)", fg=typer.colors.YELLOW)


@app.command("compare")
def compare_cmd(
    models: str = typer.Option(..., "--models", "-m", help="Comma-separated model IDs to compare"),
    task_name: Optional[str] = typer.Option(None, "--task", help="Specific task to compare"),
    db_path: str = typer.Option("results.db", "--db", help="Database path"),
):
    """Compare specific models from past results."""
    storage = Storage(db_path)
    model_list = [m.strip() for m in models.split(",")]
    history = storage.get_history(limit=500)

    filtered = [r for r in history if r["model_id"] in model_list]
    if task_name:
        # Note: task_name filter would need additional query
        pass

    reporter = Reporter()
    from rich.table import Table
    from rich import box

    table = Table(title=f"Model Comparison: {', '.join(model_list)}", box=box.ROUNDED)
    table.add_column("Model", style="green")
    table.add_column("Avg Score", justify="right")
    table.add_column("Avg Cost", justify="right")
    table.add_column("Runs", justify="right")

    model_agg: dict = {}
    for r in filtered:
        mid = r["model_id"]
        if mid not in model_agg:
            model_agg[mid] = {"scores": [], "costs": [], "runs": 0}
        model_agg[mid]["scores"].append(r["avg_score"])
        model_agg[mid]["costs"].append(r.get("total_cost", 0))
        model_agg[mid]["runs"] += 1

    for mid, agg in sorted(model_agg.items(), key=lambda x: -sum(x[1]["scores"]) / max(len(x[1]["scores"]), 1)):
        n = len(agg["scores"])
        avg_s = sum(agg["scores"]) / n
        avg_c = sum(agg["costs"]) / n
        color = "green" if avg_s >= 8 else "yellow" if avg_s >= 6 else "red"
        table.add_row(mid, f"[{color}]{avg_s:.2f}[/{color}]", f"${avg_c:.4f}", str(agg["runs"]))

    reporter.console.print(table)


def run():
    app()


if __name__ == "__main__":
    run()
