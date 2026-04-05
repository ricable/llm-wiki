"""UTOG CLI — commands for interacting with the Token Optimization Gateway."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(name="utog", help="Unified Token Optimization Gateway", add_completion=False)
console = Console()


def _get_utog() -> "UTOG":  # noqa: F821
    from src.utog.core.gateway import UTOG
    return UTOG()


@app.command("run")
def run_query(
    query: str = typer.Argument(..., help="Query to send through UTOG"),
    context: Optional[str] = typer.Option(None, "--context", "-c", help="Context string or @file path"),
    system: Optional[str] = typer.Option(None, "--system", "-s", help="System prompt"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Override LLM model"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show strategy and metrics"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Disable cache for this request"),
) -> None:
    """Send a query through the UTOG optimization pipeline."""
    from src.utog.core.gateway import UTOG

    # Resolve context
    ctx_text: str | None = None
    if context:
        if context.startswith("@"):
            p = Path(context[1:])
            if not p.exists():
                console.print(f"[red]Context file not found: {p}[/red]")
                raise typer.Exit(1)
            ctx_text = p.read_text()
        else:
            ctx_text = context

    policy_override = {}
    if no_cache:
        policy_override = {"cache": {"enabled": False}}
    if model:
        pass  # model passed directly to UTOG constructor

    utog = UTOG(policy=policy_override, model=model)

    with console.status("[bold green]Running UTOG pipeline..."):
        response = utog.run(query, context=ctx_text, system=system)

    console.print(response.content)

    if verbose:
        console.print()
        if response.strategy:
            console.print(f"[dim]Strategy: {response.strategy.describe()}[/dim]")
            if response.strategy.reasons:
                console.print(f"[dim]Reasons: {', '.join(response.strategy.reasons)}[/dim]")
        if response.metrics:
            m = response.metrics
            console.print(
                f"[dim]Tokens: {m.original_input_tokens} → {m.optimized_input_tokens} "
                f"(saved {m.tokens_saved}, {m.savings_pct:.0f}%)[/dim]"
            )
            console.print(f"[dim]Cached: {response.cached} | Latency: {m.latency_ms:.0f}ms[/dim]")


@app.command("metrics")
def metrics(
    last_n: int = typer.Option(1000, "--last", "-n", help="Summarize last N requests"),
) -> None:
    """Show UTOG token savings dashboard."""
    utog = _get_utog()
    console.print(utog.dashboard())

    summary = utog.metrics_summary()
    table = Table(title="Detailed Summary")
    table.add_column("Metric")
    table.add_column("Value", justify="right")

    for k, v in summary.items():
        label = k.replace("_", " ").title()
        if isinstance(v, float):
            table.add_row(label, f"{v:.1f}%")
        elif isinstance(v, int):
            table.add_row(label, f"{v:,}")
        else:
            table.add_row(label, str(v))

    console.print(table)


@app.command("cache-stats")
def cache_stats() -> None:
    """Show cache statistics."""
    utog = _get_utog()
    stats = utog.cache_stats()
    console.print_json(json.dumps(stats))


@app.command("cache-clear")
def cache_clear(
    confirm: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
) -> None:
    """Clear the semantic cache."""
    if not confirm:
        typer.confirm("Clear all cache entries?", abort=True)
    utog = _get_utog()
    n = utog.cache_clear()
    console.print(f"[green]Cleared {n} cache entries.[/green]")


@app.command("compress")
def compress_text(
    text: str = typer.Argument(..., help="Text to compress, or @file path"),
    query: str = typer.Option("", "--query", "-q", help="Query for relevance scoring"),
    ratio: float = typer.Option(0.5, "--ratio", "-r", help="Target compression ratio (0.1–0.9)"),
    stats: bool = typer.Option(False, "--stats", "-s", help="Show token stats"),
) -> None:
    """Compress text using the UTOG prompt compressor."""
    from src.utog.compression.compressor import PromptCompressor

    if text.startswith("@"):
        p = Path(text[1:])
        if not p.exists():
            console.print(f"[red]File not found: {p}[/red]")
            raise typer.Exit(1)
        text = p.read_text()

    compressor = PromptCompressor()
    compressed, stat = compressor.compress(text, query=query, target_ratio=ratio)
    console.print(compressed)

    if stats:
        console.print(
            f"\n[dim]Tokens: {stat['original_tokens']} → {stat['compressed_tokens']} "
            f"(saved {stat['tokens_saved']}, ratio {stat['ratio']:.2f})[/dim]"
        )


@app.command("toon-encode")
def toon_encode(
    data: str = typer.Argument(..., help="JSON string or @file path"),
) -> None:
    """Encode JSON data to compact TOON format."""
    from src.utog.structured.toon import TOONEncoder

    if data.startswith("@"):
        p = Path(data[1:])
        data = p.read_text()

    try:
        enc = TOONEncoder()
        parsed = json.loads(data)
        result = enc.encode(parsed)
        savings = TOONEncoder.estimate_savings(parsed)
        console.print(result)
        console.print(
            f"\n[dim]JSON: {savings['json_tokens']} tokens → "
            f"TOON: {savings['toon_tokens']} tokens "
            f"(-{savings['reduction_pct']}%)[/dim]"
        )
    except json.JSONDecodeError as e:
        console.print(f"[red]Invalid JSON: {e}[/red]")
        raise typer.Exit(1)


@app.command("policy")
def show_policy() -> None:
    """Display the active token policy."""
    from src.utog.core.gateway import _load_policy
    policy = _load_policy()
    console.print_json(json.dumps(policy, indent=2))
