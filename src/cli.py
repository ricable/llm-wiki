"""Unified CLI entry point: llm-wiki <command>"""

import typer

app = typer.Typer(
    name="llm-wiki",
    help="LightRAG-powered persistent knowledge base",
    add_completion=False,
)

# Register sub-apps
from src.ingest import app as ingest_app
from src.query import app as query_app
from src.lint import app as lint_app
from src.watch import app as watch_app
from src.research_agent import app as research_app

app.add_typer(ingest_app, name="ingest", help="Ingest raw files into the knowledge base")
app.add_typer(query_app, name="query", help="Query the knowledge base")
app.add_typer(lint_app, name="lint", help="Run vault health checks")
app.add_typer(watch_app, name="watch", help="Watch for new files and auto-ingest")
app.add_typer(research_app, name="research", help="Phase 11: Autonomous research agent")


@app.command("status")
def status() -> None:
    """Show knowledge base statistics."""
    from src.config import WIKI_DIR, GRAPH_DIR, ensure_dirs
    from src.utils import collect_all_pages
    from src.backends import get_backend
    from rich.console import Console
    from rich.table import Table
    import asyncio

    ensure_dirs()
    console = Console()
    pages = collect_all_pages(WIKI_DIR)

    counts: dict[str, int] = {}
    for stem, path in pages.items():
        category = path.parent.name
        counts[category] = counts.get(category, 0) + 1

    table = Table(title="Knowledge Base Status")
    table.add_column("Category", style="cyan")
    table.add_column("Pages", justify="right")
    for cat, n in sorted(counts.items()):
        table.add_row(cat, str(n))
    table.add_row("[bold]Total[/bold]", f"[bold]{len(pages)}[/bold]")

    console.print(table)

    # Graph storage
    graph_files = list(GRAPH_DIR.glob("*")) if GRAPH_DIR.exists() else []
    console.print(f"\nGraph storage: {len(graph_files)} file(s) in {GRAPH_DIR}")

    # Backend stats
    try:
        backend = get_backend()
        stats = asyncio.run(backend.get_stats())
        asyncio.run(backend.close())
        console.print(f"Backend entities: {stats.get('entities', 0)}, relations: {stats.get('relations', 0)}")
    except Exception:
        pass


if __name__ == "__main__":
    app()
