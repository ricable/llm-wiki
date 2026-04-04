"""
ingest.py — Main ingest pipeline.

Flow:
  raw file
    → RAG-Anything (multimodal parse)
    → LightRAG (graph indexing + entity extraction)
    → LibrarianAgent (wiki page synthesis)
    → 02_wiki/ pages + updated index/log
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from src.agent import LibrarianAgent
from src.config import (
    GRAPH_DIR,
    INGESTABLE_EXTENSIONS,
    META_DIR,
    RAW_DIR,
    ensure_dirs,
    lightrag_config,
)
from src.lightrag_setup import get_lightrag_async

console = Console()
app = typer.Typer()

# ── State tracking (avoid re-ingesting unchanged files) ───────────────────────

STATE_FILE = META_DIR / ".ingest_state.json"


def load_state() -> dict[str, str]:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {}


def save_state(state: dict[str, str]) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2))


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def is_already_ingested(path: Path, state: dict[str, str]) -> bool:
    key = str(path.resolve())
    return state.get(key) == file_hash(path)


def mark_ingested(path: Path, state: dict[str, str]) -> None:
    state[str(path.resolve())] = file_hash(path)


# ── RAG-Anything multimodal parse ─────────────────────────────────────────────

async def parse_file_raganything(file_path: Path, rag) -> str:
    """
    Use RAG-Anything for multimodal extraction.
    Falls back to plain text read for .md/.txt.
    """
    suffix = file_path.suffix.lower()

    if suffix in {".md", ".txt"}:
        return file_path.read_text(encoding="utf-8", errors="replace")

    try:
        from raganything import RAGAnything
        from raganything.modalprocessors import (
            GeneralModalProcessor,
            ImageModalProcessor,
        )

        # RAG-Anything wraps LightRAG — reuse the rag instance's LLM/embedding
        ra = RAGAnything(
            rag=rag,
            vision_model_func=_get_vision_func(),
        )
        # process_file_complete returns (text, entities) and updates graph
        content, _ = await ra.process_file_complete(str(file_path))
        return content or ""

    except ImportError:
        console.print("[yellow]raganything not installed; falling back to text read[/yellow]")
        return _fallback_text_read(file_path)
    except Exception as exc:
        console.print(f"[yellow]RAG-Anything parse failed ({exc}); falling back[/yellow]")
        return _fallback_text_read(file_path)


def _fallback_text_read(file_path: Path) -> str:
    """Best-effort text extraction without special libraries."""
    try:
        return file_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return f"[Binary file: {file_path.name}]"


def _get_vision_func():
    """Return a vision-capable LLM func for image processing."""
    import os
    import anthropic

    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY", ""))

    async def vision_func(image_data: str, prompt: str) -> str:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": image_data,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        return response.content[0].text

    return vision_func


# ── Core ingest logic ─────────────────────────────────────────────────────────

async def ingest_file(file_path: Path, rag, agent: LibrarianAgent, force: bool = False) -> bool:
    """
    Ingest a single file through the full pipeline.
    Returns True if the file was processed, False if skipped.
    """
    state = load_state()

    if not force and is_already_ingested(file_path, state):
        console.print(f"  [dim]skipping (unchanged): {file_path.name}[/dim]")
        return False

    console.print(f"\n[bold cyan]Ingesting:[/bold cyan] {file_path}")

    # Step 1: Parse content (multimodal aware)
    with console.status("  Parsing content..."):
        content = await parse_file_raganything(file_path, rag)

    if not content.strip():
        console.print(f"  [yellow]Warning: empty content from {file_path.name}[/yellow]")
        return False

    # Step 2: LightRAG — insert into graph
    with console.status("  Indexing in LightRAG graph..."):
        try:
            await rag.ainsert(content)
        except Exception as exc:
            console.print(f"  [yellow]LightRAG insert warning: {exc}[/yellow]")

    # Step 3: LLM Librarian — synthesize wiki pages
    with console.status("  Synthesizing wiki pages..."):
        result = agent.process(content, file_path.name)

    # Step 4: Persist graph edges to scalable backend (Phase 9)
    edges = result.get("graph_edges", [])
    if edges:
        with console.status(f"  Persisting {len(edges)} graph edge(s)..."):
            try:
                from src.backends import get_backend
                backend = get_backend()
                extraction = result["extraction"]
                for entity in extraction.entities:
                    await backend.upsert_entity(
                        name=entity["name"],
                        entity_type=entity.get("type", "unknown"),
                        description=entity.get("description", ""),
                        source=result["source_page"].stem,
                    )
                for edge in edges:
                    if edge.get("source") and edge.get("target"):
                        await backend.upsert_relation(
                            from_entity=edge["source"],
                            relation=edge["relation"],
                            to_entity=edge["target"],
                            source=result["source_page"].stem,
                        )
                await backend.close()
                console.print(f"  [green]✓[/green] Graph edges: {len(edges)}")
            except Exception as exc:
                console.print(f"  [yellow]Backend persist warning: {exc}[/yellow]")

    # Step 5: Mark as ingested
    mark_ingested(file_path, state)
    save_state(state)

    console.print(f"  [green]✓[/green] Source page: {result['source_page']}")
    console.print(f"  [green]✓[/green] Concepts: {len(result['concept_pages'])}, Entities: {len(result['entity_pages'])}")
    return True


async def ingest_directory(directory: Path, rag, agent: LibrarianAgent, force: bool = False) -> int:
    """Ingest all supported files in a directory. Returns count processed."""
    files = [
        f for f in directory.rglob("*")
        if f.is_file()
        and f.suffix.lower() in INGESTABLE_EXTENSIONS
        and not f.name.startswith(".")
    ]

    if not files:
        console.print(f"[yellow]No ingestable files found in {directory}[/yellow]")
        return 0

    console.print(f"Found {len(files)} file(s) to ingest from {directory}")
    processed = 0
    for f in files:
        ok = await ingest_file(f, rag, agent, force=force)
        if ok:
            processed += 1

    return processed


# ── CLI entry points ──────────────────────────────────────────────────────────

@app.command()
def main(
    file: str = typer.Argument(None, help="File to ingest"),
    dir: str = typer.Option(None, "--dir", "-d", help="Directory to ingest"),
    force: bool = typer.Option(False, "--force", "-f", help="Re-ingest even if unchanged"),
    vault: str = typer.Option(None, "--vault", help="Override vault root path"),
) -> None:
    """Ingest raw files into the knowledge base."""
    ensure_dirs()

    if vault:
        import src.config as cfg
        cfg.VAULT_ROOT = Path(vault)

    async def _run():
        rag = await get_lightrag_async(lightrag_config)
        agent = LibrarianAgent()

        if file:
            path = Path(file)
            if not path.exists():
                console.print(f"[red]File not found: {file}[/red]")
                raise typer.Exit(1)
            await ingest_file(path, rag, agent, force=force)

        elif dir:
            path = Path(dir)
            if not path.is_dir():
                console.print(f"[red]Directory not found: {dir}[/red]")
                raise typer.Exit(1)
            n = await ingest_directory(path, rag, agent, force=force)
            console.print(f"\n[bold green]Ingested {n} file(s)[/bold green]")

        else:
            # Default: ingest everything in 01_raw/
            console.print(f"Scanning {RAW_DIR} for new content...")
            n = await ingest_directory(RAW_DIR, rag, agent, force=force)
            console.print(f"\n[bold green]Ingested {n} file(s)[/bold green]")

    asyncio.run(_run())


if __name__ == "__main__":
    app()
