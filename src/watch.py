"""
watch.py — File system watcher for continuous ingestion.

Monitors 01_raw/ and triggers ingest pipeline on new/changed files.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import typer
from rich.console import Console
from watchdog.events import FileCreatedEvent, FileModifiedEvent, FileSystemEventHandler
from watchdog.observers import Observer

from src.config import INGESTABLE_EXTENSIONS, RAW_DIR, ensure_dirs, lightrag_config
from src.agent import LibrarianAgent
from src.lightrag_setup import get_lightrag_async

console = Console()
app = typer.Typer()


class IngestHandler(FileSystemEventHandler):
    def __init__(self, queue: asyncio.Queue):
        self.queue = queue

    def on_created(self, event: FileCreatedEvent):
        self._enqueue(event.src_path)

    def on_modified(self, event: FileModifiedEvent):
        self._enqueue(event.src_path)

    def _enqueue(self, path_str: str):
        path = Path(path_str)
        if path.is_file() and path.suffix.lower() in INGESTABLE_EXTENSIONS:
            # Use call_soon_threadsafe since watchdog runs in a thread
            loop = asyncio.get_event_loop()
            loop.call_soon_threadsafe(self.queue.put_nowait, path)


async def watch_loop(watch_dir: Path) -> None:
    from src.ingest import ingest_file

    rag = await get_lightrag_async(lightrag_config)
    agent = LibrarianAgent()
    queue: asyncio.Queue[Path] = asyncio.Queue()

    handler = IngestHandler(queue)
    observer = Observer()
    observer.schedule(handler, str(watch_dir), recursive=True)
    observer.start()

    console.print(f"[bold green]Watching:[/bold green] {watch_dir}")
    console.print("[dim]Press Ctrl+C to stop.[/dim]\n")

    try:
        while True:
            try:
                path = await asyncio.wait_for(queue.get(), timeout=1.0)
                console.print(f"[cyan]New file detected:[/cyan] {path}")
                await ingest_file(path, rag, agent, force=False)
            except asyncio.TimeoutError:
                pass
    except KeyboardInterrupt:
        pass
    finally:
        observer.stop()
        observer.join()
        console.print("\n[dim]Watcher stopped.[/dim]")


@app.command()
def main(
    vault: str = typer.Option(str(RAW_DIR), "--vault", "-v", help="Directory to watch"),
) -> None:
    """Watch a directory and auto-ingest new files."""
    ensure_dirs()
    asyncio.run(watch_loop(Path(vault)))


if __name__ == "__main__":
    app()
