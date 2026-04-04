"""
query.py — Multi-mode knowledge retrieval.

Pipeline:
  user query
    → QMD hybrid search (BM25 + vector + HyDE)
    → LightRAG graph traversal
    → LLM synthesis
    → answer + optional wiki write-back
"""

from __future__ import annotations

import asyncio
import os
from enum import Enum
from pathlib import Path

import anthropic
import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from src.config import META_DIR, WIKI_DIR, agent_config, ensure_dirs, lightrag_config
from src.lightrag_setup import get_lightrag_async
from src.utils import log_entry, today_str, write_md, slugify

console = Console()
app = typer.Typer()


class QueryMode(str, Enum):
    local = "local"       # entity/relation focused
    global_ = "global"   # thematic synthesis
    hybrid = "hybrid"    # combined (default)
    naive = "naive"      # simple chunk retrieval


SYNTHESIS_PROMPT = """\
You are answering a question using retrieved knowledge base context.

Question: {query}

Retrieved context:
---
{context}
---

Instructions:
- Answer based strictly on the context provided.
- Use [[WikiLinks]] for entities and concepts mentioned.
- Cite sources when possible.
- If the context is insufficient, say so clearly.
- Be precise and concise.
"""


async def query_lightrag(query: str, mode: QueryMode) -> str:
    """Query LightRAG graph with the specified retrieval mode."""
    from lightrag import QueryParam

    rag = await get_lightrag_async(lightrag_config)

    param = QueryParam(
        mode=mode.value.replace("_", ""),  # "global_" → "global"
        top_k=10,
        max_token_for_text_context=4000,
        max_token_for_global_context=2000,
    )

    result = await rag.aquery(query, param=param)
    return result or ""


def query_qmd(query: str, collections: list[str] | None = None) -> str:
    """Query QMD search index. Falls back to empty string if qmd not available."""
    try:
        import subprocess
        col_args = []
        for col in (collections or ["wiki", "raw"]):
            col_args += ["--collection", col]
        result = subprocess.run(
            ["qmd", "search", query, "--format", "markdown", "--top-k", "5"] + col_args,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return result.stdout if result.returncode == 0 else ""
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ""


def synthesize_answer(query: str, context: str) -> str:
    """Use Claude to synthesize a final answer from retrieved context."""
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY", ""))
    response = client.messages.create(
        model=agent_config.model,
        max_tokens=2048,
        temperature=0.3,
        messages=[
            {
                "role": "user",
                "content": SYNTHESIS_PROMPT.format(query=query, context=context[:8000]),
            }
        ],
    )
    return response.content[0].text.strip()


def write_answer_to_wiki(query: str, answer: str) -> Path:
    """Optionally persist the Q&A as a synthesis page."""
    slug = slugify(query[:60])
    path = WIKI_DIR / "syntheses" / f"{today_str()}-{slug}.md"
    write_md(
        path,
        meta={
            "title": query,
            "date": today_str(),
            "type": "synthesis",
            "tags": ["query", "synthesis"],
        },
        body=f"## Query\n{query}\n\n## Answer\n{answer}\n",
    )
    return path


# ── CLI ───────────────────────────────────────────────────────────────────────

@app.command()
def main(
    query: str = typer.Argument(..., help="Your question"),
    mode: QueryMode = typer.Option(QueryMode.hybrid, "--mode", "-m", help="Retrieval mode"),
    save: bool = typer.Option(False, "--save", "-s", help="Save answer to 02_wiki/syntheses/"),
    no_graph: bool = typer.Option(False, "--no-graph", help="Skip LightRAG, use QMD only"),
) -> None:
    """Query the knowledge base and synthesize an answer."""
    ensure_dirs()

    async def _run():
        console.print(f"\n[bold]Query:[/bold] {query}")
        console.print(f"[dim]Mode: {mode.value}[/dim]\n")

        context_parts: list[str] = []

        # 1. LightRAG graph retrieval
        if not no_graph:
            with console.status("Traversing knowledge graph..."):
                try:
                    graph_context = await query_lightrag(query, mode)
                    if graph_context:
                        context_parts.append(f"### Graph Context\n{graph_context}")
                except Exception as exc:
                    console.print(f"[yellow]LightRAG query warning: {exc}[/yellow]")

        # 2. QMD hybrid search
        with console.status("Searching wiki index..."):
            qmd_context = query_qmd(query)
            if qmd_context:
                context_parts.append(f"### Wiki Search Results\n{qmd_context}")

        if not context_parts:
            console.print("[yellow]No context retrieved. Is the knowledge base populated?[/yellow]")
            return

        # 3. Synthesize answer
        context = "\n\n".join(context_parts)
        with console.status("Synthesizing answer..."):
            answer = synthesize_answer(query, context)

        # Display
        console.print(Panel(Markdown(answer), title="Answer", border_style="green"))

        # Optionally persist
        if save:
            path = write_answer_to_wiki(query, answer)
            console.print(f"\n[dim]Saved to: {path}[/dim]")

            log_entry(
                META_DIR / "log.md",
                event=f"Query: {query[:60]}",
                details=f"- Mode: {mode.value}\n- Saved: {path}\n",
            )

    asyncio.run(_run())


if __name__ == "__main__":
    app()
