"""
research_agent.py — Phase 11: Autonomous Research Agent

Identifies knowledge gaps and autonomously expands the knowledge base.

ENABLE_RESEARCH_AGENT=true must be set in .env to activate.
All fetched sources are saved to 01_raw/sources/ first (raw layer preserved).
Auto-generated pages are tagged auto-generated: true in frontmatter.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import anthropic
import typer
from rich.console import Console

from src.config import (
    META_DIR,
    RAW_DIR,
    WIKI_DIR,
    agent_config,
    ensure_dirs,
    lightrag_config,
)
from src.utils import (
    collect_all_pages,
    extract_wiki_links,
    log_entry,
    read_md,
    slugify,
    today_str,
    write_md,
)

console = Console()
app = typer.Typer()

MAX_QUERIES_PER_RUN = int(os.getenv("RESEARCH_MAX_QUERIES_PER_RUN", "5"))


# ── Gap analysis ──────────────────────────────────────────────────────────────

GAP_ANALYSIS_PROMPT = """\
You are a research gap analyst for a knowledge base.

Here are all concept pages currently in the knowledge base:
{concept_list}

Here are concept names that are referenced as [[WikiLinks]] but have no page yet:
{missing_concepts}

Here are entities with very thin pages (under 100 words):
{thin_entities}

Your task:
1. Identify the 5 most important knowledge gaps
2. For each gap, generate a specific research question that would fill it
3. Rank by importance (most valuable first)

Return a JSON array of up to {max_queries} objects:
[
  {{
    "gap": "short description of the gap",
    "query": "specific research question to fill it",
    "related_concepts": ["concept1", "concept2"],
    "priority": 1
  }}
]
"""

HYPOTHESIS_PROMPT = """\
Based on this knowledge base context, generate a research hypothesis.

Context:
{context}

Generate a structured hypothesis page with:
1. A clear, falsifiable hypothesis statement
2. Supporting evidence from context
3. Gaps that need to be filled
4. Suggested next research steps

Format as markdown. Be specific and cite [[WikiLinks]] for all references.
"""

SYNTHESIS_FROM_GAP_PROMPT = """\
Write a synthesis page for the knowledge gap: "{gap}"

Research question: {query}

Available context from knowledge base:
{context}

Write a thorough synthesis page that:
1. States what is known (from context)
2. States what is unknown (the gap)
3. Proposes how to fill the gap
4. Links to related concepts and entities

Use [[WikiLinks]] for all cross-references. Be precise.
"""


@dataclass
class KnowledgeGap:
    gap: str
    query: str
    related_concepts: list[str]
    priority: int


# ── ResearchAgent ─────────────────────────────────────────────────────────────

class ResearchAgent:
    def __init__(self):
        self._check_enabled()
        self.client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY", ""))
        self.log_path = META_DIR / "log.md"

    def _check_enabled(self) -> None:
        if os.getenv("ENABLE_RESEARCH_AGENT", "false").lower() != "true":
            raise RuntimeError(
                "ResearchAgent is disabled. Set ENABLE_RESEARCH_AGENT=true in .env to activate."
            )

    def _call(self, prompt: str) -> str:
        response = self.client.messages.create(
            model=agent_config.model,
            max_tokens=agent_config.max_tokens,
            temperature=0.4,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()

    def identify_gaps(self) -> list[KnowledgeGap]:
        """Analyse the vault and identify knowledge gaps."""
        import json

        pages = collect_all_pages(WIKI_DIR)

        # Collect all [[WikiLinks]] that don't have backing pages
        missing: set[str] = set()
        for stem, path in pages.items():
            _, body = read_md(path)
            for link in extract_wiki_links(body):
                if link not in pages:
                    missing.add(link)

        # Find thin entity pages (< 100 words in body)
        thin_entities = []
        for stem, path in pages.items():
            if "entities" in str(path):
                _, body = read_md(path)
                if len(body.split()) < 100:
                    thin_entities.append(stem)

        concept_list = [s for s in pages if "concepts" in str(pages[s])]

        prompt = GAP_ANALYSIS_PROMPT.format(
            concept_list="\n".join(f"- {c}" for c in concept_list[:50]),
            missing_concepts="\n".join(f"- {m}" for m in list(missing)[:20]),
            thin_entities="\n".join(f"- {e}" for e in thin_entities[:10]),
            max_queries=MAX_QUERIES_PER_RUN,
        )

        raw = self._call(prompt).strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

        try:
            data = json.loads(raw)
            return [
                KnowledgeGap(
                    gap=d["gap"],
                    query=d["query"],
                    related_concepts=d.get("related_concepts", []),
                    priority=d.get("priority", 99),
                )
                for d in data
            ]
        except (json.JSONDecodeError, KeyError):
            console.print("[yellow]Gap analysis JSON parse failed — falling back to empty list[/yellow]")
            return []

    def generate_hypothesis(self, context: str) -> str:
        """Generate a research hypothesis page from current context."""
        return self._call(HYPOTHESIS_PROMPT.format(context=context[:6000]))

    def synthesize_gap(self, gap: KnowledgeGap, context: str) -> Path:
        """Write a synthesis page for a knowledge gap."""
        slug = slugify(gap.query[:60])
        path = WIKI_DIR / "syntheses" / f"{today_str()}-gap-{slug}.md"

        body = self._call(
            SYNTHESIS_FROM_GAP_PROMPT.format(
                gap=gap.gap,
                query=gap.query,
                context=context[:6000],
            )
        )

        write_md(
            path,
            meta={
                "title": gap.gap,
                "type": "synthesis",
                "date": today_str(),
                "tags": ["synthesis", "research-gap", "auto-generated"] + gap.related_concepts[:3],
                "auto_generated": True,
                "research_question": gap.query,
            },
            body=body,
        )
        return path

    def fetch_raw_stub(self, gap: KnowledgeGap) -> Path:
        """
        Create a stub in 01_raw/sources/ for a research gap.
        This preserves the raw-layer-first principle.
        The stub can later be filled by a human or web clipper.
        """
        slug = slugify(gap.query[:60])
        path = RAW_DIR / "sources" / f"{today_str()}-research-stub-{slug}.md"
        write_md(
            path,
            meta={
                "title": f"[Research Stub] {gap.gap}",
                "type": "raw",
                "date": today_str(),
                "tags": ["raw", "research-stub", "needs-content"],
                "research_question": gap.query,
                "auto_generated": True,
            },
            body=(
                f"# {gap.gap}\n\n"
                f"**Research question:** {gap.query}\n\n"
                f"**Related concepts:** {', '.join(gap.related_concepts)}\n\n"
                "---\n\n"
                "_This is a research stub. Fill in content from external sources._\n"
            ),
        )
        return path

    def run(self) -> None:
        """Full autonomous research cycle."""
        console.print("[bold cyan]ResearchAgent starting...[/bold cyan]")
        ensure_dirs()

        gaps = self.identify_gaps()
        if not gaps:
            console.print("[yellow]No significant knowledge gaps found.[/yellow]")
            return

        console.print(f"Identified {len(gaps)} gap(s):")
        for g in gaps:
            console.print(f"  [{g.priority}] {g.gap}")

        processed = []
        for gap in gaps[:MAX_QUERIES_PER_RUN]:
            console.print(f"\n[bold]Addressing gap:[/bold] {gap.gap}")

            # 1. Save raw stub (raw layer first)
            stub_path = self.fetch_raw_stub(gap)
            console.print(f"  [green]Raw stub:[/green] {stub_path}")

            # 2. Query current knowledge for context
            context_parts = []
            for concept in gap.related_concepts[:3]:
                _, body = read_md(WIKI_DIR / "concepts" / f"{slugify(concept)}.md")
                if body:
                    context_parts.append(f"### {concept}\n{body[:500]}")
            context = "\n\n".join(context_parts) or "No existing context."

            # 3. Write synthesis page
            synth_path = self.synthesize_gap(gap, context)
            console.print(f"  [green]Synthesis:[/green] {synth_path}")

            processed.append({"gap": gap.gap, "stub": str(stub_path), "synthesis": str(synth_path)})

        log_entry(
            self.log_path,
            event="ResearchAgent run",
            details=(
                f"- Gaps identified: {len(gaps)}\n"
                f"- Gaps addressed: {len(processed)}\n"
                + "\n".join(f"  - {p['gap']}" for p in processed)
            ),
        )

        console.print(f"\n[bold green]ResearchAgent complete — {len(processed)} gap(s) addressed[/bold green]")


# ── CLI ───────────────────────────────────────────────────────────────────────

@app.command()
def main(
    dry_run: bool = typer.Option(False, "--dry-run", help="List gaps without writing pages"),
) -> None:
    """Autonomously identify and address knowledge gaps."""
    agent = ResearchAgent()

    if dry_run:
        gaps = agent.identify_gaps()
        console.print(f"\nFound {len(gaps)} gap(s):")
        for g in gaps:
            console.print(f"  [{g.priority}] {g.gap}")
            console.print(f"         Query: {g.query}")
        return

    agent.run()


if __name__ == "__main__":
    app()
