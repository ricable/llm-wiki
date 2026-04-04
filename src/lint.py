"""
lint.py — Vault health system.

Checks:
  - Orphan pages (no incoming links)
  - Broken [[WikiLinks]] (link target doesn't exist)
  - Missing backlinks
  - Outdated pages (not updated in N days)
  - LLM-detected contradictions (optional, slow)

Output: 02_wiki/maps/lint-report.md
"""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import anthropic
import typer
from rich.console import Console
from rich.table import Table

from src.config import MAPS_DIR, WIKI_DIR, agent_config, ensure_dirs
from src.utils import (
    collect_all_pages,
    extract_wiki_links,
    now_iso,
    read_md,
    today_str,
    write_md,
)

console = Console()
app = typer.Typer()


# ── Data models ───────────────────────────────────────────────────────────────

class BrokenLink(NamedTuple):
    page: str
    target: str


@dataclass
class LintReport:
    orphan_pages: list[str] = field(default_factory=list)
    broken_links: list[BrokenLink] = field(default_factory=list)
    pages_without_backlinks: list[str] = field(default_factory=list)
    outdated_pages: list[str] = field(default_factory=list)
    potential_contradictions: list[str] = field(default_factory=list)
    total_pages: int = 0
    total_links: int = 0
    generated_at: str = field(default_factory=now_iso)


# ── Lint checks ───────────────────────────────────────────────────────────────

def build_link_graph(pages: dict[str, Path]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """
    Returns:
      outlinks: {page_stem: [target_stems]}
      inlinks:  {page_stem: [source_stems]}
    """
    outlinks: dict[str, list[str]] = defaultdict(list)
    inlinks: dict[str, list[str]] = defaultdict(list)

    for stem, path in pages.items():
        _, body = read_md(path)
        targets = extract_wiki_links(body)
        for t in targets:
            outlinks[stem].append(t)
            inlinks[t].append(stem)

    return dict(outlinks), dict(inlinks)


def find_orphans(pages: dict[str, Path], inlinks: dict[str, list[str]]) -> list[str]:
    """Pages with zero incoming wiki links (excluding index/log/schema)."""
    skip = {"index", "log", "schema", "lint-report"}
    return [
        stem for stem in pages
        if stem not in inlinks and stem not in skip
    ]


def find_broken_links(
    pages: dict[str, Path], outlinks: dict[str, list[str]]
) -> list[BrokenLink]:
    broken = []
    for page_stem, targets in outlinks.items():
        for t in targets:
            if t not in pages:
                broken.append(BrokenLink(page=page_stem, target=t))
    return broken


def find_outdated_pages(pages: dict[str, Path], threshold_days: int = 90) -> list[str]:
    """Pages whose frontmatter 'updated' date is older than threshold_days."""
    outdated = []
    now = datetime.now(timezone.utc)
    for stem, path in pages.items():
        meta, _ = read_md(path)
        updated = meta.get("updated") or meta.get("date")
        if not updated:
            continue
        try:
            dt = datetime.fromisoformat(str(updated)).replace(tzinfo=timezone.utc)
            delta = (now - dt).days
            if delta > threshold_days:
                outdated.append(f"{stem} (last updated {updated}, {delta} days ago)")
        except ValueError:
            pass
    return outdated


def detect_contradictions_llm(pages: dict[str, Path], max_pages: int = 20) -> list[str]:
    """
    Use Claude to spot potential contradictions in concept pages.
    Only runs on concept pages to keep cost manageable.
    """
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY", ""))

    concept_pages = {s: p for s, p in pages.items() if "concepts" in str(p)}
    sample = dict(list(concept_pages.items())[:max_pages])

    if not sample:
        return []

    combined = []
    for stem, path in sample.items():
        _, body = read_md(path)
        combined.append(f"### {stem}\n{body[:600]}")

    prompt = (
        "Review these concept pages and identify any factual contradictions, "
        "inconsistencies, or claims that conflict with each other. "
        "Be specific (cite page names). If none, say 'No contradictions found.'\n\n"
        + "\n\n".join(combined)
    )

    try:
        response = client.messages.create(
            model=agent_config.model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        result = response.content[0].text.strip()
        if "no contradictions" in result.lower():
            return []
        return [result]
    except Exception as exc:
        return [f"Contradiction check failed: {exc}"]


# ── Report generation ─────────────────────────────────────────────────────────

def generate_report(report: LintReport) -> str:
    lines = [
        "# Vault Health Report",
        f"\nGenerated: {report.generated_at}",
        f"Total pages: {report.total_pages} | Total links: {report.total_links}",
        "",
    ]

    # Summary table
    score = 100
    score -= len(report.orphan_pages) * 2
    score -= len(report.broken_links) * 5
    score = max(0, score)
    lines.append(f"**Health score: {score}/100**\n")

    # Broken links
    if report.broken_links:
        lines.append(f"## Broken Links ({len(report.broken_links)})\n")
        for bl in report.broken_links:
            lines.append(f"- [[{bl.page}]] → `{bl.target}` (not found)")
        lines.append("")

    # Orphan pages
    if report.orphan_pages:
        lines.append(f"## Orphan Pages ({len(report.orphan_pages)})\n")
        for p in report.orphan_pages:
            lines.append(f"- [[{p}]]")
        lines.append("")

    # Outdated pages
    if report.outdated_pages:
        lines.append(f"## Outdated Pages ({len(report.outdated_pages)})\n")
        for p in report.outdated_pages:
            lines.append(f"- {p}")
        lines.append("")

    # Contradictions
    if report.potential_contradictions:
        lines.append("## Potential Contradictions\n")
        for c in report.potential_contradictions:
            lines.append(c)
        lines.append("")

    if not (report.broken_links or report.orphan_pages or report.outdated_pages):
        lines.append("## Status\n\n**No issues found.** Vault is healthy.")

    return "\n".join(lines)


# ── CLI ───────────────────────────────────────────────────────────────────────

@app.command()
def main(
    vault: str = typer.Option(str(WIKI_DIR), "--vault", help="Wiki directory to lint"),
    output: str = typer.Option(str(MAPS_DIR / "lint-report.md"), "--output", "-o"),
    check_contradictions: bool = typer.Option(False, "--contradictions", "-c", help="Run LLM contradiction check (slow)"),
    outdated_days: int = typer.Option(90, "--outdated-days", help="Days threshold for outdated pages"),
) -> None:
    """Analyse vault health and produce a lint report."""
    ensure_dirs()

    wiki_dir = Path(vault)
    if not wiki_dir.exists():
        console.print(f"[red]Wiki directory not found: {wiki_dir}[/red]")
        raise typer.Exit(1)

    console.print(f"[bold]Scanning:[/bold] {wiki_dir}")
    pages = collect_all_pages(wiki_dir)
    console.print(f"  Found {len(pages)} pages")

    outlinks, inlinks = build_link_graph(pages)
    total_links = sum(len(v) for v in outlinks.values())

    report = LintReport(total_pages=len(pages), total_links=total_links)

    with console.status("Checking for orphan pages..."):
        report.orphan_pages = find_orphans(pages, inlinks)

    with console.status("Checking for broken links..."):
        report.broken_links = find_broken_links(pages, outlinks)

    with console.status("Checking for outdated pages..."):
        report.outdated_pages = find_outdated_pages(pages, threshold_days=outdated_days)

    if check_contradictions:
        with console.status("Running LLM contradiction check (this may take a moment)..."):
            report.potential_contradictions = detect_contradictions_llm(pages)

    # Print summary table
    table = Table(title="Lint Summary")
    table.add_column("Check", style="cyan")
    table.add_column("Issues", style="bold")
    table.add_row("Orphan pages", str(len(report.orphan_pages)))
    table.add_row("Broken links", str(len(report.broken_links)))
    table.add_row("Outdated pages", str(len(report.outdated_pages)))
    table.add_row("Contradictions", str(len(report.potential_contradictions)))
    console.print(table)

    # Write report
    out_path = Path(output)
    md_content = generate_report(report)
    write_md(out_path, {"title": "Vault Health Report", "type": "meta", "date": today_str()}, md_content)
    console.print(f"\n[green]Report written to:[/green] {out_path}")


if __name__ == "__main__":
    app()
