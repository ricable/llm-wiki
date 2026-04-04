"""
Phase 11.1 — Synthetic Dataset Generation

Uses the compiled wiki knowledge graph to generate:
  - Q&A pairs for supervised fine-tuning
  - Chain-of-thought reasoning traces
  - Entity/relation classification examples

Output: ./datasets/synthetic_<date>.jsonl
Format: JSONL, compatible with Claude fine-tuning API

Usage:
  python scripts/generate_synthetic_data.py --samples 500
  python scripts/generate_synthetic_data.py --type qa --samples 200
  python scripts/generate_synthetic_data.py --type cot --samples 100
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.progress import Progress, BarColumn, TaskProgressColumn, TextColumn

# Ensure src/ is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import WIKI_DIR, ensure_dirs
from src.utils import collect_all_pages, read_md, today_str

console = Console()
app = typer.Typer()

QA_GENERATION_PROMPT = """\
Based on the following wiki page, generate {n} diverse question-answer pairs.

Page title: {title}
Page content:
---
{content}
---

Rules:
- Questions must be answerable from the content alone
- Include a mix of factual, relational, and reasoning questions
- Answers should be concise (1-3 sentences)
- Use [[WikiLinks]] in answers for cross-references
- Include at least one multi-hop question if concepts are linked

Return a JSON array:
[
  {{"question": "...", "answer": "...", "type": "factual|relational|reasoning"}},
  ...
]
"""

COT_GENERATION_PROMPT = """\
Based on this wiki page, create {n} chain-of-thought reasoning examples.

Page: {title}
Content:
---
{content}
---

For each example:
1. Pose a complex question requiring multi-step reasoning
2. Show the reasoning chain step by step
3. Arrive at a final answer

Return JSON:
[
  {{
    "question": "...",
    "chain_of_thought": ["step 1...", "step 2...", "therefore..."],
    "answer": "..."
  }}
]
"""

ENTITY_CLASSIFICATION_PROMPT = """\
From this wiki page, extract entity classification examples.

Content:
---
{content}
---

For each entity mentioned, create a classification example.
Return JSON:
[
  {{
    "text": "sentence containing the entity",
    "entity": "entity name",
    "label": "person|org|tool|paper|dataset|concept"
  }}
]
"""


def load_wiki_pages(page_types: list[str] | None = None) -> list[tuple[str, dict, str]]:
    """Load all wiki pages, optionally filtered by type."""
    pages = collect_all_pages(WIKI_DIR)
    result = []
    for stem, path in pages.items():
        meta, body = read_md(path)
        if not body.strip():
            continue
        if page_types and meta.get("type") not in page_types:
            continue
        result.append((stem, meta, body))
    return result


def call_llm(prompt: str) -> str:
    """Call Claude for generation."""
    import anthropic
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY", ""))
    response = client.messages.create(
        model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
        max_tokens=4096,
        temperature=0.7,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text.strip()


def parse_json_response(raw: str) -> list[dict]:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return []


def generate_qa_pairs(page_stem: str, meta: dict, body: str, n: int = 3) -> list[dict]:
    prompt = QA_GENERATION_PROMPT.format(
        title=meta.get("title", page_stem),
        content=body[:3000],
        n=n,
    )
    raw = call_llm(prompt)
    pairs = parse_json_response(raw)
    return [
        {
            "messages": [
                {"role": "user", "content": item["question"]},
                {"role": "assistant", "content": item["answer"]},
            ],
            "metadata": {
                "type": "qa",
                "subtype": item.get("type", "factual"),
                "source_page": page_stem,
                "source_title": meta.get("title", page_stem),
            },
        }
        for item in pairs
        if "question" in item and "answer" in item
    ]


def generate_cot_examples(page_stem: str, meta: dict, body: str, n: int = 2) -> list[dict]:
    prompt = COT_GENERATION_PROMPT.format(
        title=meta.get("title", page_stem),
        content=body[:3000],
        n=n,
    )
    raw = call_llm(prompt)
    examples = parse_json_response(raw)
    return [
        {
            "messages": [
                {"role": "user", "content": item["question"]},
                {
                    "role": "assistant",
                    "content": "\n".join(item.get("chain_of_thought", []))
                    + "\n\n**Answer:** "
                    + item.get("answer", ""),
                },
            ],
            "metadata": {
                "type": "cot",
                "source_page": page_stem,
            },
        }
        for item in examples
        if "question" in item
    ]


def generate_entity_examples(page_stem: str, meta: dict, body: str) -> list[dict]:
    prompt = ENTITY_CLASSIFICATION_PROMPT.format(content=body[:2000])
    raw = call_llm(prompt)
    examples = parse_json_response(raw)
    return [
        {
            "messages": [
                {
                    "role": "user",
                    "content": f'In this sentence: "{item["text"]}"\nWhat type of entity is "{item["entity"]}"?',
                },
                {
                    "role": "assistant",
                    "content": f'"{item["entity"]}" is a **{item["label"]}**.',
                },
            ],
            "metadata": {
                "type": "entity_classification",
                "entity": item["entity"],
                "label": item["label"],
                "source_page": page_stem,
            },
        }
        for item in examples
        if "entity" in item and "label" in item
    ]


@app.command()
def main(
    output_dir: str = typer.Option("./datasets", "--output-dir", "-o"),
    samples: int = typer.Option(200, "--samples", "-n", help="Target number of examples"),
    gen_type: str = typer.Option("all", "--type", "-t", help="qa | cot | entity | all"),
    page_types: str = typer.Option("concept,entity,source", "--page-types", help="Comma-separated page types to use"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Generate synthetic training data from the wiki knowledge base."""
    ensure_dirs()
    random.seed(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    allowed_types = [t.strip() for t in page_types.split(",")]
    pages = load_wiki_pages(page_types=allowed_types)

    if not pages:
        console.print("[red]No wiki pages found. Run `make ingest` first.[/red]")
        raise typer.Exit(1)

    console.print(f"Loaded {len(pages)} pages. Generating up to {samples} examples...")

    random.shuffle(pages)
    all_examples: list[dict] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Generating...", total=min(len(pages), samples // 3 + 1))

        for stem, meta, body in pages:
            if len(all_examples) >= samples:
                break

            try:
                if gen_type in ("qa", "all"):
                    all_examples.extend(generate_qa_pairs(stem, meta, body, n=3))
                if gen_type in ("cot", "all"):
                    all_examples.extend(generate_cot_examples(stem, meta, body, n=2))
                if gen_type in ("entity", "all"):
                    all_examples.extend(generate_entity_examples(stem, meta, body))
            except Exception as exc:
                console.print(f"[yellow]Skipped {stem}: {exc}[/yellow]")

            progress.advance(task)

    # Trim to requested sample count
    all_examples = all_examples[:samples]

    out_path = out_dir / f"synthetic_{today_str()}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for ex in all_examples:
            f.write(json.dumps(ex) + "\n")

    console.print(f"\n[bold green]Generated {len(all_examples)} examples → {out_path}[/bold green]")

    # Summary stats
    types: dict[str, int] = {}
    for ex in all_examples:
        t = ex.get("metadata", {}).get("type", "unknown")
        types[t] = types.get(t, 0) + 1
    for t, n in types.items():
        console.print(f"  {t}: {n}")


if __name__ == "__main__":
    app()
