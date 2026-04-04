"""LLM Librarian Agent — synthesizes raw content into structured wiki pages."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anthropic

from src.config import (
    CONCEPTS_DIR,
    ENTITIES_DIR,
    META_DIR,
    SOURCES_DIR,
    AgentConfig,
    agent_config,
)
from src.utils import (
    log_entry,
    now_iso,
    read_md,
    slugify,
    today_str,
    wiki_link,
    write_md,
)

# ── Prompts ───────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a librarian-compiler agent for a personal knowledge base.
Your job is to read raw content and produce structured, interconnected wiki pages.

Rules:
1. Be precise and factual — cite the source, never hallucinate.
2. Use [[WikiLinks]] for all cross-references (Obsidian syntax).
3. Every entity name should be consistent across pages.
4. Write in present tense, third person.
5. Be concise: quality > quantity.
6. Always output valid JSON when asked.
"""

EXTRACT_PROMPT = """\
Analyze the following content and extract structured knowledge.

Content:
---
{content}
---

Source metadata:
- File: {filename}
- Date: {date}

Return a JSON object with this exact schema:
{{
  "title": "short descriptive title",
  "abstract": "5-bullet summary (use markdown list)",
  "key_concepts": ["concept1", "concept2", ...],
  "entities": [
    {{"name": "Entity Name", "type": "person|org|tool|paper|dataset|concept", "description": "1-2 sentences"}}
  ],
  "relations": [
    {{"from": "EntityA", "relation": "verb phrase", "to": "EntityB"}}
  ],
  "tags": ["tag1", "tag2"],
  "insights": "2-3 sentence synthesis of key insight"
}}
"""

SOURCE_PAGE_PROMPT = """\
Write a wiki source page in markdown for the following extracted knowledge.
Use [[WikiLinks]] for cross-references. Be concise.

Title: {title}
Abstract: {abstract}
Key concepts: {concepts}
Entities: {entities}
Insights: {insights}
Source file: {filename}
Date: {date}

Format:
---
(frontmatter handled externally — do NOT include ---)

Start with a 1-sentence TL;DR, then sections:
## Abstract
## Key Insights
## Concepts
## Entities & Relations
## Source
"""

CONCEPT_UPDATE_PROMPT = """\
You are updating or creating a concept page in a knowledge base.

Concept: {concept_name}
New source evidence: {evidence}
Existing page content (if any):
---
{existing}
---

Write the updated concept page. Rules:
- Preserve existing content, add new information
- Use [[WikiLinks]] for cross-references
- Include a "## Sources" section with links to source pages
- Be precise, include examples where helpful

Do NOT include frontmatter. Start directly with content.
"""

ENTITY_UPDATE_PROMPT = """\
Update or create an entity page for: {entity_name} (type: {entity_type})
New evidence: {description}
Referenced from: [[{source_page}]]
Existing content:
---
{existing}
---

Write the updated entity page. Include:
- Type, description, key attributes
- Relations to other entities (use [[WikiLinks]])
- ## Sources section

Do NOT include frontmatter. Start directly with content.
"""


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class ExtractionResult:
    title: str
    abstract: str
    key_concepts: list[str]
    entities: list[dict[str, str]]
    relations: list[dict[str, str]]
    tags: list[str]
    insights: str
    source_filename: str
    source_date: str
    graph_edges: list[dict[str, str]] = None  # explicit Phase 4 edge output

    def __post_init__(self):
        if self.graph_edges is None:
            # Derive graph edges from relations for explicit surfacing
            self.graph_edges = [
                {"source": r.get("from", ""), "relation": r.get("relation", ""), "target": r.get("to", "")}
                for r in self.relations
                if r.get("from") and r.get("to")
            ]

    @classmethod
    def from_dict(cls, d: dict[str, Any], filename: str, date: str) -> "ExtractionResult":
        return cls(
            title=d.get("title", "Untitled"),
            abstract=d.get("abstract", ""),
            key_concepts=d.get("key_concepts", []),
            entities=d.get("entities", []),
            relations=d.get("relations", []),
            tags=d.get("tags", []),
            insights=d.get("insights", ""),
            source_filename=filename,
            source_date=date,
        )


# ── Agent class ───────────────────────────────────────────────────────────────

class LibrarianAgent:
    def __init__(self, config: AgentConfig | None = None):
        self.config = config or agent_config
        self.client = anthropic.Anthropic(api_key=self.config.api_key or os.getenv("ANTHROPIC_API_KEY", ""))
        self.log_path = META_DIR / "log.md"
        self.index_path = META_DIR / "index.md"

    def _call(self, prompt: str, system: str | None = None) -> str:
        response = self.client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            system=system or SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()

    def extract_knowledge(self, content: str, filename: str) -> ExtractionResult:
        """Phase 1: Extract structured knowledge from raw content."""
        prompt = EXTRACT_PROMPT.format(
            content=content[:12000],  # guard against token overflow
            filename=filename,
            date=today_str(),
        )
        raw = self._call(prompt)

        # Strip markdown code fences if present
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Fallback: minimal extraction
            data = {
                "title": Path(filename).stem,
                "abstract": content[:500],
                "key_concepts": [],
                "entities": [],
                "relations": [],
                "tags": [],
                "insights": "",
            }
        return ExtractionResult.from_dict(data, filename, today_str())

    def write_source_page(self, result: ExtractionResult) -> Path:
        """Phase 2: Create/update 02_wiki/sources/<slug>.md"""
        slug = slugify(result.title)
        source_page_path = SOURCES_DIR / f"{slug}.md"

        body = self._call(
            SOURCE_PAGE_PROMPT.format(
                title=result.title,
                abstract=result.abstract,
                concepts=", ".join(result.key_concepts),
                entities=json.dumps(result.entities, indent=2),
                insights=result.insights,
                filename=result.source_filename,
                date=result.source_date,
            )
        )

        meta = {
            "title": result.title,
            "date": result.source_date,
            "source_file": result.source_filename,
            "tags": result.tags + ["source"],
            "type": "source",
        }
        write_md(source_page_path, meta, body)
        return source_page_path

    def update_concept_page(self, concept: str, evidence: str, source_slug: str) -> Path:
        """Phase 3: Create/update 02_wiki/concepts/<slug>.md"""
        slug = slugify(concept)
        concept_path = CONCEPTS_DIR / f"{slug}.md"
        _, existing = read_md(concept_path)

        body = self._call(
            CONCEPT_UPDATE_PROMPT.format(
                concept_name=concept,
                evidence=evidence,
                existing=existing or "(new page)",
            )
        )

        meta = {
            "title": concept,
            "tags": ["concept"],
            "type": "concept",
            "updated": today_str(),
        }
        write_md(concept_path, meta, body)
        return concept_path

    def update_entity_page(self, entity: dict[str, str], source_slug: str) -> Path:
        """Phase 3: Create/update 02_wiki/entities/<slug>.md"""
        name = entity["name"]
        slug = slugify(name)
        entity_path = ENTITIES_DIR / f"{slug}.md"
        _, existing = read_md(entity_path)

        body = self._call(
            ENTITY_UPDATE_PROMPT.format(
                entity_name=name,
                entity_type=entity.get("type", "unknown"),
                description=entity.get("description", ""),
                source_page=source_slug,
                existing=existing or "(new page)",
            )
        )

        meta = {
            "title": name,
            "entity_type": entity.get("type", "unknown"),
            "tags": ["entity", entity.get("type", "unknown")],
            "type": "entity",
            "updated": today_str(),
        }
        write_md(entity_path, meta, body)
        return entity_path

    def update_index(self, result: ExtractionResult, source_path: Path) -> None:
        """Append the new source to 00_meta/index.md"""
        _, existing = read_md(self.index_path)
        if not existing:
            existing = "# Knowledge Index\n\n| Date | Title | Tags |\n|------|-------|------|\n"
        tags_str = ", ".join(result.tags[:5])
        row = f"| {result.source_date} | {wiki_link(result.title, source_path)} | {tags_str} |\n"
        write_md(self.index_path, {"title": "Knowledge Index", "type": "meta"}, existing + row)

    def process(self, content: str, filename: str) -> dict[str, Any]:
        """
        Full ingest protocol:
        1. Extract → 2. Source page → 3. Concept pages → 4. Entity pages → 5. Index + log
        Returns dict of created/updated paths.
        """
        print(f"  [agent] extracting knowledge from {filename}...")
        result = self.extract_knowledge(content, filename)

        print(f"  [agent] writing source page: {result.title}")
        source_path = self.write_source_page(result)
        source_slug = source_path.stem

        concept_paths = []
        for concept in result.key_concepts[:8]:  # cap to avoid rate limits
            print(f"  [agent] updating concept: {concept}")
            p = self.update_concept_page(concept, result.insights, source_slug)
            concept_paths.append(p)

        entity_paths = []
        for entity in result.entities[:10]:
            print(f"  [agent] updating entity: {entity['name']}")
            p = self.update_entity_page(entity, source_slug)
            entity_paths.append(p)

        self.update_index(result, source_path)

        log_entry(
            self.log_path,
            event=f"Ingested: {result.title}",
            details=(
                f"- Source: `{filename}`\n"
                f"- Wiki page: {wiki_link(result.title, source_path)}\n"
                f"- Concepts updated: {len(concept_paths)}\n"
                f"- Entities updated: {len(entity_paths)}\n"
                f"- Graph edges: {len(result.graph_edges)}\n"
                f"- Tags: {', '.join(result.tags)}\n"
            ),
        )

        return {
            "title": result.title,
            "source_page": source_path,
            "concept_pages": concept_paths,
            "entity_pages": entity_paths,
            "graph_edges": result.graph_edges,  # explicit Phase 4 edge output
            "extraction": result,
        }
