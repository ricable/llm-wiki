# CLAUDE.md — LLM Wiki Agent Schema

This file defines how Claude Code and any AI agent should operate within this repository.

---

## Project Overview

**llm-wiki** is a local-first, graph-native knowledge system.

- Raw content lands in `obsidian-vault/01_raw/`
- The pipeline parses, extracts entities, and synthesizes wiki pages in `obsidian-vault/02_wiki/`
- The knowledge graph is stored in `obsidian-vault/03_graph/`
- The LLM acts as a "librarian compiler" — knowledge is compiled at ingest time, not query time

---

## Directory Map

```
obsidian-vault/
├── 00_meta/      ← index, log, schema (system files)
├── 01_raw/       ← IMMUTABLE source files (web clips, PDFs, etc.)
│   ├── sources/  ← web clips (.md)
│   ├── pdf/      ← PDF documents
│   ├── github/   ← GitHub repo snapshots
│   └── assets/   ← images, attachments
├── 02_wiki/      ← COMPILED knowledge (wiki pages)
│   ├── concepts/ ← evolving concept definitions
│   ├── entities/ ← named entities (people, tools, orgs, papers)
│   ├── sources/  ← per-source compiled summaries
│   ├── syntheses/← query answers and cross-source reasoning
│   └── maps/     ← lint reports, index maps
├── 03_graph/     ← LightRAG graph storage (binary, do not edit manually)
└── .mcp/         ← MCP server config

src/
├── config.py       ← all configuration, loaded from .env
├── lightrag_setup.py ← LightRAG instance factory
├── agent.py        ← LLM Librarian Agent (synthesis → wiki pages)
├── ingest.py       ← ingest pipeline CLI (RAG-Anything + LightRAG + Agent)
├── query.py        ← query CLI (graph + QMD search + synthesis)
├── lint.py         ← vault health checker
├── watch.py        ← filesystem watcher for continuous ingest
├── cli.py          ← unified CLI entry point
└── utils.py        ← shared markdown/frontmatter utilities
```

---

## Core Commands

```bash
# Ingest a single file
make ingest FILE=obsidian-vault/01_raw/sources/some-article.md

# Ingest everything in 01_raw/
make ingest

# Query
make query Q="What is GraphRAG and how does it differ from naive RAG?"
make query-global Q="Summarize all entities related to knowledge graphs"

# Continuous watch
make watch

# Vault health
make lint

# Start LightRAG API server
make lightrag-server

# Index for search
make qmd-index
```

---

## Agent Behavior Rules

When acting as the librarian agent:

1. **Never edit files in `01_raw/`** — the raw layer is immutable
2. **Always use `[[WikiLinks]]`** for cross-references in wiki pages
3. **Consistency**: entity names must match across all pages (use canonical slug)
4. **Source every claim**: wiki pages must reference their source file
5. **Update, don't replace**: when updating concept/entity pages, preserve existing content
6. **Log everything**: all ingest operations must append to `00_meta/log.md`
7. **Update the index**: `00_meta/index.md` must reflect all ingested sources

---

## Environment

- Python 3.11+, managed with `uv`
- Key packages: `lightrag-hku`, `raganything`, `anthropic`, `typer`, `rich`
- Config: `.env` file (copy from `.env.example`)
- Required env vars: `ANTHROPIC_API_KEY`

---

## Page Frontmatter

All wiki pages use YAML frontmatter. Required fields:

```yaml
title: string
type: source|concept|entity|synthesis|map|meta
date: YYYY-MM-DD
tags: [list]
```

---

## Adding New Features

- New pipeline stages go in `src/`
- New CLI commands register in `src/cli.py`
- Configuration belongs in `src/config.py` with `.env` override
- Tests go in `tests/`
