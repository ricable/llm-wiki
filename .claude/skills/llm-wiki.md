# llm-wiki — Obsidian RAG Librarian Skill

## When to apply this skill

Apply this skill whenever the user asks to:
- Ingest a document, PDF, web clip, or GitHub repo into the knowledge base
- Query, search, or synthesize from the knowledge base
- Add, update, or cross-reference wiki pages (concepts, entities, syntheses)
- Run lint, health checks, or vault reports
- Switch between cloud (Anthropic) and local (Ollama/Gemma 4) model modes
- Set up or troubleshoot the local pipeline
- Scaffold new vault content or maintain the Obsidian vault structure

Do NOT apply for: general markdown editing, unrelated code tasks, non-KB Obsidian notes.

---

## System overview

**llm-wiki** is a local-first, graph-native knowledge base system.

```
Raw content → LightRAG graph → LLM librarian → Obsidian wiki pages
```

**Four pipeline stages:**
1. **Ingest** — Parse raw files (PDF, markdown, images) via RAG-Anything → insert into LightRAG graph
2. **Compile** — LLM librarian agent synthesizes source/concept/entity wiki pages in `02_wiki/`
3. **Query** — Graph traversal (LightRAG) + hybrid search (QMD) → LLM synthesis → answer
4. **Lint** — Vault health check: dead wikilinks, orphan pages, missing sources → lint report

**Two provider modes:**

| Mode | LLM | Embeddings | Keys needed |
|------|-----|------------|-------------|
| Cloud | Anthropic Claude | OpenAI | `ANTHROPIC_API_KEY` |
| Local | Ollama (Gemma 4 27B) | Ollama bge-m3 | none |

---

## Directory map

```
obsidian-vault/
├── 00_meta/        ← index.md, log.md, schema.md, .ingest_state.json
├── 01_raw/         ← IMMUTABLE source files (never edit)
│   ├── sources/    ← web clips (.md)
│   ├── pdf/        ← PDF documents
│   ├── github/     ← GitHub repo snapshots
│   └── assets/     ← images, attachments
├── 02_wiki/        ← COMPILED knowledge (LLM-generated)
│   ├── concepts/   ← evolving concept definitions
│   ├── entities/   ← named entities (people, tools, orgs, papers)
│   ├── sources/    ← per-source compiled summaries
│   ├── syntheses/  ← Q&A and cross-source reasoning
│   └── maps/       ← lint reports, index maps
└── 03_graph/       ← LightRAG graph storage (binary, do not edit)

src/
├── config.py         ← all config, env-driven, LLM_PROVIDER / EMBEDDING_PROVIDER
├── lightrag_setup.py ← LightRAG factory (Anthropic + Ollama + FlagEmbedding)
├── agent.py          ← LibrarianAgent (knowledge extraction + wiki synthesis)
├── ingest.py         ← ingest pipeline CLI
├── query.py          ← query CLI (graph + QMD + synthesis)
├── lint.py           ← vault health checker
├── watch.py          ← filesystem watcher
└── utils.py          ← shared markdown/frontmatter helpers
```

---

## Task runner (just)

All operations use `just` — never `make`. The justfile is the canonical entry point.

```bash
just                    # list all recipes
just check-tools        # verify just, uv, ollama installed
just setup              # bootstrap venv + deps (run once)
just init-env           # create .env from .env.example
```

### Local model setup (one-time)
```bash
just install-local      # install openai package for Ollama compat API
just ollama-serve       # start Ollama if not running
just pull-models        # pull gemma4:27b + bge-m3
just check-ollama       # verify Ollama reachable
just model-info         # show pulled model details
```

### Ingest
```bash
just ingest file=obsidian-vault/01_raw/sources/article.md   # cloud
just ingest-local file=obsidian-vault/01_raw/pdf/paper.pdf  # local
just ingest-all                                              # all raw/, cloud
just ingest-all-local                                        # all raw/, local
just force-ingest file=<path>                                # re-ingest unchanged
```

### Query
```bash
just query q="What is GraphRAG?"                      # cloud, hybrid mode
just query-local q="Summarize knowledge graph papers"  # local, hybrid mode
just query-global q="All entities related to LLMs"    # thematic synthesis
just query-save q="How does LightRAG differ from..."  # save answer to wiki
just query-fast q="quick lookup"                      # BM25 only, no graph
```

### Vault management
```bash
just lint           # health check → 02_wiki/maps/lint-report.md
just watch          # auto-ingest new files in 01_raw/
just watch-local    # same, local models
just stats          # file counts per vault section
```

### Dev
```bash
just test           # pytest
just fmt            # ruff format + lint
just clean          # remove __pycache__
just clean-graph    # wipe graph (prompts for confirmation)
```

---

## Model configuration

### Local mode (fully air-gapped)
Set in `.env` or prefix commands via just's env injection:

```dotenv
LLM_PROVIDER=ollama
LOCAL_LLM_MODEL=gemma4:27b        # Gemma 4 26B A4B MoE, best open-weight Apr 2026
EMBEDDING_PROVIDER=ollama
LOCAL_EMBED_MODEL=bge-m3          # BAAI/bge-m3, best open-source embed Apr 2026
EMBEDDING_DIM=1024                # bge-m3 output dimension
OLLAMA_BASE_URL=http://localhost:11434
```

### Cloud mode (default)
```dotenv
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-sonnet-4-6
EMBEDDING_PROVIDER=openai
EMBEDDING_MODEL=text-embedding-3-small
```

### GPU-direct embeddings (no Ollama, requires CUDA/MPS)
```dotenv
EMBEDDING_PROVIDER=huggingface
LOCAL_EMBED_MODEL=BAAI/bge-m3     # downloaded from HuggingFace on first use
```
Install: `just install-gpu`

---

## Agent behavior rules

When acting as the librarian:

1. **Never edit `01_raw/`** — that layer is immutable
2. **Always use `[[WikiLinks]]`** for cross-references in wiki pages
3. **Canonical slugs** — entity names must be consistent across all pages
4. **Source every claim** — wiki pages must reference their source file
5. **Update, don't replace** — preserve existing content when updating pages
6. **Log everything** — all ingest operations append to `00_meta/log.md`
7. **Update the index** — `00_meta/index.md` must reflect all ingested sources

---

## Wiki page frontmatter

All pages in `02_wiki/` require:

```yaml
---
title: string
type: source | concept | entity | synthesis | map | meta
date: YYYY-MM-DD
tags: [list]
---
```

---

## Companion patterns

### Adding a web clip
1. Save the article as `.md` to `obsidian-vault/01_raw/sources/`
2. Run `just ingest file=obsidian-vault/01_raw/sources/<filename>.md`
3. Check `02_wiki/sources/` for the compiled summary page

### Adding a PDF
1. Drop PDF into `obsidian-vault/01_raw/pdf/`
2. Run `just ingest file=obsidian-vault/01_raw/pdf/<filename>.pdf`
3. RAG-Anything handles tables, images, charts automatically

### Answering a research question
1. `just query q="<question>" m=hybrid`  — scans graph + wiki
2. If answer is valuable: `just query-save q="<question>"`  — persists to `syntheses/`

### Checking vault health
1. `just lint` — writes `02_wiki/maps/lint-report.md`
2. Fix dead wikilinks by updating entity/concept slugs
3. Orphan pages can be cross-linked or tagged for cleanup

### Switching to local models for a session
```bash
# In .env:
LLM_PROVIDER=ollama
EMBEDDING_PROVIDER=ollama

# OR use just's local- variants without changing .env:
just ingest-local file=<path>
just query-local q="<question>"
just watch-local
```

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `ollama: command not found` | Install from https://ollama.com |
| `✗ Ollama not reachable` | Run `just ollama-serve` |
| `model not found` | Run `just pull-models` |
| `ANTHROPIC_API_KEY not set` | Add key to `.env` or switch to `LLM_PROVIDER=ollama` |
| Empty query results | Run `just ingest-all` first; check `just stats` |
| Graph corruption | Run `just clean-graph` then re-ingest |
| Embedding dim mismatch | Ensure `EMBEDDING_DIM` matches model (bge-m3=1024, nomic=768) |
