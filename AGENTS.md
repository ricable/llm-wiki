# AGENTS.md — Multi-Agent System Schema

Defines all agents in the llm-wiki system, their responsibilities, interaction protocol, guardrails, and orchestration.

---

## Agent Roster

| Agent | Module | Role |
|-------|--------|------|
| **LibrarianAgent** | `src/agent.py` | Core synthesis — compiles raw content into structured wiki pages |
| **IngestOrchestrator** | `src/ingest.py` | Pipeline coordinator — sequences RAG-Anything → LightRAG → LibrarianAgent |
| **QueryAgent** | `src/query.py` | Retrieval synthesizer — answers queries using graph + search |
| **LintAgent** | `src/lint.py` | Health monitor — detects structural and semantic issues |
| **WatchAgent** | `src/watch.py` | Continuous observer — triggers ingest on new file events |
| **ResearchAgent** | `src/research_agent.py` | (Phase 11) Autonomous knowledge gap detector |

---

## Agent 1: LibrarianAgent

### Responsibilities
1. Read raw source content
2. Extract structured insights (entities, relations, concepts)
3. Update wiki pages (sources, concepts, entities)
4. Create [[WikiLinks]] for all cross-references
5. Maintain naming consistency (canonical slugs)
6. Update `00_meta/index.md` and append `00_meta/log.md`

### Ingest Protocol
```
FOR each new source:
  1. Parse via RAG-Anything (multimodal extraction)
  2. Extract entities via LightRAG (graph indexing)
  3. Create/update:
     └── 02_wiki/sources/<slug>.md
     └── 02_wiki/concepts/<slug>.md  (for each key concept)
     └── 02_wiki/entities/<slug>.md  (for each entity)
  4. Add backlinks between pages
  5. Update 00_meta/index.md with new row
  6. Append timestamped entry to 00_meta/log.md
```

### Guardrails
- **NEVER** modify files in `01_raw/` (immutable layer)
- **NEVER** invent facts — every claim must reference its source
- **ALWAYS** use `[[slug|Human Name]]` format for wiki links
- **ALWAYS** check existing page content before overwriting (update, don't replace)
- **CAP** concept updates to 8 per source; entity updates to 10 per source
- Truncate input content to 12,000 chars to prevent token overflow

### Prompts
See `src/agent.py` for: `EXTRACT_PROMPT`, `SOURCE_PAGE_PROMPT`, `CONCEPT_UPDATE_PROMPT`, `ENTITY_UPDATE_PROMPT`

### Outputs
```
ExtractionResult:
  title: str
  abstract: str
  key_concepts: list[str]
  entities: list[{name, type, description}]
  relations: list[{from, relation, to}]
  tags: list[str]
  insights: str
  graph_edges: list[{source, relation, target}]   ← Phase 4 explicit edges
```

---

## Agent 2: IngestOrchestrator

### Responsibilities
- Scan `01_raw/` for new/changed files
- Route each file through the pipeline: Parse → Index → Synthesize
- Track ingestion state (SHA-256 hash per file, stored in `00_meta/.ingest_state.json`)
- Skip unchanged files unless `--force` is passed

### Pipeline Sequence
```
ingest_file(path)
  │
  ├── 1. parse_file_raganything(path, rag)
  │      ├── .md/.txt → direct read
  │      └── .pdf/.docx/.png/... → RAG-Anything multimodal extraction
  │
  ├── 2. rag.ainsert(content)          ← LightRAG graph indexing
  │
  ├── 3. agent.process(content, filename) ← LibrarianAgent
  │
  └── 4. mark_ingested(path, state)
```

### Guardrails
- File must be in `INGESTABLE_EXTENSIONS` (see `src/config.py`)
- Skip dotfiles and `.gitkeep` files
- On RAG-Anything failure, fall back to plain text read (do NOT fail silently on error)
- On LightRAG insert warning, log but continue — don't block wiki synthesis

---

## Agent 3: QueryAgent

### Responsibilities
- Accept natural language query
- Retrieve context from two sources in parallel:
  1. LightRAG graph (entity/relation aware, multi-hop)
  2. QMD hybrid search (BM25 + vector + HyDE)
- Synthesize a grounded answer using Claude
- Optionally persist answer to `02_wiki/syntheses/`

### Query Pipeline
```
user_query
  │
  ├── query_lightrag(query, mode)
  │     └── LightRAG.aquery(mode: local|global|hybrid|naive)
  │
  ├── query_qmd(query)
  │     └── qmd search [--collection wiki] [--collection raw]
  │
  ├── synthesize_answer(query, combined_context)
  │     └── Claude: SYNTHESIS_PROMPT
  │
  └── (optional) write_answer_to_wiki(query, answer)
        └── 02_wiki/syntheses/YYYY-MM-DD-<slug>.md
```

### Query Modes
| Mode | Use When |
|------|----------|
| `hybrid` | Default — entity + semantic (best for most questions) |
| `local` | Entity/relation questions ("What is X?", "Who does Y work for?") |
| `global` | Thematic questions ("Summarize all work on X") |
| `naive` | Simple lookup, no graph traversal |

### Guardrails
- Answer must be grounded in retrieved context only
- If context is empty, report "knowledge base not yet populated" — do NOT hallucinate
- Context is capped at 8,000 chars before passing to synthesis

---

## Agent 4: LintAgent

### Responsibilities
- Scan all wiki pages and build a link graph
- Detect structural issues: orphan pages, broken links, outdated pages
- Detect semantic issues: contradictions (optional LLM check)
- Output `02_wiki/maps/lint-report.md`

### Checks
| Check | Method | Threshold |
|-------|--------|-----------|
| Orphan pages | Incoming link count == 0 | Exclude: index, log, schema, lint-report |
| Broken links | `[[target]]` not in page index | Any |
| Outdated pages | `updated` frontmatter > N days ago | Default: 90 days |
| Contradictions | LLM scan of concept pages | Optional flag `--contradictions` |

### Guardrails
- Lint is read-only — never modifies wiki pages
- LLM contradiction check is opt-in (expensive)
- Cap contradiction check to 20 concept pages to control cost

---

## Agent 5: WatchAgent

### Responsibilities
- Monitor `01_raw/` (or custom directory) for filesystem events
- On `FileCreated` or `FileModified`: enqueue the path
- Process queue asynchronously via `IngestOrchestrator`
- Run indefinitely until interrupted (Ctrl+C)

### Guardrails
- Only enqueue files with supported extensions
- Ignore dotfiles
- Uses `asyncio.Queue` + `watchdog.Observer` (thread-safe handoff)

---

## Agent 6: ResearchAgent (Phase 11 — Autonomous)

See `src/research_agent.py`.

### Responsibilities
1. Identify knowledge gaps (orphan concepts, under-linked entities)
2. Generate targeted research queries
3. Optionally fetch external sources (web search)
4. Synthesize findings and update wiki
5. Auto-generate hypothesis pages in `02_wiki/syntheses/`

### Guardrails
- Must have explicit `ENABLE_RESEARCH_AGENT=true` in `.env` to run
- All fetched sources are written to `01_raw/sources/` first (immutable raw layer preserved)
- Limit external queries to 5 per run to control cost
- All auto-generated pages are tagged `auto-generated: true` in frontmatter

---

## Agent Interaction Protocol

```
┌────────────────────────────────────────────────────────────┐
│  IngestOrchestrator                                        │
│  ┌──────────┐   ┌─────────────┐   ┌─────────────────────┐ │
│  │RAGAnything│→ │  LightRAG   │ → │  LibrarianAgent     │ │
│  │  parse   │   │  ainsert()  │   │  synthesize + write │ │
│  └──────────┘   └─────────────┘   └─────────────────────┘ │
└────────────────────────────────────────────────────────────┘
         ↑                                        ↓
  WatchAgent                              02_wiki/ pages
  (triggers)                                      ↓
                                          QueryAgent reads
                                          LintAgent scans
```

---

## Shared Conventions

### Frontmatter (required on all wiki pages)
```yaml
title: string
type: source | concept | entity | synthesis | map | meta
date: YYYY-MM-DD
updated: YYYY-MM-DD
tags: [list]
```

### Canonical Naming
- All wiki page filenames use `slugify(name)`: lowercase, hyphens, no special chars
- Entity names in wiki text use the display form: `[[hkuds|HKUDS]]`
- Concept names follow the same pattern: `[[graph-rag|GraphRAG]]`

### Log Format
Every agent action is appended to `00_meta/log.md`:
```
## 2026-04-04T21:00:00Z — <Event Name>
- Details line 1
- Details line 2
```

---

## Testing Agents

```bash
# Unit test the librarian agent with a fixture document
pytest tests/test_agent.py -v

# Integration test full ingest pipeline
pytest tests/test_ingest.py -v

# Test query retrieval
pytest tests/test_query.py -v
```

See `tests/` directory for fixture documents and mock LightRAG instances.

---

## Environment Variables (Agent-Specific)

```env
# LibrarianAgent
ANTHROPIC_API_KEY=...
ANTHROPIC_MODEL=claude-sonnet-4-6
AGENT_MAX_TOKENS=8192

# IngestOrchestrator
LIGHTRAG_MAX_ASYNC=4
LIGHTRAG_CHUNK_SIZE=1200
LIGHTRAG_CHUNK_OVERLAP=100

# ResearchAgent (Phase 11, opt-in)
ENABLE_RESEARCH_AGENT=false
RESEARCH_MAX_QUERIES_PER_RUN=5
```
