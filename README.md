# llm-wiki

A local-first, graph-native persistent knowledge system powered by **LightRAG** + **RAG-Anything** + **Claude**.

Knowledge is compiled at ingest time, not reconstructed at query time.

---

## Architecture

```
Raw Input (web clips, PDFs, markdown)
    ↓
RAG-Anything  — multimodal parsing
    ↓
LightRAG      — entity extraction + knowledge graph
    ↓
LLM Librarian — synthesis → structured wiki pages
    ↓
Obsidian Vault (02_wiki/) — compiled knowledge base
```

---

## Quick Start

```bash
# 1. Bootstrap
bash setup.sh

# 2. Add API key
echo "ANTHROPIC_API_KEY=sk-ant-..." >> .env

# 3. Drop a file to ingest
cp my-article.pdf obsidian-vault/01_raw/pdf/

# 4. Ingest it
make ingest FILE=obsidian-vault/01_raw/pdf/my-article.pdf

# 5. Query
make query Q="What are the key ideas in this article?"
```

---

## Commands

| Command | Description |
|---------|-------------|
| `make setup` | Bootstrap environment (run once) |
| `make ingest FILE=path` | Ingest a single file |
| `make ingest` | Ingest all files in `01_raw/` |
| `make query Q="..."` | Hybrid graph + search query |
| `make query-global Q="..."` | Thematic synthesis query |
| `make watch` | Auto-ingest on file creation |
| `make lint` | Vault health report |
| `make lightrag-server` | Start LightRAG API on :9621 |
| `make qmd-index` | Index vault for hybrid search |
| `llm-wiki status` | Show knowledge base stats |

---

## Vault Structure

```
obsidian-vault/
├── 00_meta/          # System: index, log, schema
├── 01_raw/           # Immutable sources
│   ├── sources/      # Web clips
│   ├── pdf/
│   ├── github/
│   └── assets/
├── 02_wiki/          # Compiled knowledge
│   ├── concepts/     # Evolving concept definitions
│   ├── entities/     # Named entities (people, tools, papers)
│   ├── sources/      # Per-source compiled summaries
│   ├── syntheses/    # Query answers
│   └── maps/         # Lint reports
└── 03_graph/         # LightRAG knowledge graph
```

---

## Query Modes

| Mode | Use Case |
|------|----------|
| `hybrid` (default) | Balanced: entity + semantic |
| `local` | Entity/relation focused |
| `global` | Thematic, cross-document synthesis |
| `naive` | Simple chunk retrieval |

---

## Configuration

Copy `.env.example` to `.env` and set:

```env
ANTHROPIC_API_KEY=sk-ant-...
EMBEDDING_PROVIDER=openai          # or: ollama
EMBEDDING_MODEL=text-embedding-3-small
ANTHROPIC_MODEL=claude-sonnet-4-6
```

**Hardware profiles:**

| Setup | Recommended config |
|-------|--------------------|
| Mac M-series | `EMBEDDING_PROVIDER=ollama`, `EMBEDDING_MODEL=nomic-embed-text` |
| GPU server | `EMBEDDING_MODEL=BAAI/bge-m3` |
| Low-end | `EMBEDDING_MODEL=nomic-embed-text` |

---

## Obsidian Integration

1. Open `obsidian-vault/` as an Obsidian vault
2. Enable **Dataview** and **Graph View** plugins
3. Import `clipper-template.json` into Obsidian Web Clipper
4. Clips land in `01_raw/sources/` — run `make watch` for auto-ingest

---

## Scale

| Scale | Docs | Strategy |
|-------|------|----------|
| Small | < 100 | Markdown only |
| Medium | 100–1k | DuckDB backend |
| Large | 1k–10k | Neo4j backend |

---

## License

MIT
