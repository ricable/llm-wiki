# llm-wiki — task runner
# Requires: https://github.com/casey/just  (cargo install just | brew install just | apt install just)

set dotenv-load := true
set shell := ["bash", "-cu"]

# ── Variables ─────────────────────────────────────────────────────────────────

vault        := env_var_or_default("VAULT_ROOT", "./obsidian-vault")
python       := ".venv/bin/python"
mode         := env_var_or_default("QUERY_MODE", "hybrid")

# Local model defaults (Ollama)
# Gemma 4 26B A4B MoE — best open-weight LLM as of Apr 2026
local_llm    := env_var_or_default("LOCAL_LLM_MODEL",   "gemma4:27b")
# BAAI/bge-m3 — best open-source embedding model as of Apr 2026
# 1024-dim, multilingual, top-ranked on MTEB; via Ollama or FlagEmbedding
local_embed  := env_var_or_default("LOCAL_EMBED_MODEL", "bge-m3")
ollama_url   := env_var_or_default("OLLAMA_BASE_URL",   "http://localhost:11434")

# ── Default: show help ────────────────────────────────────────────────────────

# List all available recipes
[private]
default:
    @just --list --unsorted

# ── Environment & bootstrap ───────────────────────────────────────────────────

# Bootstrap full environment (run once after cloning)
setup:
    bash setup.sh

# Install Python dependencies
install:
    uv pip install -e ".[dev]"

# Install GPU extras: FlagEmbedding + torch (for local bge-m3 without Ollama)
install-gpu:
    uv pip install -e ".[dev,gpu]"

# Install local-mode extras (ollama Python client)
install-local:
    uv pip install -e ".[dev,local]"

# Copy .env.example → .env if absent
init-env:
    @[ -f .env ] \
      && echo ".env already exists — skipping" \
      || (cp .env.example .env && echo "✓ Created .env — fill in your keys/URLs")

# Verify required tools are present
check-tools:
    @echo "Checking required tools..."
    @command -v uv     >/dev/null 2>&1 && echo "✓ uv"     || { echo "✗ uv     — https://github.com/astral-sh/uv";    exit 1; }
    @command -v just   >/dev/null 2>&1 && echo "✓ just"   || { echo "✗ just   — cargo install just";                  exit 1; }
    @command -v python >/dev/null 2>&1 && echo "✓ python"  || { echo "✗ python — install Python 3.11+";               exit 1; }
    @command -v ollama >/dev/null 2>&1 && echo "✓ ollama"  || echo "⚠  ollama  — not found; local mode unavailable (https://ollama.com)"

# ── Local model management ────────────────────────────────────────────────────

# Pull both LLM and embedding models via Ollama (run once per machine)
pull-models: check-ollama
    @echo "Pulling LLM: {{local_llm}} ..."
    ollama pull {{local_llm}}
    @echo "Pulling embedding: {{local_embed}} ..."
    ollama pull {{local_embed}}
    @echo "✓ Both models ready"

# Pull only the LLM model
pull-llm: check-ollama
    ollama pull {{local_llm}}

# Pull only the embedding model
pull-embed: check-ollama
    ollama pull {{local_embed}}

# List locally available Ollama models
list-models:
    ollama list

# Start Ollama server in the background (if not running)
ollama-serve:
    @pgrep -x ollama >/dev/null \
      && echo "✓ Ollama already running" \
      || (ollama serve &>/tmp/ollama.log & sleep 1 && echo "✓ Ollama started (log: /tmp/ollama.log)")

# Verify Ollama is reachable
check-ollama:
    @curl -sf {{ollama_url}}/api/tags >/dev/null \
      && echo "✓ Ollama reachable at {{ollama_url}}" \
      || { echo "✗ Ollama not reachable at {{ollama_url}}"; echo "  Run: just ollama-serve  OR  ollama serve"; exit 1; }

# Show current model info and parameters
model-info:
    @echo "=== LLM model ================================================"
    @ollama show {{local_llm}} 2>/dev/null || echo "  (not pulled — run: just pull-llm)"
    @echo ""
    @echo "=== Embedding model =========================================="
    @ollama show {{local_embed}} 2>/dev/null || echo "  (not pulled — run: just pull-embed)"

# ── Ingest (cloud — Anthropic Claude) ────────────────────────────────────────

# Ingest a single file:  just ingest file=obsidian-vault/01_raw/sources/article.md
ingest file="":
    @[ -n "{{file}}" ] || { echo "Usage: just ingest file=<path>"; exit 1; }
    {{python}} -m src.ingest "{{file}}"

# Ingest all files in a directory:  just ingest-dir dir=obsidian-vault/01_raw/pdf/
ingest-dir dir="":
    @[ -n "{{dir}}" ] || { echo "Usage: just ingest-dir dir=<path>"; exit 1; }
    {{python}} -m src.ingest --dir "{{dir}}"

# Ingest everything under 01_raw/ (skip already-ingested files)
ingest-all:
    {{python}} -m src.ingest

# Re-ingest a file even if unchanged:  just force-ingest file=<path>
force-ingest file="":
    @[ -n "{{file}}" ] || { echo "Usage: just force-ingest file=<path>"; exit 1; }
    {{python}} -m src.ingest "{{file}}" --force

# ── Ingest (local — Ollama + Gemma 4 + bge-m3) ───────────────────────────────

# Ingest a single file using fully local models (no API keys needed)
ingest-local file="":
    @[ -n "{{file}}" ] || { echo "Usage: just ingest-local file=<path>"; exit 1; }
    LLM_PROVIDER=ollama \
    EMBEDDING_PROVIDER=ollama \
    LOCAL_LLM_MODEL={{local_llm}} \
    LOCAL_EMBED_MODEL={{local_embed}} \
    OLLAMA_BASE_URL={{ollama_url}} \
    {{python}} -m src.ingest "{{file}}"

# Ingest all raw files using local models
ingest-all-local:
    LLM_PROVIDER=ollama \
    EMBEDDING_PROVIDER=ollama \
    LOCAL_LLM_MODEL={{local_llm}} \
    LOCAL_EMBED_MODEL={{local_embed}} \
    OLLAMA_BASE_URL={{ollama_url}} \
    {{python}} -m src.ingest

# Re-ingest all with local models (force)
ingest-all-local-force:
    LLM_PROVIDER=ollama \
    EMBEDDING_PROVIDER=ollama \
    LOCAL_LLM_MODEL={{local_llm}} \
    LOCAL_EMBED_MODEL={{local_embed}} \
    OLLAMA_BASE_URL={{ollama_url}} \
    {{python}} -m src.ingest --force

# Ingest a directory with local models
ingest-dir-local dir="":
    @[ -n "{{dir}}" ] || { echo "Usage: just ingest-dir-local dir=<path>"; exit 1; }
    LLM_PROVIDER=ollama \
    EMBEDDING_PROVIDER=ollama \
    LOCAL_LLM_MODEL={{local_llm}} \
    LOCAL_EMBED_MODEL={{local_embed}} \
    OLLAMA_BASE_URL={{ollama_url}} \
    {{python}} -m src.ingest --dir "{{dir}}"

# ── Query (cloud) ─────────────────────────────────────────────────────────────

# Query the knowledge base:  just query q="What is GraphRAG?"
query q="" m=mode:
    @[ -n "{{q}}" ] || { echo "Usage: just query q=\"your question\""; exit 1; }
    {{python}} -m src.query "{{q}}" --mode {{m}}

# Global thematic synthesis:  just query-global q="summarize all entities"
query-global q="":
    @[ -n "{{q}}" ] || { echo "Usage: just query-global q=\"your question\""; exit 1; }
    {{python}} -m src.query "{{q}}" --mode global

# Query and save answer as synthesis wiki page:  just query-save q="..."
query-save q="" m=mode:
    @[ -n "{{q}}" ] || { echo "Usage: just query-save q=\"your question\""; exit 1; }
    {{python}} -m src.query "{{q}}" --mode {{m}} --save

# Query without graph (QMD / keyword search only):  just query-fast q="..."
query-fast q="":
    @[ -n "{{q}}" ] || { echo "Usage: just query-fast q=\"your question\""; exit 1; }
    {{python}} -m src.query "{{q}}" --no-graph

# ── Query (local — Ollama) ────────────────────────────────────────────────────

# Query using fully local models:  just query-local q="What is GraphRAG?"
query-local q="" m=mode:
    @[ -n "{{q}}" ] || { echo "Usage: just query-local q=\"your question\""; exit 1; }
    LLM_PROVIDER=ollama \
    EMBEDDING_PROVIDER=ollama \
    LOCAL_LLM_MODEL={{local_llm}} \
    LOCAL_EMBED_MODEL={{local_embed}} \
    OLLAMA_BASE_URL={{ollama_url}} \
    {{python}} -m src.query "{{q}}" --mode {{m}}

# Local query + save to wiki
query-local-save q="" m=mode:
    @[ -n "{{q}}" ] || { echo "Usage: just query-local-save q=\"your question\""; exit 1; }
    LLM_PROVIDER=ollama \
    EMBEDDING_PROVIDER=ollama \
    LOCAL_LLM_MODEL={{local_llm}} \
    LOCAL_EMBED_MODEL={{local_embed}} \
    OLLAMA_BASE_URL={{ollama_url}} \
    {{python}} -m src.query "{{q}}" --mode {{m}} --save

# ── Vault management ──────────────────────────────────────────────────────────

# Run vault health checks and write lint report
lint:
    {{python}} -m src.lint --vault {{vault}} --output {{vault}}/02_wiki/maps/lint-report.md

# Watch 01_raw/ for new files and auto-ingest (cloud models)
watch:
    {{python}} -m src.watch --vault {{vault}}

# Watch with local models
watch-local:
    LLM_PROVIDER=ollama \
    EMBEDDING_PROVIDER=ollama \
    LOCAL_LLM_MODEL={{local_llm}} \
    LOCAL_EMBED_MODEL={{local_embed}} \
    OLLAMA_BASE_URL={{ollama_url}} \
    {{python}} -m src.watch --vault {{vault}}

# Show vault statistics
stats:
    @echo "=== llm-wiki vault stats ========================="
    @printf "  Raw files   : %s\n" "$(find {{vault}}/01_raw  -type f ! -name '.gitkeep' | wc -l)"
    @printf "  Wiki pages  : %s\n" "$(find {{vault}}/02_wiki -type f -name '*.md' ! -name '.gitkeep' | wc -l)"
    @printf "  Concepts    : %s\n" "$(find {{vault}}/02_wiki/concepts   -type f -name '*.md' | wc -l)"
    @printf "  Entities    : %s\n" "$(find {{vault}}/02_wiki/entities   -type f -name '*.md' | wc -l)"
    @printf "  Syntheses   : %s\n" "$(find {{vault}}/02_wiki/syntheses  -type f -name '*.md' | wc -l)"
    @printf "  Graph files : %s\n" "$(find {{vault}}/03_graph -type f ! -name '.gitkeep' | wc -l)"
    @echo "=================================================="

# ── Servers ───────────────────────────────────────────────────────────────────

# Start the LightRAG REST API server
lightrag-server port="9621":
    lightrag-server --port {{port}} --working-dir {{vault}}/03_graph/lightrag_storage

# ── Indexing ──────────────────────────────────────────────────────────────────

# Index vault with QMD for hybrid BM25+vector search
qmd-index:
    qmd collection add {{vault}}/01_raw  --name raw  || true
    qmd collection add {{vault}}/02_wiki --name wiki || true
    qmd embed --chunk-strategy auto

# ── Development ───────────────────────────────────────────────────────────────

# Run tests
test:
    .venv/bin/pytest tests/ -v

# Run tests with coverage report
test-cov:
    .venv/bin/pytest tests/ -v --cov=src --cov-report=term-missing

# Format + lint code (ruff)
fmt:
    .venv/bin/ruff format src/ tests/
    .venv/bin/ruff check --fix src/ tests/

# Type check with mypy
typecheck:
    .venv/bin/mypy src/ --ignore-missing-imports

# ── Maintenance ───────────────────────────────────────────────────────────────

# Clean Python build artifacts
clean:
    find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
    find . -type f -name "*.pyc" -delete
    @echo "✓ Cleaned"

# Wipe LightRAG graph storage — DESTRUCTIVE, prompts for confirmation
clean-graph:
    @read -p "Delete ALL graph storage? This cannot be undone. Type 'yes' to confirm: " c \
      && [ "$$c" = "yes" ] \
      || { echo "Aborted."; exit 1; }
    rm -rf {{vault}}/03_graph/lightrag_storage/*
    @echo "✓ Graph storage wiped."

# Reset ingest state file (forces re-ingest of all files on next run)
clean-state:
    @read -p "Reset ingest state? All files will be re-processed on next ingest. [y/N] " c \
      && [ "$$c" = "y" ] \
      || { echo "Aborted."; exit 1; }
    rm -f {{vault}}/../obsidian-vault/00_meta/.ingest_state.json 2>/dev/null || true
    rm -f obsidian-vault/00_meta/.ingest_state.json 2>/dev/null || true
    @echo "✓ Ingest state reset."
