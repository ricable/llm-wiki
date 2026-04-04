.PHONY: setup install ingest ingest-dir query query-global query-save lint watch \
        lightrag-server qmd-index research synthetic-data \
        profile-mac profile-gpu profile-lowend \
        clean-graph clean test fmt help

VAULT_ROOT ?= ./obsidian-vault
PYTHON     := .venv/bin/python
Q          ?= ""
FILE       ?= ""
DIR        ?= ""
MODE       ?= hybrid
SAMPLES    ?= 200

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-22s\033[0m %s\n", $$1, $$2}'

# ── Phase 1 — Foundation ──────────────────────────────────────────────────────

setup: ## Bootstrap environment (run once)
	bash setup.sh

install: ## Install Python dependencies
	uv pip install -e ".[dev]"

# ── Phase 3/4 — Ingest Pipeline ───────────────────────────────────────────────

ingest: ## Ingest a file: make ingest FILE=path/to/doc.pdf
	$(PYTHON) -m src.ingest $(FILE)

ingest-dir: ## Ingest a directory: make ingest-dir DIR=obsidian-vault/01_raw/pdf/
	$(PYTHON) -m src.ingest --dir $(DIR)

ingest-force: ## Force re-ingest all (ignore hash state)
	$(PYTHON) -m src.ingest --force

# ── Phase 6/7 — Search + Query ────────────────────────────────────────────────

qmd-index: ## Phase 6: Index vault with QMD for hybrid search (BM25+vector+HyDE)
	qmd collection add $(VAULT_ROOT)/01_raw --name raw || true
	qmd collection add $(VAULT_ROOT)/02_wiki --name wiki || true
	qmd embed --chunk-strategy auto

query: ## Query the knowledge base: make query Q="what is GraphRAG?"
	$(PYTHON) -m src.query "$(Q)" --mode $(MODE)

query-global: ## Global synthesis query: make query-global Q="summarize all entities"
	$(PYTHON) -m src.query "$(Q)" --mode global

query-save: ## Query and write answer to wiki: make query-save Q="..."
	$(PYTHON) -m src.query "$(Q)" --mode $(MODE) --save

# ── Phase 2 — Continuous Ingest ───────────────────────────────────────────────

watch: ## Watch 01_raw/ for new files and auto-ingest
	$(PYTHON) -m src.watch --vault $(VAULT_ROOT)/01_raw

lightrag-server: ## Start LightRAG API server on :9621
	lightrag-server --port 9621 --working-dir $(VAULT_ROOT)/03_graph/lightrag_storage

# ── Phase 8 — Lint / Health ───────────────────────────────────────────────────

lint: ## Run vault health checks → 02_wiki/maps/lint-report.md
	$(PYTHON) -m src.lint \
	  --vault $(VAULT_ROOT)/02_wiki \
	  --output $(VAULT_ROOT)/02_wiki/maps/lint-report.md

lint-full: ## Lint with LLM contradiction check (slow)
	$(PYTHON) -m src.lint \
	  --vault $(VAULT_ROOT)/02_wiki \
	  --output $(VAULT_ROOT)/02_wiki/maps/lint-report.md \
	  --contradictions

# ── Phase 9 — Scale backends ──────────────────────────────────────────────────

backend-status: ## Show current graph backend stats
	$(PYTHON) -c "import asyncio; from src.backends import get_backend; b=get_backend(); print(asyncio.run(b.get_stats()))"

install-duckdb: ## Install DuckDB backend (100–1k docs)
	uv pip install duckdb

install-neo4j: ## Install Neo4j backend (1k–10k docs)
	uv pip install neo4j

# ── Phase 10 — Hardware profiles ─────────────────────────────────────────────

profile-mac: ## Apply Mac M-series performance profile (Ollama + nomic)
	@echo "Applying Mac M-series profile..."
	@sed -i.bak \
	  -e 's/^EMBEDDING_PROVIDER=.*/EMBEDDING_PROVIDER=ollama/' \
	  -e 's/^EMBEDDING_MODEL=.*/EMBEDDING_MODEL=nomic-embed-text/' \
	  -e 's/^LIGHTRAG_MAX_ASYNC=.*/LIGHTRAG_MAX_ASYNC=2/' \
	  -e 's/^LIGHTRAG_CHUNK_SIZE=.*/LIGHTRAG_CHUNK_SIZE=1200/' \
	  .env 2>/dev/null || cp .env.example .env
	@echo "Profile applied. Ensure Ollama is running: ollama pull nomic-embed-text"

profile-gpu: ## Apply GPU server profile (bge-m3 + high concurrency)
	@echo "Applying GPU profile..."
	@sed -i.bak \
	  -e 's/^EMBEDDING_PROVIDER=.*/EMBEDDING_PROVIDER=openai/' \
	  -e 's/^EMBEDDING_MODEL=.*/EMBEDDING_MODEL=BAAI\/bge-m3/' \
	  -e 's/^LIGHTRAG_MAX_ASYNC=.*/LIGHTRAG_MAX_ASYNC=16/' \
	  -e 's/^LIGHTRAG_CHUNK_SIZE=.*/LIGHTRAG_CHUNK_SIZE=2048/' \
	  .env 2>/dev/null || cp .env.example .env
	@echo "Profile applied. Install: uv pip install '.[gpu]'"

profile-lowend: ## Apply low-end profile (nomic + low concurrency)
	@echo "Applying low-end profile..."
	@sed -i.bak \
	  -e 's/^EMBEDDING_PROVIDER=.*/EMBEDDING_PROVIDER=ollama/' \
	  -e 's/^EMBEDDING_MODEL=.*/EMBEDDING_MODEL=nomic-embed-text/' \
	  -e 's/^LIGHTRAG_MAX_ASYNC=.*/LIGHTRAG_MAX_ASYNC=1/' \
	  -e 's/^LIGHTRAG_CHUNK_SIZE=.*/LIGHTRAG_CHUNK_SIZE=512/' \
	  .env 2>/dev/null || cp .env.example .env
	@echo "Profile applied. Ensure Ollama is running: ollama pull nomic-embed-text"

# ── Phase 11 — Future ─────────────────────────────────────────────────────────

research: ## Run autonomous research agent (requires ENABLE_RESEARCH_AGENT=true)
	$(PYTHON) -m src.research_agent

research-dry: ## Identify knowledge gaps without writing pages
	$(PYTHON) -m src.research_agent --dry-run

synthetic-data: ## Generate synthetic training data from wiki (Phase 11.1)
	$(PYTHON) scripts/generate_synthetic_data.py --samples $(SAMPLES)

synthetic-qa: ## Generate Q&A pairs only
	$(PYTHON) scripts/generate_synthetic_data.py --type qa --samples $(SAMPLES)

synthetic-cot: ## Generate chain-of-thought examples only
	$(PYTHON) scripts/generate_synthetic_data.py --type cot --samples $(SAMPLES)

# ── Status ────────────────────────────────────────────────────────────────────

status: ## Show knowledge base stats
	$(PYTHON) -m src.cli status

# ── Dev ───────────────────────────────────────────────────────────────────────

test: ## Run tests
	.venv/bin/pytest tests/ -v

fmt: ## Format and lint code
	.venv/bin/ruff format src/ scripts/ tests/ 2>/dev/null || true
	.venv/bin/ruff check --fix src/ scripts/ tests/ 2>/dev/null || true

clean-graph: ## Wipe LightRAG graph storage (destructive!)
	@read -p "Delete graph storage? [y/N] " confirm && [ "$$confirm" = "y" ] || exit 1
	rm -rf $(VAULT_ROOT)/03_graph/lightrag_storage/*

clean: ## Clean build artifacts
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -f .env.bak
