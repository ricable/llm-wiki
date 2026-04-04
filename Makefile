.PHONY: setup install ingest query lint lightrag-server watch clean help

VAULT_ROOT ?= ./obsidian-vault
PYTHON := .venv/bin/python
Q ?= ""
FILE ?= ""
MODE ?= hybrid

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

setup: ## Bootstrap environment (run once)
	bash setup.sh

install: ## Install Python dependencies
	uv pip install -e ".[dev]"

ingest: ## Ingest a file: make ingest FILE=path/to/doc.pdf
	$(PYTHON) -m src.ingest $(FILE)

ingest-dir: ## Ingest all files in a directory: make ingest-dir DIR=path/
	$(PYTHON) -m src.ingest --dir $(DIR)

query: ## Query the knowledge base: make query Q="what is GraphRAG?"
	$(PYTHON) -m src.query "$(Q)" --mode $(MODE)

query-global: ## Global synthesis query: make query-global Q="summarize all entities"
	$(PYTHON) -m src.query "$(Q)" --mode global

lint: ## Run vault health checks and generate lint report
	$(PYTHON) -m src.lint --vault $(VAULT_ROOT) --output $(VAULT_ROOT)/02_wiki/maps/lint-report.md

watch: ## Watch 01_raw/ for new files and auto-ingest
	$(PYTHON) -m src.watch --vault $(VAULT_ROOT)

lightrag-server: ## Start LightRAG API server
	lightrag-server --port 9621 --working-dir $(VAULT_ROOT)/03_graph/lightrag_storage

qmd-index: ## Index vault with QMD for hybrid search
	qmd collection add $(VAULT_ROOT)/01_raw --name raw || true
	qmd collection add $(VAULT_ROOT)/02_wiki --name wiki || true
	qmd embed --chunk-strategy auto

clean-graph: ## Wipe LightRAG graph storage (destructive!)
	@read -p "Delete graph storage? [y/N] " confirm && [ "$$confirm" = "y" ] || exit 1
	rm -rf $(VAULT_ROOT)/03_graph/lightrag_storage/*

clean: ## Clean build artifacts
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

test: ## Run tests
	.venv/bin/pytest tests/ -v

fmt: ## Format code
	.venv/bin/ruff format src/ tests/
	.venv/bin/ruff check --fix src/ tests/
