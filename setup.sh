#!/usr/bin/env bash
# setup.sh — bootstrap the llm-wiki environment
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== llm-wiki setup ==="

# 1. Install uv if not present
if ! command -v uv &>/dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# 2. Create virtual environment
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    uv venv --python 3.11
fi

source .venv/bin/activate

# 3. Install dependencies
echo "Installing Python dependencies..."
uv pip install -e ".[dev]"

# 4. Copy .env if not present
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo ""
    echo "IMPORTANT: Edit .env and add your ANTHROPIC_API_KEY before running the system."
fi

# 5. Ensure vault directories exist
echo "Ensuring vault structure..."
mkdir -p obsidian-vault/{00_meta,"01_raw/sources","01_raw/pdf","01_raw/github","01_raw/assets","02_wiki/concepts","02_wiki/entities","02_wiki/sources","02_wiki/syntheses","02_wiki/maps","03_graph/lightrag_storage",".mcp"}

# 6. Create gitkeep files for empty dirs
for dir in \
    obsidian-vault/01_raw/sources \
    obsidian-vault/01_raw/pdf \
    obsidian-vault/01_raw/github \
    obsidian-vault/01_raw/assets \
    obsidian-vault/02_wiki/concepts \
    obsidian-vault/02_wiki/entities \
    obsidian-vault/02_wiki/sources \
    obsidian-vault/02_wiki/syntheses \
    obsidian-vault/03_graph/lightrag_storage; do
    touch "$dir/.gitkeep"
done

echo ""
echo "=== Setup complete ==="
echo ""
echo "Next steps:"
echo "  1. Edit .env with your API keys"
echo "  2. source .venv/bin/activate"
echo "  3. make ingest FILE=path/to/document"
echo "  4. make query Q='your question'"
echo "  5. make lightrag-server  (optional, for API access)"
