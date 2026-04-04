"""Central configuration — loaded from .env, overridable via env vars."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


# ── Vault paths ──────────────────────────────────────────────────────────────

VAULT_ROOT = Path(os.getenv("VAULT_ROOT", "obsidian-vault"))
RAW_DIR = VAULT_ROOT / "01_raw"
WIKI_DIR = VAULT_ROOT / "02_wiki"
GRAPH_DIR = VAULT_ROOT / "03_graph" / "lightrag_storage"
META_DIR = VAULT_ROOT / "00_meta"
MCP_DIR = VAULT_ROOT / ".mcp"

# Sub-dirs under 02_wiki
CONCEPTS_DIR = WIKI_DIR / "concepts"
ENTITIES_DIR = WIKI_DIR / "entities"
SOURCES_DIR = WIKI_DIR / "sources"
SYNTHESES_DIR = WIKI_DIR / "syntheses"
MAPS_DIR = WIKI_DIR / "maps"


# ── LightRAG ─────────────────────────────────────────────────────────────────

@dataclass
class LightRAGConfig:
    working_dir: str = field(default_factory=lambda: str(GRAPH_DIR))
    llm_model_name: str = field(default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"))
    embedding_provider: str = field(default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "openai"))
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"))
    chunk_token_size: int = field(default_factory=lambda: int(os.getenv("LIGHTRAG_CHUNK_SIZE", "1200")))
    chunk_overlap_token_size: int = field(default_factory=lambda: int(os.getenv("LIGHTRAG_CHUNK_OVERLAP", "100")))
    max_async: int = field(default_factory=lambda: int(os.getenv("LIGHTRAG_MAX_ASYNC", "4")))
    max_tokens: int = 8192
    entity_extract_max_gleaning: int = 1


# ── LLM Agent ────────────────────────────────────────────────────────────────

@dataclass
class AgentConfig:
    model: str = field(default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"))
    max_tokens: int = field(default_factory=lambda: int(os.getenv("AGENT_MAX_TOKENS", "8192")))
    temperature: float = 0.3
    api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))


# ── Singletons ────────────────────────────────────────────────────────────────

lightrag_config = LightRAGConfig()
agent_config = AgentConfig()


def ensure_dirs() -> None:
    """Create all required vault directories."""
    for d in [
        RAW_DIR / "sources",
        RAW_DIR / "pdf",
        RAW_DIR / "github",
        RAW_DIR / "assets",
        CONCEPTS_DIR,
        ENTITIES_DIR,
        SOURCES_DIR,
        SYNTHESES_DIR,
        MAPS_DIR,
        GRAPH_DIR,
        META_DIR,
        MCP_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


# Supported raw file extensions
INGESTABLE_EXTENSIONS = {
    ".md", ".txt", ".pdf", ".docx",
    ".png", ".jpg", ".jpeg", ".gif", ".webp",
    ".html", ".htm", ".csv", ".json",
}
