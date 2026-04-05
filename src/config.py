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

    # LLM provider: "anthropic" | "ollama"
    # Set LLM_PROVIDER=ollama to use a local model (e.g. Gemma 4 via Ollama)
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "anthropic"))

    # Cloud: Anthropic model name (ignored when llm_provider=ollama)
    llm_model_name: str = field(default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"))

    # Local: Ollama model name
    # Default: gemma4:27b — Gemma 4 26B A4B MoE (best open-weight LLM, Apr 2026)
    local_llm_model: str = field(default_factory=lambda: os.getenv("LOCAL_LLM_MODEL", "gemma4:27b"))

    # Embedding provider: "openai" | "ollama" | "huggingface"
    embedding_provider: str = field(default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "openai"))

    # Embedding model name
    # Cloud default: text-embedding-3-small (OpenAI)
    # Local default: bge-m3 (BAAI/bge-m3 — best open-source embedding model, Apr 2026)
    #   1024-dim, multilingual, #1 on MTEB leaderboard; pull via: ollama pull bge-m3
    #   Or run locally with FlagEmbedding: pip install FlagEmbedding  (requires GPU)
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"))
    local_embed_model: str = field(default_factory=lambda: os.getenv("LOCAL_EMBED_MODEL", "bge-m3"))

    # Embedding vector dimension
    # bge-m3: 1024 | nomic-embed-text: 768 | text-embedding-3-small: 1536
    embedding_dim: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "1024")))

    # Ollama base URL (used when llm_provider=ollama or embedding_provider=ollama)
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))

    chunk_token_size: int = field(default_factory=lambda: int(os.getenv("LIGHTRAG_CHUNK_SIZE", "1200")))
    chunk_overlap_token_size: int = field(default_factory=lambda: int(os.getenv("LIGHTRAG_CHUNK_OVERLAP", "100")))
    max_async: int = field(default_factory=lambda: int(os.getenv("LIGHTRAG_MAX_ASYNC", "4")))
    max_tokens: int = 8192
    entity_extract_max_gleaning: int = 1

    def is_local(self) -> bool:
        """True when both LLM and embeddings run locally via Ollama."""
        return self.llm_provider == "ollama" and self.embedding_provider in ("ollama", "huggingface")


# ── LLM Agent ────────────────────────────────────────────────────────────────

@dataclass
class AgentConfig:
    # Cloud provider: "anthropic" | "ollama"
    provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "anthropic"))
    model: str = field(default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"))
    local_model: str = field(default_factory=lambda: os.getenv("LOCAL_LLM_MODEL", "gemma4:27b"))
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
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
