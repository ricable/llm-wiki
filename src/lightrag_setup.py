"""Initialize and return a configured LightRAG instance.

Supports two provider modes:
  - Cloud:  Anthropic Claude (LLM) + OpenAI embeddings  [default]
  - Local:  Ollama (Gemma 4 / any model) + Ollama bge-m3 OR FlagEmbedding bge-m3

Set LLM_PROVIDER=ollama and EMBEDDING_PROVIDER=ollama in .env (or via just) to run
fully air-gapped with no API keys required.

Best open-source embedding model as of April 2026: BAAI/bge-m3
  - 1024-dim dense vectors, multilingual, top MTEB leaderboard
  - Via Ollama (CPU-friendly):  ollama pull bge-m3
  - Via FlagEmbedding (GPU):    pip install FlagEmbedding
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from src.config import LightRAGConfig, lightrag_config


# ── Cloud LLM: Anthropic Claude ───────────────────────────────────────────────

def _make_anthropic_llm_func(config: LightRAGConfig):
    """Return an async LLM function backed by Anthropic Claude."""
    import anthropic

    client = anthropic.AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY", ""))

    async def llm_func(
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict] | None = None,
        **kwargs: Any,
    ) -> str:
        messages: list[dict] = []
        if history_messages:
            messages.extend(history_messages)
        messages.append({"role": "user", "content": prompt})

        response = await client.messages.create(
            model=config.llm_model_name,
            max_tokens=config.max_tokens,
            system=system_prompt or "You are a knowledge extraction assistant.",
            messages=messages,
        )
        return response.content[0].text

    return llm_func


# ── Local LLM: Ollama (OpenAI-compatible API) ─────────────────────────────────

def _make_ollama_llm_func(config: LightRAGConfig):
    """Return an async LLM function backed by a local Ollama model.

    Uses Ollama's OpenAI-compatible /v1/chat/completions endpoint.
    Works with any Ollama model: gemma4:27b, llama3.3:70b, qwen3:32b, etc.
    """
    try:
        from openai import AsyncOpenAI
    except ImportError:
        raise ImportError(
            "openai package required for Ollama OpenAI-compat API. "
            "Run: uv pip install openai"
        )

    client = AsyncOpenAI(
        base_url=f"{config.ollama_base_url}/v1",
        api_key="ollama",  # Ollama ignores the key but openai client requires one
    )
    model_name = config.local_llm_model

    async def llm_func(
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict] | None = None,
        **kwargs: Any,
    ) -> str:
        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history_messages:
            messages.extend(history_messages)
        messages.append({"role": "user", "content": prompt})

        response = await client.chat.completions.create(
            model=model_name,
            messages=messages,
            max_tokens=config.max_tokens,
            temperature=0.1,
        )
        return response.choices[0].message.content or ""

    return llm_func


# ── Cloud Embeddings: OpenAI ───────────────────────────────────────────────────

def _make_openai_embedding_func(config: LightRAGConfig):
    """Return an async embedding function backed by OpenAI."""
    from lightrag.utils import EmbeddingFunc

    try:
        from openai import AsyncOpenAI
        client = AsyncOpenAI()

        async def embed_func(texts: list[str]) -> list[list[float]]:
            response = await client.embeddings.create(
                model=config.embedding_model,
                input=texts,
            )
            return [item.embedding for item in response.data]

        # text-embedding-3-small → 1536 dims; text-embedding-3-large → 3072
        dim = 1536 if "small" in config.embedding_model else 3072

        return EmbeddingFunc(
            embedding_dim=dim,
            max_token_size=8192,
            func=embed_func,
        )
    except ImportError:
        raise ImportError(
            "openai package required for OpenAI embeddings. "
            "Run: uv pip install openai"
        )


# ── Local Embeddings: Ollama (bge-m3 default) ─────────────────────────────────

def _make_ollama_embedding_func(config: LightRAGConfig):
    """Return an async embedding function backed by a local Ollama embedding model.

    Default model: bge-m3 (BAAI/bge-m3)
      - 1024-dim, multilingual, #1 MTEB leaderboard (Apr 2026)
      - Pull once:  ollama pull bge-m3

    Other good options:
      - nomic-embed-text:  ollama pull nomic-embed-text  (768-dim, lightweight)
      - mxbai-embed-large: ollama pull mxbai-embed-large (1024-dim)
    """
    from lightrag.utils import EmbeddingFunc

    model = config.local_embed_model
    base_url = config.ollama_base_url
    dim = config.embedding_dim  # bge-m3 → 1024

    async def embed_func(texts: list[str]) -> list[list[float]]:
        import httpx
        async with httpx.AsyncClient(timeout=120) as client:
            results = []
            for text in texts:
                resp = await client.post(
                    f"{base_url}/api/embeddings",
                    json={"model": model, "prompt": text},
                )
                resp.raise_for_status()
                results.append(resp.json()["embedding"])
            return results

    return EmbeddingFunc(
        embedding_dim=dim,
        max_token_size=8192,
        func=embed_func,
    )


# ── Local Embeddings: FlagEmbedding / BAAI bge-m3 (GPU) ──────────────────────

def _make_flagembedding_func(config: LightRAGConfig):
    """Return an async embedding function using FlagEmbedding (local GPU/CPU).

    Best for machines with a GPU — avoids Ollama overhead.
    Install: uv pip install -e ".[gpu]"   (pulls FlagEmbedding + torch)

    Model: BAAI/bge-m3 — 1024-dim, supports dense+sparse+colbert retrieval.
    Downloaded automatically from HuggingFace on first use (~2.2 GB).
    """
    from lightrag.utils import EmbeddingFunc

    try:
        from FlagEmbedding import BGEM3FlagModel
    except ImportError:
        raise ImportError(
            "FlagEmbedding not installed. Run: uv pip install -e '.[gpu]'"
        )

    model_name = config.local_embed_model  # e.g. "BAAI/bge-m3"
    _model = BGEM3FlagModel(model_name, use_fp16=True)

    async def embed_func(texts: list[str]) -> list[list[float]]:
        loop = asyncio.get_event_loop()
        # FlagEmbedding is synchronous; run in thread executor to avoid blocking
        result = await loop.run_in_executor(
            None,
            lambda: _model.encode(
                texts,
                batch_size=12,
                max_length=8192,
                return_dense=True,
            )["dense_vecs"],
        )
        return result.tolist()

    return EmbeddingFunc(
        embedding_dim=1024,
        max_token_size=8192,
        func=embed_func,
    )


# ── Factory ────────────────────────────────────────────────────────────────────

def build_lightrag(config: LightRAGConfig | None = None):
    """Construct and return a LightRAG instance.

    Provider routing:
      LLM_PROVIDER=anthropic  → Anthropic Claude  (default)
      LLM_PROVIDER=ollama     → Ollama local model (e.g. gemma4:27b)

      EMBEDDING_PROVIDER=openai       → OpenAI API         (default)
      EMBEDDING_PROVIDER=ollama       → Ollama bge-m3       (local, CPU-ok)
      EMBEDDING_PROVIDER=huggingface  → FlagEmbedding bge-m3 (local, GPU)
    """
    from lightrag import LightRAG

    cfg = config or lightrag_config

    from pathlib import Path
    Path(cfg.working_dir).mkdir(parents=True, exist_ok=True)

    # ── LLM function ──────────────────────────────────────────────────────────
    if cfg.llm_provider == "ollama":
        llm_func = _make_ollama_llm_func(cfg)
    else:
        llm_func = _make_anthropic_llm_func(cfg)

    # ── Embedding function ────────────────────────────────────────────────────
    if cfg.embedding_provider == "ollama":
        embedding_func = _make_ollama_embedding_func(cfg)
    elif cfg.embedding_provider == "huggingface":
        embedding_func = _make_flagembedding_func(cfg)
    else:
        embedding_func = _make_openai_embedding_func(cfg)

    rag = LightRAG(
        working_dir=cfg.working_dir,
        llm_model_func=llm_func,
        embedding_func=embedding_func,
        chunk_token_size=cfg.chunk_token_size,
        chunk_overlap_token_size=cfg.chunk_overlap_token_size,
        max_async=cfg.max_async,
        entity_extract_max_gleaning=cfg.entity_extract_max_gleaning,
    )
    return rag


async def get_lightrag_async(config: LightRAGConfig | None = None):
    """Async factory — initialises the LightRAG graph storage."""
    rag = build_lightrag(config)
    await rag.initialize_storages()
    await asyncio.sleep(0)  # yield to allow storage init
    return rag
