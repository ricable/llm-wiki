"""Initialize and return a configured LightRAG instance."""

from __future__ import annotations

import asyncio
import os
from typing import Any

from src.config import LightRAGConfig, lightrag_config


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


def _make_openai_embedding_func(config: LightRAGConfig):
    """Return an async embedding function backed by OpenAI."""
    from lightrag.utils import EmbeddingFunc
    import numpy as np

    try:
        from openai import AsyncOpenAI
        client = AsyncOpenAI()

        async def embed_func(texts: list[str]) -> list[list[float]]:
            response = await client.embeddings.create(
                model=config.embedding_model,
                input=texts,
            )
            return [item.embedding for item in response.data]

        # text-embedding-3-small → 1536 dims
        dim = 1536 if "small" in config.embedding_model else 3072

        return EmbeddingFunc(
            embedding_dim=dim,
            max_token_size=8192,
            func=embed_func,
        )
    except ImportError:
        raise ImportError(
            "openai package required for OpenAI embeddings. "
            "Run: pip install openai"
        )


def _make_ollama_embedding_func(config: LightRAGConfig):
    """Return an async embedding function backed by Ollama."""
    from lightrag.utils import EmbeddingFunc

    async def embed_func(texts: list[str]) -> list[list[float]]:
        import httpx
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        async with httpx.AsyncClient(timeout=60) as client:
            results = []
            for text in texts:
                resp = await client.post(
                    f"{base_url}/api/embeddings",
                    json={"model": config.embedding_model, "prompt": text},
                )
                resp.raise_for_status()
                results.append(resp.json()["embedding"])
            return results

    # nomic-embed-text → 768 dims; adjust if using different model
    dim = int(os.getenv("EMBEDDING_DIM", "768"))

    return EmbeddingFunc(
        embedding_dim=dim,
        max_token_size=8192,
        func=embed_func,
    )


def build_lightrag(config: LightRAGConfig | None = None):
    """Construct and return a LightRAG instance with Anthropic LLM."""
    from lightrag import LightRAG

    cfg = config or lightrag_config

    # Ensure working dir exists
    from pathlib import Path
    Path(cfg.working_dir).mkdir(parents=True, exist_ok=True)

    llm_func = _make_anthropic_llm_func(cfg)

    if cfg.embedding_provider == "ollama":
        embedding_func = _make_ollama_embedding_func(cfg)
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
