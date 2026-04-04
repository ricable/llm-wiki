"""Shared fixtures for llm-wiki tests."""

import os
import tempfile
from pathlib import Path
import pytest

# Ensure we don't need a real API key for unit tests
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key")
os.environ.setdefault("OPENAI_API_KEY", "test-key")


@pytest.fixture
def tmp_vault(tmp_path: Path) -> Path:
    """A temporary vault structure for testing."""
    for d in [
        "00_meta", "01_raw/sources", "01_raw/pdf",
        "02_wiki/concepts", "02_wiki/entities",
        "02_wiki/sources", "02_wiki/syntheses", "02_wiki/maps",
        "03_graph/lightrag_storage",
    ]:
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    return tmp_path


@pytest.fixture
def sample_markdown_doc(tmp_path: Path) -> Path:
    """A sample markdown document for ingest testing."""
    doc = tmp_path / "sample.md"
    doc.write_text("""---
title: GraphRAG Overview
author: Test Author
url: https://example.com
date: 2026-04-04
---

# GraphRAG Overview

GraphRAG is a technique developed by Microsoft Research that combines knowledge graphs
with retrieval-augmented generation to enable multi-hop reasoning.

## Key Components

- **Entity extraction**: Named entity recognition over document corpus
- **Relation graph**: Directed graph of entity relationships
- **Graph-aware retrieval**: Traversal of entity neighborhoods at query time

## Key Entities

- **Microsoft Research** developed the original GraphRAG system
- **HKUDS** developed LightRAG, an efficient implementation
- **LightRAG** uses a dual-level retrieval strategy (local + global)

## References

- [LightRAG paper](https://arxiv.org/abs/2410.05779)
""")
    return doc


@pytest.fixture
def sample_extraction_result():
    """A mock ExtractionResult for unit testing."""
    from src.agent import ExtractionResult
    return ExtractionResult(
        title="GraphRAG Overview",
        abstract="- GraphRAG combines knowledge graphs with RAG\n- Enables multi-hop reasoning",
        key_concepts=["GraphRAG", "Knowledge Graph", "RAG"],
        entities=[
            {"name": "Microsoft Research", "type": "org", "description": "Developed GraphRAG"},
            {"name": "LightRAG", "type": "tool", "description": "Efficient graph RAG implementation by HKUDS"},
            {"name": "HKUDS", "type": "org", "description": "Developed LightRAG"},
        ],
        relations=[
            {"from": "Microsoft Research", "relation": "developed", "to": "GraphRAG"},
            {"from": "HKUDS", "relation": "developed", "to": "LightRAG"},
            {"from": "LightRAG", "relation": "implements", "to": "GraphRAG"},
        ],
        tags=["graphrag", "knowledge-graph", "rag"],
        insights="GraphRAG enables multi-hop reasoning by combining entity graphs with retrieval.",
        source_filename="sample.md",
        source_date="2026-04-04",
    )
