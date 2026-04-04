"""Tests for src/backends.py — Phase 9 scale backends"""

import pytest
import asyncio
from pathlib import Path

from src.backends import MarkdownBackend, get_backend


# ── MarkdownBackend tests ─────────────────────────────────────────────────────

@pytest.fixture
def markdown_backend(tmp_path):
    entities_dir = tmp_path / "entities"
    entities_dir.mkdir()
    relations_path = tmp_path / "relations-index.md"
    return MarkdownBackend(entities_dir=entities_dir, relations_path=relations_path)


@pytest.mark.asyncio
async def test_upsert_entity_creates_file(markdown_backend, tmp_path):
    await markdown_backend.upsert_entity(
        name="LightRAG",
        entity_type="tool",
        description="Efficient graph RAG system",
        source="lightrag-paper",
    )
    entity_file = tmp_path / "entities" / "lightrag.md"
    assert entity_file.exists()
    content = entity_file.read_text()
    assert "LightRAG" in content


@pytest.mark.asyncio
async def test_upsert_relation_creates_table_row(markdown_backend):
    await markdown_backend.upsert_relation(
        from_entity="HKUDS",
        relation="developed",
        to_entity="LightRAG",
        source="lightrag-paper",
    )
    content = markdown_backend.relations_path.read_text()
    assert "HKUDS" in content
    assert "developed" in content
    assert "LightRAG" in content


@pytest.mark.asyncio
async def test_query_entities_returns_match(markdown_backend, tmp_path):
    # First upsert
    await markdown_backend.upsert_entity("LightRAG", "tool", "Graph RAG", "src")
    # Now query
    results = await markdown_backend.query_entities("lightrag", top_k=5)
    assert len(results) >= 1
    assert any("lightrag" in r["name"].lower() or "lightrag" in r.get("path", "").lower() for r in results)


@pytest.mark.asyncio
async def test_query_entities_no_match(markdown_backend):
    results = await markdown_backend.query_entities("nonexistent_xyz_abc", top_k=5)
    assert results == []


@pytest.mark.asyncio
async def test_get_stats_empty(markdown_backend):
    stats = await markdown_backend.get_stats()
    assert stats["entities"] == 0
    assert stats["relations"] == 0


@pytest.mark.asyncio
async def test_get_stats_after_inserts(markdown_backend):
    await markdown_backend.upsert_entity("E1", "tool", "desc", "src1")
    await markdown_backend.upsert_entity("E2", "org", "desc", "src1")
    await markdown_backend.upsert_relation("E1", "uses", "E2", "src1")

    stats = await markdown_backend.get_stats()
    assert stats["entities"] == 2
    assert stats["relations"] == 1


@pytest.mark.asyncio
async def test_close_is_noop(markdown_backend):
    await markdown_backend.close()  # Should not raise


# ── get_backend factory tests ─────────────────────────────────────────────────

def test_get_backend_default_markdown(tmp_path, monkeypatch):
    monkeypatch.setenv("BACKEND_TYPE", "markdown")
    monkeypatch.setattr("src.backends.ENTITIES_DIR", tmp_path / "entities")
    monkeypatch.setattr("src.backends.WIKI_DIR", tmp_path)
    (tmp_path / "entities").mkdir(exist_ok=True)
    (tmp_path / "maps").mkdir(exist_ok=True)

    backend = get_backend()
    assert isinstance(backend, MarkdownBackend)


def test_get_backend_auto_small(monkeypatch):
    monkeypatch.setenv("BACKEND_TYPE", "auto")
    from src import backends
    import src.config as cfg
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        monkeypatch.setattr(backends, "ENTITIES_DIR", p / "entities")
        monkeypatch.setattr(backends, "WIKI_DIR", p)
        (p / "entities").mkdir()
        (p / "maps").mkdir()

        backend = get_backend(doc_count_estimate=50)
        assert isinstance(backend, MarkdownBackend)


def test_get_backend_auto_medium(monkeypatch):
    monkeypatch.setenv("BACKEND_TYPE", "auto")
    monkeypatch.setenv("DUCKDB_PATH", ":memory:")
    from src import backends
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        monkeypatch.setattr(backends, "ENTITIES_DIR", p / "entities")
        monkeypatch.setattr(backends, "WIKI_DIR", p)
        (p / "entities").mkdir()

        try:
            backend = get_backend(doc_count_estimate=500)
            from src.backends import DuckDBBackend
            assert isinstance(backend, DuckDBBackend)
        except ImportError:
            pytest.skip("duckdb not installed")
