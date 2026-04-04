"""Tests for src/agent.py — LibrarianAgent (unit tests with mocked LLM)"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from src.agent import ExtractionResult, LibrarianAgent


# ── ExtractionResult tests ────────────────────────────────────────────────────

def test_extraction_result_graph_edges(sample_extraction_result):
    """Phase 4: graph_edges are derived from relations automatically."""
    result = sample_extraction_result
    assert len(result.graph_edges) == 3
    edge_sources = {e["source"] for e in result.graph_edges}
    assert "Microsoft Research" in edge_sources
    assert "HKUDS" in edge_sources


def test_extraction_result_from_dict():
    data = {
        "title": "Test",
        "abstract": "Summary",
        "key_concepts": ["A", "B"],
        "entities": [{"name": "Foo", "type": "tool", "description": "A tool"}],
        "relations": [{"from": "Foo", "relation": "uses", "to": "Bar"}],
        "tags": ["test"],
        "insights": "Key insight here.",
    }
    result = ExtractionResult.from_dict(data, "test.md", "2026-04-04")
    assert result.title == "Test"
    assert len(result.key_concepts) == 2
    assert len(result.graph_edges) == 1
    assert result.graph_edges[0]["source"] == "Foo"
    assert result.graph_edges[0]["relation"] == "uses"
    assert result.graph_edges[0]["target"] == "Bar"


def test_extraction_result_missing_relations():
    data = {"title": "X", "abstract": "", "key_concepts": [],
            "entities": [], "relations": [], "tags": [], "insights": ""}
    result = ExtractionResult.from_dict(data, "x.md", "2026-04-04")
    assert result.graph_edges == []


# ── LibrarianAgent tests ──────────────────────────────────────────────────────

@pytest.fixture
def mock_agent(tmp_vault):
    """LibrarianAgent with patched Anthropic client and tmp vault paths."""
    with patch("src.agent.META_DIR", tmp_vault / "00_meta"), \
         patch("src.agent.SOURCES_DIR", tmp_vault / "02_wiki" / "sources"), \
         patch("src.agent.CONCEPTS_DIR", tmp_vault / "02_wiki" / "concepts"), \
         patch("src.agent.ENTITIES_DIR", tmp_vault / "02_wiki" / "entities"):
        agent = LibrarianAgent.__new__(LibrarianAgent)
        agent.config = MagicMock()
        agent.config.model = "claude-sonnet-4-6"
        agent.config.max_tokens = 4096
        agent.config.temperature = 0.3
        agent.log_path = tmp_vault / "00_meta" / "log.md"
        agent.index_path = tmp_vault / "00_meta" / "index.md"
        # Patch the client
        agent.client = MagicMock()
        yield agent, tmp_vault


def _mock_response(text: str):
    resp = MagicMock()
    resp.content = [MagicMock(text=text)]
    return resp


def test_extract_knowledge_valid_json(mock_agent):
    agent, _ = mock_agent
    extraction_json = json.dumps({
        "title": "LightRAG",
        "abstract": "- Fast graph RAG",
        "key_concepts": ["GraphRAG", "LightRAG"],
        "entities": [{"name": "HKUDS", "type": "org", "description": "Developed LightRAG"}],
        "relations": [{"from": "HKUDS", "relation": "developed", "to": "LightRAG"}],
        "tags": ["rag", "graph"],
        "insights": "LightRAG is efficient.",
    })
    agent.client.messages.create.return_value = _mock_response(extraction_json)

    result = agent.extract_knowledge("Sample content about LightRAG.", "test.md")

    assert result.title == "LightRAG"
    assert len(result.key_concepts) == 2
    assert result.entities[0]["name"] == "HKUDS"
    assert len(result.graph_edges) == 1


def test_extract_knowledge_invalid_json_fallback(mock_agent):
    """Falls back gracefully when LLM returns malformed JSON."""
    agent, _ = mock_agent
    agent.client.messages.create.return_value = _mock_response("not valid json at all")

    result = agent.extract_knowledge("Content.", "test.md")
    assert result.title == "test"  # falls back to filename stem
    assert result.graph_edges == []


def test_extract_knowledge_fenced_json(mock_agent):
    """Handles LLM responses wrapped in ```json ... ``` fences."""
    agent, _ = mock_agent
    data = json.dumps({"title": "Fenced", "abstract": "", "key_concepts": [],
                       "entities": [], "relations": [], "tags": [], "insights": ""})
    agent.client.messages.create.return_value = _mock_response(f"```json\n{data}\n```")

    result = agent.extract_knowledge("Content.", "test.md")
    assert result.title == "Fenced"


def test_write_source_page(mock_agent, tmp_vault):
    agent, vault = mock_agent
    agent.client.messages.create.return_value = _mock_response(
        "TL;DR: This is a source page.\n\n## Abstract\nSummary here.\n\n## Source\n`test.md`"
    )

    result = MagicMock()
    result.title = "Test Source"
    result.abstract = "Summary"
    result.key_concepts = ["Concept A"]
    result.entities = []
    result.relations = []
    result.insights = "Key insight."
    result.tags = ["test"]
    result.source_filename = "test.md"
    result.source_date = "2026-04-04"

    with patch("src.agent.SOURCES_DIR", vault / "02_wiki" / "sources"):
        path = agent.write_source_page(result)

    assert path.exists()
    content = path.read_text()
    assert "test-source" in str(path)  # slugified


def test_update_index_creates_row(mock_agent, tmp_vault):
    agent, _ = mock_agent
    result = MagicMock()
    result.source_date = "2026-04-04"
    result.title = "Test Title"
    result.tags = ["a", "b"]

    source_path = tmp_vault / "02_wiki" / "sources" / "test-title.md"
    agent.update_index(result, source_path)

    content = agent.index_path.read_text()
    assert "2026-04-04" in content
    assert "test-title" in content
