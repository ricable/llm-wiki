"""Tests for src/utils.py"""

from pathlib import Path
import pytest
from src.utils import (
    slugify,
    wiki_link,
    extract_wiki_links,
    collect_all_pages,
    read_md,
    write_md,
    truncate,
    extract_first_heading,
)


def test_slugify_basic():
    assert slugify("GraphRAG") == "graphrag"
    assert slugify("Hello World") == "hello-world"
    assert slugify("  spaces  ") == "spaces"
    assert slugify("Multi--dash") == "multi-dash"
    assert slugify("Special!@#Chars") == "specialchars"


def test_slugify_entities():
    assert slugify("HKUDS") == "hkuds"
    assert slugify("Microsoft Research") == "microsoft-research"
    assert slugify("text-embedding-3-small") == "text-embedding-3-small"


def test_wiki_link_no_path():
    assert wiki_link("GraphRAG") == "[[graphrag|GraphRAG]]"


def test_wiki_link_with_path():
    path = Path("02_wiki/concepts/graphrag.md")
    assert wiki_link("GraphRAG", path) == "[[graphrag|GraphRAG]]"


def test_extract_wiki_links():
    text = "See [[graphrag]] and [[lightrag|LightRAG]] for details. Also [[hkuds|HKUDS]]."
    links = extract_wiki_links(text)
    assert "graphrag" in links
    assert "lightrag" in links
    assert "hkuds" in links
    assert len(links) == 3


def test_extract_wiki_links_empty():
    assert extract_wiki_links("No links here.") == []


def test_read_write_md(tmp_path):
    path = tmp_path / "test.md"
    meta = {"title": "Test Page", "type": "concept", "tags": ["a", "b"]}
    body = "# Test\n\nHello world."
    write_md(path, meta, body)

    assert path.exists()
    read_meta, read_body = read_md(path)
    assert read_meta["title"] == "Test Page"
    assert read_meta["type"] == "concept"
    assert "Hello world" in read_body


def test_read_md_nonexistent(tmp_path):
    meta, body = read_md(tmp_path / "missing.md")
    assert meta == {}
    assert body == ""


def test_collect_all_pages(tmp_path):
    for name in ["alpha.md", "beta.md", "gamma.md"]:
        (tmp_path / name).write_text(f"# {name}")
    # Create a subdirectory with another page
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "delta.md").write_text("# delta")

    pages = collect_all_pages(tmp_path)
    assert "alpha" in pages
    assert "beta" in pages
    assert "gamma" in pages
    assert "delta" in pages


def test_truncate():
    assert truncate("hello", 10) == "hello"
    assert truncate("hello world", 5) == "hello…"
    assert len(truncate("a" * 1000, 100)) == 101  # 100 chars + ellipsis


def test_extract_first_heading():
    text = "Some preamble\n# Main Title\n## Sub heading"
    assert extract_first_heading(text) == "Main Title"
    assert extract_first_heading("No headings here") is None
    assert extract_first_heading("## h2 only") is None
