"""Tests for src/lint.py — Phase 8 vault health system"""

import pytest
from pathlib import Path
from src.lint import (
    build_link_graph,
    find_orphans,
    find_broken_links,
    find_outdated_pages,
    generate_report,
    LintReport,
    BrokenLink,
)
from src.utils import write_md


@pytest.fixture
def wiki_with_links(tmp_path):
    """
    Wiki structure:
      alpha.md → links to beta, gamma
      beta.md  → links to alpha
      gamma.md → no outgoing links (orphan check: has incoming from alpha)
      delta.md → links to MISSING (broken link)
      orphan.md → no incoming links
    """
    pages = {
        "alpha": "# Alpha\n\nSee [[beta|Beta]] and [[gamma|Gamma]].",
        "beta": "# Beta\n\nBack to [[alpha|Alpha]].",
        "gamma": "# Gamma\n\nNo links here.",
        "delta": "# Delta\n\nSee [[nonexistent|Missing Page]].",
        "orphan": "# Orphan\n\nNo one links here.",
    }
    for name, content in pages.items():
        write_md(tmp_path / f"{name}.md", {"title": name.title(), "type": "concept"}, content)
    return tmp_path


def test_build_link_graph(wiki_with_links):
    from src.utils import collect_all_pages
    pages = collect_all_pages(wiki_with_links)
    outlinks, inlinks = build_link_graph(pages)

    assert "beta" in outlinks.get("alpha", [])
    assert "gamma" in outlinks.get("alpha", [])
    assert "alpha" in inlinks.get("beta", [])
    assert "alpha" in inlinks.get("gamma", [])


def test_find_broken_links(wiki_with_links):
    from src.utils import collect_all_pages
    pages = collect_all_pages(wiki_with_links)
    outlinks, _ = build_link_graph(pages)
    broken = find_broken_links(pages, outlinks)

    assert any(b.target == "nonexistent" and b.page == "delta" for b in broken)
    # alpha/beta/gamma links are valid
    assert not any(b.page == "alpha" for b in broken)


def test_find_orphans(wiki_with_links):
    from src.utils import collect_all_pages
    pages = collect_all_pages(wiki_with_links)
    _, inlinks = build_link_graph(pages)
    orphans = find_orphans(pages, inlinks)

    assert "orphan" in orphans
    assert "delta" in orphans  # delta has no incoming links
    # gamma has incoming link from alpha — not an orphan
    assert "gamma" not in orphans


def test_find_outdated_pages(tmp_path):
    write_md(
        tmp_path / "old.md",
        {"title": "Old", "type": "concept", "updated": "2020-01-01"},
        "old content",
    )
    write_md(
        tmp_path / "new.md",
        {"title": "New", "type": "concept", "updated": "2026-04-01"},
        "new content",
    )
    from src.utils import collect_all_pages
    pages = collect_all_pages(tmp_path)
    outdated = find_outdated_pages(pages, threshold_days=90)
    assert any("old" in p for p in outdated)
    assert not any("new" in p for p in outdated)


def test_generate_report_with_issues():
    report = LintReport(
        orphan_pages=["orphan-a", "orphan-b"],
        broken_links=[BrokenLink(page="delta", target="nonexistent")],
        pages_without_backlinks=[],
        outdated_pages=["old-page (last updated 2020-01-01, 2000 days ago)"],
        total_pages=10,
        total_links=25,
    )
    md = generate_report(report)
    assert "Broken Links" in md
    assert "Orphan Pages" in md
    assert "Outdated Pages" in md
    assert "nonexistent" in md
    assert "orphan-a" in md


def test_generate_report_clean():
    report = LintReport(total_pages=5, total_links=15)
    md = generate_report(report)
    assert "No issues found" in md
