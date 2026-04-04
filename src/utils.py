"""Shared utilities for vault I/O and markdown operations."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import frontmatter


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


# ── Frontmatter helpers ───────────────────────────────────────────────────────

def read_md(path: Path) -> tuple[dict[str, Any], str]:
    """Return (frontmatter_dict, body_text) from a markdown file."""
    if not path.exists():
        return {}, ""
    post = frontmatter.load(str(path))
    return dict(post.metadata), post.content


def write_md(path: Path, meta: dict[str, Any], body: str) -> None:
    """Write a markdown file with YAML frontmatter."""
    path.parent.mkdir(parents=True, exist_ok=True)
    post = frontmatter.Post(body, **meta)
    path.write_text(frontmatter.dumps(post) + "\n", encoding="utf-8")


def append_to_md(path: Path, text: str) -> None:
    """Append text to a markdown file (creates if missing)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(text)


# ── Wiki page helpers ─────────────────────────────────────────────────────────

def slugify(text: str) -> str:
    """Convert text to a lowercase-hyphenated wiki slug."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_]+", "-", text)
    text = re.sub(r"-{2,}", "-", text)
    return text


def wiki_link(title: str, path: Path | None = None) -> str:
    """Return an Obsidian-style [[wiki link]]."""
    if path:
        return f"[[{path.stem}|{title}]]"
    return f"[[{slugify(title)}|{title}]]"


def extract_wiki_links(text: str) -> list[str]:
    """Extract all [[link]] targets from markdown text."""
    return re.findall(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]", text)


def collect_all_pages(wiki_dir: Path) -> dict[str, Path]:
    """Return {stem: path} for all .md files under wiki_dir."""
    return {p.stem: p for p in wiki_dir.rglob("*.md")}


# ── Log helpers ───────────────────────────────────────────────────────────────

def log_entry(log_path: Path, event: str, details: str) -> None:
    """Append a timestamped entry to the log file."""
    entry = f"\n## {now_iso()} — {event}\n{details}\n"
    append_to_md(log_path, entry)


# ── Text helpers ──────────────────────────────────────────────────────────────

def truncate(text: str, max_chars: int = 500) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "…"


def extract_first_heading(text: str) -> str | None:
    """Return the first # heading from markdown text."""
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return None
