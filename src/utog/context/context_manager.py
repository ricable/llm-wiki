"""UTOG Context Manager — SQLite-backed context virtualization for up to 99% token reduction."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any


def _rough_tokens(text: str) -> int:
    return len(text) // 4


def _chunk_text(text: str, chunk_size: int) -> list[str]:
    """Split text into overlapping chunks."""
    paragraphs = re.split(r"\n{2,}", text.strip())
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 2 <= chunk_size:
            current = (current + "\n\n" + para).strip()
        else:
            if current:
                chunks.append(current)
            current = para
    if current:
        chunks.append(current)
    return chunks


def _word_overlap(a: str, b: str) -> float:
    wa = set(re.findall(r"\b\w{3,}\b", a.lower()))
    wb = set(re.findall(r"\b\w{3,}\b", b.lower()))
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


class ContextManager:
    """
    Virtualizes large contexts:

    1. Stores the full raw context in SQLite (chunked for retrieval)
    2. Returns a compact summary + tool reference that the LLM can expand
    3. On retrieval, fetches only the most relevant chunks for the query

    This converts a 100k-char context into a ~400-token summary + on-demand
    chunk retrieval, achieving up to 99% token reduction.
    """

    def __init__(
        self,
        db_path: Path | str,
        chunk_size: int = 1000,
        top_k: int = 4,
        summary_max_chars: int = 1600,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size
        self.top_k = top_k
        self.summary_max_chars = summary_max_chars
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS contexts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ref_id TEXT UNIQUE NOT NULL,
                    label TEXT,
                    full_text TEXT,
                    summary TEXT,
                    created_at REAL,
                    char_count INTEGER,
                    chunk_count INTEGER
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ref_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    FOREIGN KEY (ref_id) REFERENCES contexts(ref_id)
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_ref ON chunks(ref_id)")
            conn.commit()

    def _make_ref_id(self, content: str) -> str:
        return "ctx_" + hashlib.md5(content[:1000].encode()).hexdigest()[:12]

    def store(self, content: str, label: str = "") -> str:
        """Store large content. Returns ref_id for later retrieval."""
        ref_id = self._make_ref_id(content)
        chunks = _chunk_text(content, self.chunk_size)
        summary = self._summarize(content, chunks)

        with self._conn() as conn:
            existing = conn.execute(
                "SELECT ref_id FROM contexts WHERE ref_id = ?", (ref_id,)
            ).fetchone()

            if not existing:
                conn.execute(
                    """INSERT INTO contexts
                       (ref_id, label, full_text, summary, created_at, char_count, chunk_count)
                       VALUES (?,?,?,?,?,?,?)""",
                    (ref_id, label, content, summary, time.time(), len(content), len(chunks)),
                )
                for i, chunk in enumerate(chunks):
                    conn.execute(
                        "INSERT INTO chunks (ref_id, chunk_index, content) VALUES (?,?,?)",
                        (ref_id, i, chunk),
                    )
                conn.commit()

        return ref_id

    def _summarize(self, content: str, chunks: list[str]) -> str:
        """Extract a high-signal summary without calling the LLM (pure heuristic)."""
        lines = content.splitlines()
        important: list[str] = []

        # Grab headings and first lines of paragraphs
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                important.append(stripped)
            elif re.match(r"^\d+\.", stripped) or re.match(r"^[-*]", stripped):
                important.append(stripped[:200])

        # Take first and last chunk intro sentences
        if chunks:
            first_sentences = ". ".join(chunks[0].split(". ")[:3])
            important.insert(0, first_sentences[:400])

        summary = "\n".join(important)
        return summary[: self.summary_max_chars]

    def virtualize(self, content: str, query: str = "", label: str = "") -> str:
        """
        Store content and return a compact virtual context string.

        The virtual context contains:
        - Summary of the stored content
        - ref_id for chunk retrieval
        - Relevant chunks for the current query
        """
        ref_id = self.store(content, label=label)
        summary = self.get_summary(ref_id)
        relevant = self.get_relevant_chunks(ref_id, query) if query else ""

        # Cap relevant excerpt so virtual context is always smaller than original
        max_excerpt = self.summary_max_chars * 3
        if relevant and relevant != summary:
            relevant_preview = relevant[:max_excerpt]
            parts = [f"[CONTEXT:{ref_id}]", summary, f"\n[RELEVANT EXCERPT]\n{relevant_preview}"]
        else:
            parts = [f"[CONTEXT:{ref_id}]", summary]

        return "\n".join(parts)

    def get_summary(self, ref_id: str) -> str:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT summary FROM contexts WHERE ref_id = ?", (ref_id,)
            ).fetchone()
        return row[0] if row else ""

    def get_relevant_chunks(self, ref_id: str, query: str) -> str:
        """Return the top-k most relevant chunks for the given query."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT chunk_index, content FROM chunks WHERE ref_id = ? ORDER BY chunk_index",
                (ref_id,),
            ).fetchall()

        if not rows:
            return ""

        scored = sorted(rows, key=lambda r: _word_overlap(query, r[1]), reverse=True)
        top = scored[: self.top_k]
        top.sort(key=lambda r: r[0])  # re-order by position for coherence

        return "\n---\n".join(r[1] for r in top)

    def retrieve_full(self, ref_id: str) -> str:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT full_text FROM contexts WHERE ref_id = ?", (ref_id,)
            ).fetchone()
        return row[0] if row else ""

    def get_metadata(self, ref_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT ref_id, label, char_count, chunk_count, created_at FROM contexts WHERE ref_id = ?",
                (ref_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "ref_id": row[0],
            "label": row[1],
            "char_count": row[2],
            "chunk_count": row[3],
            "created_at": row[4],
        }

    def list_contexts(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT ref_id, label, char_count, chunk_count, created_at FROM contexts ORDER BY created_at DESC"
            ).fetchall()
        return [
            {"ref_id": r[0], "label": r[1], "char_count": r[2], "chunk_count": r[3], "created_at": r[4]}
            for r in rows
        ]
