"""UTOG Semantic Cache — hash-exact + Jaccard-based semantic similarity cache backed by SQLite."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _tokenize(text: str) -> set[str]:
    """Simple word tokenizer for Jaccard similarity."""
    return set(re.findall(r"\b\w{3,}\b", text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass
class CacheEntry:
    query_hash: str
    query: str
    response: str
    token_stats: dict[str, Any]
    hit_count: int = 0
    created_at: float = 0.0


class SemanticCache:
    """
    Two-layer cache:
    1. Exact hash lookup — O(1), perfect match
    2. Jaccard similarity scan — finds semantically similar past queries
    """

    def __init__(
        self,
        db_path: Path | str,
        similarity_threshold: float = 0.88,
        max_entries: int = 10_000,
        ttl_seconds: int = 86400,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_hash TEXT UNIQUE NOT NULL,
                    query TEXT NOT NULL,
                    query_tokens TEXT NOT NULL,
                    response TEXT NOT NULL,
                    token_stats TEXT NOT NULL,
                    hit_count INTEGER DEFAULT 0,
                    created_at REAL NOT NULL,
                    last_hit_at REAL NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_hash ON cache(query_hash)")
            conn.commit()

    def _make_key(self, query: str, context_hash: str = "") -> str:
        return _hash(query.strip() + "|" + context_hash)

    def get(self, query: str, context_hash: str = "") -> CacheEntry | None:
        """Return cached response if found (exact or semantic match)."""
        key = self._make_key(query, context_hash)
        now = time.time()

        with self._conn() as conn:
            # Phase 1: exact hash lookup
            row = conn.execute(
                "SELECT query_hash, query, response, token_stats, hit_count, created_at "
                "FROM cache WHERE query_hash = ?",
                (key,),
            ).fetchone()

            if row:
                age = now - row[5]
                if self.ttl_seconds == 0 or age < self.ttl_seconds:
                    conn.execute(
                        "UPDATE cache SET hit_count = hit_count + 1, last_hit_at = ? WHERE query_hash = ?",
                        (now, key),
                    )
                    conn.commit()
                    return CacheEntry(
                        query_hash=row[0],
                        query=row[1],
                        response=row[2],
                        token_stats=json.loads(row[3]),
                        hit_count=row[4] + 1,
                        created_at=row[5],
                    )

            # Phase 2: semantic similarity scan (Jaccard)
            query_tokens = _tokenize(query)
            if not query_tokens:
                return None

            candidates = conn.execute(
                "SELECT query_hash, query, query_tokens, response, token_stats, hit_count, created_at "
                "FROM cache WHERE (? = 0 OR ? - created_at < ?) "
                "ORDER BY hit_count DESC LIMIT 500",
                (self.ttl_seconds, now, self.ttl_seconds),
            ).fetchall()

            best_score = 0.0
            best_row = None
            for c in candidates:
                cached_tokens = set(json.loads(c[2]))
                score = _jaccard(query_tokens, cached_tokens)
                if score > best_score:
                    best_score = score
                    best_row = c

            if best_row and best_score >= self.similarity_threshold:
                conn.execute(
                    "UPDATE cache SET hit_count = hit_count + 1, last_hit_at = ? WHERE query_hash = ?",
                    (now, best_row[0]),
                )
                conn.commit()
                return CacheEntry(
                    query_hash=best_row[0],
                    query=best_row[1],
                    response=best_row[3],
                    token_stats=json.loads(best_row[4]),
                    hit_count=best_row[5] + 1,
                    created_at=best_row[6],
                )

        return None

    def set(
        self,
        query: str,
        response: str,
        token_stats: dict[str, Any],
        context_hash: str = "",
    ) -> None:
        """Store a query/response pair in the cache."""
        key = self._make_key(query, context_hash)
        query_tokens = json.dumps(list(_tokenize(query)))
        now = time.time()

        with self._conn() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO cache
                   (query_hash, query, query_tokens, response, token_stats, hit_count, created_at, last_hit_at)
                   VALUES (?,?,?,?,?,0,?,?)""",
                (key, query.strip(), query_tokens, response, json.dumps(token_stats), now, now),
            )
            # LRU eviction when over max_entries
            count = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
            if count > self.max_entries:
                conn.execute(
                    "DELETE FROM cache WHERE id IN "
                    "(SELECT id FROM cache ORDER BY last_hit_at ASC LIMIT ?)",
                    (count - self.max_entries,),
                )
            conn.commit()

    def clear(self) -> int:
        """Clear all cache entries. Returns number deleted."""
        with self._conn() as conn:
            n = conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
            conn.execute("DELETE FROM cache")
            conn.commit()
        return n

    def stats(self) -> dict[str, Any]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*), SUM(hit_count), AVG(hit_count) FROM cache"
            ).fetchone()
        return {
            "entries": row[0] or 0,
            "total_hits": row[1] or 0,
            "avg_hits_per_entry": round(row[2] or 0, 2),
        }
