"""UTOG Metrics Tracker — records token savings, cache hits, and compression ratios."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RequestMetrics:
    request_id: str
    timestamp: str = field(default_factory=_now)
    original_input_tokens: int = 0
    optimized_input_tokens: int = 0
    output_tokens: int = 0
    cache_hit: bool = False
    compressed: bool = False
    mcp_tools_stripped: int = 0
    context_virtualized: bool = False
    modules_used: list[str] = field(default_factory=list)
    latency_ms: float = 0.0

    @property
    def tokens_saved(self) -> int:
        return max(0, self.original_input_tokens - self.optimized_input_tokens)

    @property
    def compression_ratio(self) -> float:
        if self.original_input_tokens == 0:
            return 1.0
        return self.optimized_input_tokens / self.original_input_tokens

    @property
    def savings_pct(self) -> float:
        return round((1.0 - self.compression_ratio) * 100, 1)


class MetricsTracker:
    """SQLite-backed metrics store for UTOG request telemetry."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    original_input_tokens INTEGER DEFAULT 0,
                    optimized_input_tokens INTEGER DEFAULT 0,
                    output_tokens INTEGER DEFAULT 0,
                    cache_hit INTEGER DEFAULT 0,
                    compressed INTEGER DEFAULT 0,
                    mcp_tools_stripped INTEGER DEFAULT 0,
                    context_virtualized INTEGER DEFAULT 0,
                    modules_used TEXT DEFAULT '[]',
                    latency_ms REAL DEFAULT 0,
                    tokens_saved INTEGER DEFAULT 0,
                    savings_pct REAL DEFAULT 0
                )
            """)
            conn.commit()

    def record(self, m: RequestMetrics) -> None:
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO metrics
                   (request_id, timestamp, original_input_tokens, optimized_input_tokens,
                    output_tokens, cache_hit, compressed, mcp_tools_stripped,
                    context_virtualized, modules_used, latency_ms, tokens_saved, savings_pct)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    m.request_id,
                    m.timestamp,
                    m.original_input_tokens,
                    m.optimized_input_tokens,
                    m.output_tokens,
                    int(m.cache_hit),
                    int(m.compressed),
                    m.mcp_tools_stripped,
                    int(m.context_virtualized),
                    json.dumps(m.modules_used),
                    m.latency_ms,
                    m.tokens_saved,
                    m.savings_pct,
                ),
            )
            conn.commit()

    def get_summary(self, last_n: int = 1000) -> dict[str, Any]:
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT
                    COUNT(*) as total_requests,
                    SUM(tokens_saved) as total_tokens_saved,
                    SUM(original_input_tokens) as total_original,
                    SUM(optimized_input_tokens) as total_optimized,
                    AVG(savings_pct) as avg_savings_pct,
                    SUM(cache_hit) as cache_hits,
                    AVG(latency_ms) as avg_latency_ms
                   FROM (SELECT * FROM metrics ORDER BY id DESC LIMIT ?)""",
                (last_n,),
            ).fetchone()

        total = rows[0] or 0
        total_saved = rows[1] or 0
        total_orig = rows[2] or 0
        total_opt = rows[3] or 0
        avg_savings = rows[4] or 0.0
        cache_hits = rows[5] or 0
        avg_latency = rows[6] or 0.0

        return {
            "total_requests": total,
            "total_tokens_saved": total_saved,
            "total_original_tokens": total_orig,
            "total_optimized_tokens": total_opt,
            "avg_savings_pct": round(avg_savings, 1),
            "cache_hits": cache_hits,
            "cache_hit_rate": round((cache_hits / total * 100) if total else 0, 1),
            "avg_latency_ms": round(avg_latency, 1),
            "estimated_cost_reduction_pct": round(avg_savings, 1),
        }

    def get_dashboard(self) -> str:
        """Return a rich-formatted dashboard string."""
        s = self.get_summary()
        lines = [
            "╔══════════════════════════════════════╗",
            "║       UTOG Token Savings Dashboard    ║",
            "╠══════════════════════════════════════╣",
            f"║  Requests processed:  {s['total_requests']:>14} ║",
            f"║  Total tokens saved:  {s['total_tokens_saved']:>14,} ║",
            f"║  Avg token reduction: {s['avg_savings_pct']:>13.1f}% ║",
            f"║  Cache hit rate:      {s['cache_hit_rate']:>13.1f}% ║",
            f"║  Avg latency:         {s['avg_latency_ms']:>12.1f}ms ║",
            f"║  Est. cost reduction: {s['estimated_cost_reduction_pct']:>13.1f}% ║",
            "╚══════════════════════════════════════╝",
        ]
        return "\n".join(lines)
