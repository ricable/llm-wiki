"""UTOG Router — intelligence layer that decides the optimal optimization strategy per request."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Strategy:
    """Optimization strategy for a single request."""

    # Cache
    use_cache: bool = True

    # MCP
    compress_mcp_schemas: bool = True
    filter_mcp_tools: bool = True

    # Context
    virtualize_context: bool = False
    context_threshold_chars: int = 6000

    # Compression
    compress_prompt: bool = False
    compression_ratio: float | None = None  # None = adaptive

    # Structured data
    use_toon: bool = False      # for structured/tabular data
    use_qmd: bool = False       # for RAG/doc prompts

    # Output
    optimize_output: bool = True
    output_type: str = "auto"

    # Explanation (for observability)
    reasons: list[str] = field(default_factory=list)

    def describe(self) -> str:
        active = []
        if self.use_cache:
            active.append("cache")
        if self.compress_mcp_schemas:
            active.append("mcp-compress")
        if self.virtualize_context:
            active.append("ctx-virtual")
        if self.compress_prompt:
            active.append("compress")
        if self.use_toon:
            active.append("toon")
        if self.use_qmd:
            active.append("qmd")
        if self.optimize_output:
            active.append("pare")
        return "UTOG[" + "+".join(active) + "]"


def _has_code(text: str) -> bool:
    return bool(re.search(r"```|def |class |import |function\s+\w+|\bconst\b|\bvar\b", text))


def _has_cli_output(text: str) -> bool:
    return bool(
        re.search(
            r"^\s*(ERROR|WARN|INFO|DEBUG|TRACE)\b|^Traceback|\$ |^>>\s",
            text,
            re.MULTILINE,
        )
    )


def _has_table_data(text: str) -> bool:
    """Detect JSON arrays/objects or CSV-like patterns."""
    stripped = text.strip()
    if (stripped.startswith("[") and stripped.endswith("]")) or (
        stripped.startswith("{") and stripped.endswith("}")
    ):
        return True
    # CSV-like: multiple comma-separated rows
    lines = stripped.splitlines()
    if len(lines) > 3 and sum(1 for l in lines[:5] if l.count(",") >= 2) >= 3:
        return True
    return False


def _is_rag_query(query: str, context: str | None) -> bool:
    """Detect if this is a retrieval-augmented prompt."""
    rag_signals = [
        r"\bcontext\b.*\bdocument\b",
        r"\bchunk\b",
        r"\bretriev",
        r"\bsource\b.*\btext\b",
        r"\bpassage\b",
    ]
    combined = (query + " " + (context or "")).lower()
    return any(re.search(p, combined) for p in rag_signals)


def _is_repeated_query(query: str, query_history: list[str]) -> bool:
    """Check if query is semantically similar to a recent one."""
    if not query_history:
        return False
    query_words = set(re.findall(r"\b\w{3,}\b", query.lower()))
    for prev in query_history[-20:]:
        prev_words = set(re.findall(r"\b\w{3,}\b", prev.lower()))
        if not query_words or not prev_words:
            continue
        jaccard = len(query_words & prev_words) / len(query_words | prev_words)
        if jaccard > 0.6:
            return True
    return False


class Router:
    """
    Decision engine: given a request context, determines which UTOG
    optimization modules to activate and with what parameters.
    """

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        self.policy = policy or {}
        self._query_history: list[str] = []

    def decide(
        self,
        query: str,
        context: str | None = None,
        tools: list[dict] | None = None,
        messages: list[dict] | None = None,
    ) -> Strategy:
        """Return an optimized Strategy for this request."""
        s = Strategy()
        ctx_text = context or ""
        combined = query + " " + ctx_text

        # ── Cache ────────────────────────────────────────────────────────────
        s.use_cache = self.policy.get("routing", {}).get("cache_repeated_queries", True)
        if _is_repeated_query(query, self._query_history):
            s.reasons.append("repeated-query→cache-priority")

        # ── MCP ──────────────────────────────────────────────────────────────
        s.compress_mcp_schemas = bool(tools)
        s.filter_mcp_tools = bool(tools) and len(tools or []) > 3

        # ── Context virtualization ────────────────────────────────────────────
        ctx_threshold = (
            self.policy.get("context", {}).get("virtualization_threshold", 6000)
        )
        if len(ctx_text) > ctx_threshold:
            s.virtualize_context = True
            s.reasons.append(f"large-context({len(ctx_text)} chars)→virtualize")

        # ── Prompt compression ────────────────────────────────────────────────
        min_compress = self.policy.get("compression", {}).get("min_tokens_to_compress", 500)
        input_tokens = len(combined) // 4
        max_input = self.policy.get("token_budget", {}).get("max_input", 8000)

        if input_tokens > max_input:
            s.compress_prompt = True
            aggressive_thresh = self.policy.get("compression", {}).get(
                "aggressive_threshold", 12000
            )
            if len(combined) > aggressive_thresh:
                s.compression_ratio = self.policy.get("compression", {}).get(
                    "aggressive_ratio", 0.2
                )
                s.reasons.append("over-budget→aggressive-compress")
            else:
                s.compression_ratio = self.policy.get("compression", {}).get(
                    "default_ratio", 0.5
                )
                s.reasons.append("over-budget→compress")
        elif input_tokens > min_compress:
            s.compress_prompt = True
            s.reasons.append("long-input→compress")

        # ── Structured data ───────────────────────────────────────────────────
        if _has_table_data(ctx_text) or _has_table_data(query):
            s.use_toon = True
            s.reasons.append("structured-data→toon")

        if _is_rag_query(query, ctx_text):
            s.use_qmd = True
            s.reasons.append("rag-query→qmd")

        # ── Output optimization ───────────────────────────────────────────────
        s.optimize_output = self.policy.get("output", {}).get("optimize", True)

        if _has_code(combined):
            s.output_type = "code"
            s.reasons.append("code-detected→pare(code)")
        elif _has_cli_output(combined):
            s.output_type = "log"
            s.reasons.append("cli-output→pare(log)")

        # Record query for future repeated-query detection
        self._query_history.append(query)
        if len(self._query_history) > 200:
            self._query_history = self._query_history[-200:]

        return s
