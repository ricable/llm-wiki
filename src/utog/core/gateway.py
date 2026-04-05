"""UTOG Gateway — unified token optimization pipeline between agents and the LLM."""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.utog.cache.semantic_cache import SemanticCache
from src.utog.compression.compressor import PromptCompressor
from src.utog.context.context_manager import ContextManager
from src.utog.core.router import Router, Strategy
from src.utog.mcp.compressor import MCPCompressor
from src.utog.mcp.dynamic_loader import DynamicMCPLoader
from src.utog.metrics.tracker import MetricsTracker, RequestMetrics
from src.utog.output.pare import PareOptimizer
from src.utog.structured.qmd import QMDFormatter
from src.utog.structured.toon import TOONEncoder

# ── Defaults ─────────────────────────────────────────────────────────────────

_DEFAULT_POLICY_PATH = Path(__file__).parent.parent / "policies" / "token_policy.yaml"
_DEFAULT_DB_DIR = Path(os.getenv("VAULT_ROOT", "obsidian-vault")) / "00_meta" / "utog"


def _load_policy(path: Path = _DEFAULT_POLICY_PATH) -> dict[str, Any]:
    if path.exists():
        with open(path) as f:
            return yaml.safe_load(f) or {}
    return {}


# ── Response ─────────────────────────────────────────────────────────────────


@dataclass
class UTOGResponse:
    content: str
    cached: bool = False
    strategy: Strategy | None = None
    metrics: RequestMetrics | None = None
    raw_response: Any = None  # anthropic Message object when not cached

    @property
    def tokens_saved(self) -> int:
        return self.metrics.tokens_saved if self.metrics else 0

    @property
    def savings_pct(self) -> float:
        return self.metrics.savings_pct if self.metrics else 0.0

    def __str__(self) -> str:
        return self.content


# ── UTOG Gateway ─────────────────────────────────────────────────────────────


class UTOG:
    """
    Unified Token Optimization Gateway.

    Drop-in middleware between agents and the LLM that transparently applies:
      Cache → MCP Optimizer → Context Manager → Compression → LLM → Output Formatter

    Usage:
        utog = UTOG()
        response = utog.run(
            query="summarize the knowledge graph",
            context=large_doc,
            tools=[...mcp_tools...],
            system="You are a helpful assistant.",
        )
        print(response.content)
        print(f"Saved {response.savings_pct:.0f}% tokens")
    """

    def __init__(
        self,
        policy: dict[str, Any] | None = None,
        policy_path: Path | None = None,
        anthropic_api_key: str | None = None,
        db_dir: Path | str | None = None,
        model: str | None = None,
    ) -> None:
        # Load policy (file → overrides)
        self.policy = _load_policy(policy_path or _DEFAULT_POLICY_PATH)
        if policy:
            self.policy = {**self.policy, **policy}

        db_dir = Path(db_dir) if db_dir else _DEFAULT_DB_DIR
        db_dir.mkdir(parents=True, exist_ok=True)

        # LLM client (Anthropic only — no LiteLLM)
        import anthropic
        self._client = anthropic.Anthropic(
            api_key=anthropic_api_key or os.getenv("ANTHROPIC_API_KEY", "")
        )
        self._model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

        # Pipeline modules
        cache_cfg = self.policy.get("cache", {})
        self._cache = SemanticCache(
            db_path=db_dir / "cache.db",
            similarity_threshold=cache_cfg.get("similarity_threshold", 0.88),
            max_entries=cache_cfg.get("max_entries", 10_000),
            ttl_seconds=cache_cfg.get("ttl_seconds", 86400),
        )

        ctx_cfg = self.policy.get("context", {})
        self._context_mgr = ContextManager(
            db_path=db_dir / "contexts.db",
            chunk_size=ctx_cfg.get("chunk_size", 1000),
            top_k=ctx_cfg.get("top_k_chunks", 4),
            summary_max_chars=ctx_cfg.get("summary_max_tokens", 400) * 4,
        )

        comp_cfg = self.policy.get("compression", {})
        self._compressor = PromptCompressor(
            min_tokens_to_compress=comp_cfg.get("min_tokens_to_compress", 500),
            default_ratio=comp_cfg.get("default_ratio", 0.5),
            aggressive_ratio=comp_cfg.get("aggressive_ratio", 0.2),
            aggressive_threshold_tokens=comp_cfg.get("aggressive_threshold", 3000),
        )

        mcp_cfg = self.policy.get("mcp", {})
        self._mcp_compressor = MCPCompressor(
            max_description_chars=mcp_cfg.get("truncate_descriptions", 120),
            strip_optional=mcp_cfg.get("strip_optional_params", True),
        )
        self._mcp_loader = DynamicMCPLoader()

        self._router = Router(policy=self.policy)
        self._metrics = MetricsTracker(db_path=db_dir / "metrics.db")
        self._pare = PareOptimizer(
            max_output_chars=self.policy.get("output", {}).get("max_output_chars", 8000)
        )
        self._toon = TOONEncoder()
        self._qmd = QMDFormatter()

    # ── Public API ────────────────────────────────────────────────────────────

    def run(
        self,
        query: str,
        context: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        policy: dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> UTOGResponse:
        """
        Execute a request through the full UTOG optimization pipeline.

        Args:
            query:    The user query / prompt text.
            context:  Optional large context document.
            tools:    Optional list of MCP tool schemas.
            system:   Optional system prompt.
            messages: Optional existing message history (Anthropic format).
            policy:   Optional per-request policy overrides.
            max_tokens: Max output tokens (defaults to policy value).

        Returns:
            UTOGResponse with .content, .cached, .tokens_saved, .savings_pct
        """
        start = time.time()
        request_id = str(uuid.uuid4())[:8]
        effective_policy = {**self.policy, **(policy or {})}
        budget = effective_policy.get("token_budget", {})
        max_out = max_tokens or budget.get("max_output", 2000)

        # 1. Routing decision
        strategy = self._router.decide(query, context, tools, messages)

        # 2. Track original size
        original_chars = len(query) + len(context or "") + sum(
            len(str(t)) for t in (tools or [])
        )
        original_tokens = original_chars // 4

        # 3. Cache check
        ctx_hash = str(hash(context or ""))[:8]
        if strategy.use_cache and effective_policy.get("cache", {}).get("enabled", True):
            cached_entry = self._cache.get(query, ctx_hash)
            if cached_entry:
                m = RequestMetrics(
                    request_id=request_id,
                    original_input_tokens=original_tokens,
                    optimized_input_tokens=0,
                    output_tokens=len(cached_entry.response) // 4,
                    cache_hit=True,
                    modules_used=["cache"],
                    latency_ms=(time.time() - start) * 1000,
                )
                self._metrics.record(m)
                return UTOGResponse(
                    content=cached_entry.response,
                    cached=True,
                    strategy=strategy,
                    metrics=m,
                )

        # 4. MCP optimization
        optimized_tools = tools
        mcp_stripped = 0
        if strategy.compress_mcp_schemas and tools:
            if strategy.filter_mcp_tools:
                optimized_tools = self._mcp_compressor.filter_relevant(
                    tools, query,
                    max_tools=effective_policy.get("mcp", {}).get("max_tools_per_request", 8),
                )
                mcp_stripped = len(tools) - len(optimized_tools)
            optimized_tools, _ = self._mcp_compressor.compress_tools(
                optimized_tools or [], query
            )

        # 5. Context virtualization
        effective_context = context
        ctx_virtualized = False
        if strategy.virtualize_context and context:
            effective_context = self._context_mgr.virtualize(context, query=query)
            ctx_virtualized = True

        # 6. Prompt compression
        compressed = False
        final_query = query
        if strategy.compress_prompt and effective_policy.get("compression", {}).get("enabled", True):
            final_query, _ = self._compressor.compress(
                query + ("\n\n" + (effective_context or "") if effective_context else ""),
                query=query,
                target_ratio=strategy.compression_ratio,
            )
            effective_context = None  # already folded in
            compressed = True

        # 7. Build messages for LLM
        llm_messages = self._build_messages(
            final_query, effective_context, messages, strategy
        )

        # 8. Call LLM (Anthropic directly — no LiteLLM)
        call_kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_out,
            "messages": llm_messages,
        }
        if system:
            call_kwargs["system"] = system
        if optimized_tools:
            call_kwargs["tools"] = optimized_tools

        raw_response = self._client.messages.create(**call_kwargs)
        raw_content = raw_response.content[0].text if raw_response.content else ""

        # 9. Output optimization
        output_content = raw_content
        if strategy.optimize_output and effective_policy.get("output", {}).get("optimize", True):
            output_content, _ = self._pare.optimize(raw_content, strategy.output_type)

        # 10. Store in cache
        optimized_input_tokens = sum(
            len(str(m.get("content", ""))) // 4 for m in llm_messages
        )
        self._cache.set(
            query,
            output_content,
            token_stats={"input": optimized_input_tokens, "output": len(output_content) // 4},
            context_hash=ctx_hash,
        )

        # 11. Track metrics
        modules = []
        if strategy.use_cache:
            modules.append("cache-miss")
        if strategy.compress_mcp_schemas:
            modules.append("mcp-compress")
        if ctx_virtualized:
            modules.append("ctx-virtual")
        if compressed:
            modules.append("compress")
        if strategy.use_toon:
            modules.append("toon")
        if strategy.use_qmd:
            modules.append("qmd")
        if strategy.optimize_output:
            modules.append("pare")

        m = RequestMetrics(
            request_id=request_id,
            original_input_tokens=original_tokens,
            optimized_input_tokens=optimized_input_tokens,
            output_tokens=raw_response.usage.output_tokens if hasattr(raw_response, "usage") else len(raw_content) // 4,
            cache_hit=False,
            compressed=compressed,
            mcp_tools_stripped=mcp_stripped,
            context_virtualized=ctx_virtualized,
            modules_used=modules,
            latency_ms=(time.time() - start) * 1000,
        )
        self._metrics.record(m)

        return UTOGResponse(
            content=output_content,
            cached=False,
            strategy=strategy,
            metrics=m,
            raw_response=raw_response,
        )

    def _build_messages(
        self,
        query: str,
        context: str | None,
        messages: list[dict[str, Any]] | None,
        strategy: Strategy,
    ) -> list[dict[str, Any]]:
        """Build the Anthropic messages list from query + context."""
        if messages:
            # Append context + query to existing conversation
            user_content = query
            if context:
                user_content = f"[CONTEXT]\n{context}\n[/CONTEXT]\n\n{query}"
            return [*messages, {"role": "user", "content": user_content}]

        user_content = query
        if context:
            user_content = f"[CONTEXT]\n{context}\n[/CONTEXT]\n\n{query}"

        return [{"role": "user", "content": user_content}]

    # ── Convenience methods ───────────────────────────────────────────────────

    def run_rag(
        self,
        query: str,
        chunks: list[str | dict],
        system: str | None = None,
        **kwargs: Any,
    ) -> UTOGResponse:
        """Run a RAG query with QMD-formatted chunks."""
        prompt = self._qmd.format_rag_prompt(query, chunks)
        return self.run(prompt, system=system, **kwargs)

    def run_with_data(
        self,
        query: str,
        data: Any,
        system: str | None = None,
        **kwargs: Any,
    ) -> UTOGResponse:
        """Run with structured data — automatically TOON-encodes it."""
        toon_data = self._toon.encode(data)
        full_query = f"{query}\n\nDATA:\n{toon_data}"
        return self.run(full_query, system=system, **kwargs)

    # ── Observability ─────────────────────────────────────────────────────────

    def dashboard(self) -> str:
        return self._metrics.get_dashboard()

    def metrics_summary(self) -> dict[str, Any]:
        return self._metrics.get_summary()

    def cache_stats(self) -> dict[str, Any]:
        return self._cache.stats()

    def cache_clear(self) -> int:
        return self._cache.clear()

    def register_tool_group(
        self,
        name: str,
        tools: list[dict[str, Any]],
        keywords: list[str] | None = None,
    ) -> None:
        """Register static MCP tools with the dynamic loader."""
        self._mcp_loader.register_static(name, tools, keywords)
