"""Tests for the UTOG (Unified Token Optimization Gateway) system."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest


# ── SemanticCache ─────────────────────────────────────────────────────────────


class TestSemanticCache:
    def _make_cache(self, tmp_path: Path):
        from src.utog.cache.semantic_cache import SemanticCache
        return SemanticCache(db_path=tmp_path / "cache.db", similarity_threshold=0.5)

    def test_miss_on_empty(self, tmp_path):
        cache = self._make_cache(tmp_path)
        assert cache.get("what is GraphRAG?") is None

    def test_exact_hit(self, tmp_path):
        cache = self._make_cache(tmp_path)
        cache.set("what is GraphRAG?", "GraphRAG is a graph-based RAG system.", {})
        entry = cache.get("what is GraphRAG?")
        assert entry is not None
        assert "GraphRAG" in entry.response

    def test_semantic_hit(self, tmp_path):
        from src.utog.cache.semantic_cache import SemanticCache
        # Use a lower threshold to reliably test Jaccard-based semantic matching
        cache = SemanticCache(db_path=tmp_path / "cache_sem.db", similarity_threshold=0.3)
        cache.set("what is GraphRAG knowledge?", "GraphRAG uses graphs.", {})
        # "GraphRAG" and "knowledge" overlap → Jaccard ≥ 0.3
        entry = cache.get("explain GraphRAG knowledge system")
        assert entry is not None

    def test_different_query_miss(self, tmp_path):
        cache = self._make_cache(tmp_path)
        cache.set("what is Python?", "Python is a programming language.", {})
        entry = cache.get("what is the capital of France?")
        assert entry is None

    def test_cache_clear(self, tmp_path):
        cache = self._make_cache(tmp_path)
        cache.set("q1", "r1", {})
        cache.set("q2", "r2", {})
        n = cache.clear()
        assert n == 2
        assert cache.get("q1") is None

    def test_stats(self, tmp_path):
        cache = self._make_cache(tmp_path)
        cache.set("q", "r", {})
        stats = cache.stats()
        assert stats["entries"] == 1


# ── PromptCompressor ──────────────────────────────────────────────────────────


class TestPromptCompressor:
    def test_short_text_unchanged(self):
        from src.utog.compression.compressor import PromptCompressor
        comp = PromptCompressor(min_tokens_to_compress=500)
        text = "Short text."
        result, stats = comp.compress(text)
        assert result == text
        assert stats["tokens_saved"] == 0

    def test_compression_reduces_length(self):
        from src.utog.compression.compressor import PromptCompressor
        comp = PromptCompressor(min_tokens_to_compress=10)
        # 2000 char text
        text = ("This is a sample sentence about machine learning. " * 40)
        result, stats = comp.compress(text, query="machine learning", target_ratio=0.5)
        assert len(result) < len(text)
        assert stats["tokens_saved"] >= 0

    def test_whitespace_normalization(self):
        from src.utog.compression.compressor import PromptCompressor
        comp = PromptCompressor()
        text = "Line one.   \n\n\n\n\nLine two.   "
        result, _ = comp.compress(text, target_ratio=0.9)
        assert "\n\n\n" not in result
        assert "   " not in result

    def test_deduplication(self):
        from src.utog.compression.compressor import PromptCompressor
        comp = PromptCompressor(min_tokens_to_compress=5)
        text = "Important fact about AI.\n\nImportant fact about AI.\n\nSomething else."
        result, _ = comp.compress(text, target_ratio=0.9)
        assert result.count("Important fact about AI.") == 1

    def test_estimate_tokens(self):
        from src.utog.compression.compressor import PromptCompressor
        comp = PromptCompressor()
        assert comp.estimate_tokens("hello world") > 0
        assert comp.estimate_tokens("a" * 400) == 100


# ── MCPCompressor ─────────────────────────────────────────────────────────────


class TestMCPCompressor:
    def _sample_tool(self):
        return {
            "name": "read_file",
            "description": "Read the contents of a file from the filesystem. This tool allows you to access any file on the system by providing its absolute or relative path.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The absolute or relative path to the file you want to read.",
                    },
                    "encoding": {
                        "type": "string",
                        "description": "Character encoding to use. Defaults to UTF-8.",
                        "default": "utf-8",
                    },
                    "max_bytes": {
                        "type": "integer",
                        "description": "Maximum number of bytes to read. Optional.",
                    },
                },
                "required": ["path"],
            },
        }

    def test_compress_reduces_tokens(self):
        from src.utog.mcp.compressor import MCPCompressor
        comp = MCPCompressor()
        tool = self._sample_tool()
        compressed = comp.compress_tool(tool)
        orig = json.dumps(tool)
        new = json.dumps(compressed)
        assert len(new) < len(orig)

    def test_name_preserved(self):
        from src.utog.mcp.compressor import MCPCompressor
        comp = MCPCompressor()
        compressed = comp.compress_tool(self._sample_tool())
        assert compressed["name"] == "read_file"

    def test_required_param_kept(self):
        from src.utog.mcp.compressor import MCPCompressor
        comp = MCPCompressor(strip_optional=True)
        compressed = comp.compress_tool(self._sample_tool())
        props = compressed.get("input_schema", {}).get("properties", {})
        assert "path" in props

    def test_description_truncated(self):
        from src.utog.mcp.compressor import MCPCompressor
        comp = MCPCompressor(max_description_chars=50)
        compressed = comp.compress_tool(self._sample_tool())
        assert len(compressed["description"]) <= 51  # +1 for ellipsis

    def test_filter_relevant(self):
        from src.utog.mcp.compressor import MCPCompressor
        comp = MCPCompressor()
        tools = [
            {"name": "read_file", "description": "Read files from filesystem"},
            {"name": "github_search", "description": "Search GitHub repositories"},
            {"name": "web_fetch", "description": "Fetch web pages from the internet"},
        ]
        relevant = comp.filter_relevant(tools, "read a file", max_tools=1)
        assert relevant[0]["name"] == "read_file"

    def test_compress_multiple(self):
        from src.utog.mcp.compressor import MCPCompressor
        comp = MCPCompressor()
        tools = [self._sample_tool(), self._sample_tool()]
        compressed, stats = comp.compress_tools(tools)
        assert len(compressed) == 2
        assert stats["original_tokens"] > stats["optimized_tokens"]


# ── ContextManager ────────────────────────────────────────────────────────────


class TestContextManager:
    def test_store_and_retrieve(self, tmp_path):
        from src.utog.context.context_manager import ContextManager
        mgr = ContextManager(db_path=tmp_path / "ctx.db")
        content = "Section one about graphs.\n\nSection two about RAG systems.\n\nSection three about embeddings."
        ref_id = mgr.store(content)
        assert ref_id.startswith("ctx_")
        full = mgr.retrieve_full(ref_id)
        assert full == content

    def test_summary_generated(self, tmp_path):
        from src.utog.context.context_manager import ContextManager
        mgr = ContextManager(db_path=tmp_path / "ctx.db")
        content = "# Main Topic\n\nThis is a detailed explanation.\n\n## Sub-topic\n\nMore detail here."
        ref_id = mgr.store(content)
        summary = mgr.get_summary(ref_id)
        assert summary  # non-empty
        assert len(summary) <= mgr.summary_max_chars + 10

    def test_virtualize_compresses(self, tmp_path):
        from src.utog.context.context_manager import ContextManager
        # Use summary_max_chars much smaller than content to guarantee compression
        mgr = ContextManager(db_path=tmp_path / "ctx.db", chunk_size=200, summary_max_chars=100)
        content = "# Knowledge Graphs\n\n" + ("Long paragraph about knowledge graphs. " * 100)
        virtual = mgr.virtualize(content, query="knowledge graphs")
        assert len(virtual) < len(content)
        assert "ctx_" in virtual

    def test_relevant_chunks(self, tmp_path):
        from src.utog.context.context_manager import ContextManager
        mgr = ContextManager(db_path=tmp_path / "ctx.db", top_k=1)
        content = (
            "Python is a programming language used for data science.\n\n"
            "Kubernetes is a container orchestration platform.\n\n"
            "Neural networks are used in deep learning models."
        )
        ref_id = mgr.store(content)
        chunks = mgr.get_relevant_chunks(ref_id, "deep learning neural network")
        assert "neural" in chunks.lower() or "learning" in chunks.lower()

    def test_dedup_on_same_content(self, tmp_path):
        from src.utog.context.context_manager import ContextManager
        mgr = ContextManager(db_path=tmp_path / "ctx.db")
        content = "Same content stored twice."
        r1 = mgr.store(content)
        r2 = mgr.store(content)
        assert r1 == r2  # same ref_id — not duplicated


# ── TOONEncoder ───────────────────────────────────────────────────────────────


class TestTOONEncoder:
    def test_encode_records(self):
        from src.utog.structured.toon import TOONEncoder
        enc = TOONEncoder()
        records = [
            {"name": "Alice", "age": 30, "city": "Paris"},
            {"name": "Bob", "age": 25, "city": "London"},
        ]
        result = enc.encode(records)
        assert result.startswith("SCHEMA:")
        assert "Alice" in result
        assert "Bob" in result

    def test_roundtrip_records(self):
        from src.utog.structured.toon import TOONEncoder
        enc = TOONEncoder()
        records = [{"name": "Alice", "score": "95"}, {"name": "Bob", "score": "87"}]
        encoded = enc.encode(records)
        decoded = enc.decode_records(encoded)
        assert decoded[0]["name"] == "Alice"
        assert decoded[1]["name"] == "Bob"

    def test_encode_dict(self):
        from src.utog.structured.toon import TOONEncoder
        enc = TOONEncoder()
        d = {"key1": "value1", "key2": None, "key3": "value3"}
        result = enc.encode(d)
        assert "key1" in result
        assert "key2" not in result  # null stripped

    def test_savings_estimate(self):
        from src.utog.structured.toon import TOONEncoder
        records = [{"name": f"Person {i}", "age": i, "active": True} for i in range(100)]
        savings = TOONEncoder.estimate_savings(records)
        assert savings["toon_tokens"] < savings["json_tokens"]
        assert savings["reduction_pct"] > 0

    def test_from_json(self):
        from src.utog.structured.toon import TOONEncoder
        data = json.dumps([{"a": 1, "b": 2}])
        result = TOONEncoder.from_json(data)
        assert "SCHEMA:a,b" in result


# ── QMDFormatter ──────────────────────────────────────────────────────────────


class TestQMDFormatter:
    def test_rag_prompt(self):
        from src.utog.structured.qmd import QMDFormatter
        fmt = QMDFormatter()
        result = fmt.format_rag_prompt(
            "What is RAG?",
            ["RAG stands for Retrieval Augmented Generation.", "RAG improves accuracy."],
        )
        assert "What is RAG?" in result
        assert "[1]" in result
        assert "RAG stands" in result

    def test_rag_prompt_caps_chunks(self):
        from src.utog.structured.qmd import QMDFormatter
        fmt = QMDFormatter(max_chunks=3)
        chunks = [f"Chunk {i}" for i in range(10)]
        result = fmt.format_rag_prompt("q", chunks)
        assert "[4]" not in result

    def test_strip_boilerplate(self):
        from src.utog.structured.qmd import QMDFormatter
        prompt = "Please could you explain RAG to me."
        result = QMDFormatter.strip_boilerplate(prompt)
        assert "Please" not in result
        assert "RAG" in result

    def test_extraction_prompt_json(self):
        from src.utog.structured.qmd import QMDFormatter
        fmt = QMDFormatter()
        result = fmt.format_extraction_prompt("some content", ["name", "date"])
        assert '"name"' in result
        assert "JSON" in result


# ── PareOptimizer ─────────────────────────────────────────────────────────────


class TestPareOptimizer:
    def test_detect_json(self):
        from src.utog.output.pare import PareOptimizer
        pare = PareOptimizer()
        assert pare.detect_type('{"key": "value"}') == "json"

    def test_detect_log(self):
        from src.utog.output.pare import PareOptimizer
        pare = PareOptimizer()
        log = "[INFO] Starting process\n[ERROR] Failed to connect\n[WARN] Retrying"
        assert pare.detect_type(log) == "log"

    def test_optimize_json_minifies(self):
        from src.utog.output.pare import PareOptimizer
        pare = PareOptimizer()
        data = json.dumps({"key": "value", "list": [1, 2, 3]}, indent=2)
        result, stats = pare.optimize(data, "json")
        assert "\n" not in result  # minified
        assert stats["tokens_saved"] >= 0

    def test_optimize_log_extracts_errors(self):
        from src.utog.output.pare import PareOptimizer
        pare = PareOptimizer()
        log = (
            "[INFO] Starting up\n"
            "[INFO] Loading config\n"
            "[ERROR] Connection refused\n"
            "[INFO] Retrying...\n"
            "[INFO] Step 4\n"
            "[INFO] Step 5\n"
        )
        result, _ = pare.optimize(log, "log")
        assert "Connection refused" in result

    def test_optimize_prose_removes_filler(self):
        from src.utog.output.pare import PareOptimizer
        pare = PareOptimizer()
        text = "Of course! I'd be happy to explain RAG."
        result, _ = pare.optimize(text, "prose")
        assert "Of course" not in result
        assert "RAG" in result

    def test_caps_at_max_chars(self):
        from src.utog.output.pare import PareOptimizer
        pare = PareOptimizer(max_output_chars=100)
        long_text = "x" * 1000
        result, _ = pare.optimize(long_text, "prose")
        assert len(result) <= 120  # 100 + truncation suffix


# ── Router ────────────────────────────────────────────────────────────────────


class TestRouter:
    def test_short_query_no_compression(self):
        from src.utog.core.router import Router
        r = Router()
        s = r.decide("what is RAG?")
        assert not s.compress_prompt

    def test_large_context_triggers_virtualization(self):
        from src.utog.core.router import Router
        r = Router(policy={"context": {"virtualization_threshold": 100}})
        big_ctx = "x" * 200
        s = r.decide("query", context=big_ctx)
        assert s.virtualize_context

    def test_tools_triggers_mcp_compression(self):
        from src.utog.core.router import Router
        r = Router()
        tools = [{"name": "tool1"}, {"name": "tool2"}, {"name": "tool3"}, {"name": "tool4"}]
        s = r.decide("query", tools=tools)
        assert s.compress_mcp_schemas
        assert s.filter_mcp_tools

    def test_code_context_sets_output_type(self):
        from src.utog.core.router import Router
        r = Router()
        s = r.decide("fix the bug", context="```python\ndef foo():\n    pass\n```")
        assert s.output_type == "code"

    def test_strategy_describe(self):
        from src.utog.core.router import Strategy
        s = Strategy(use_cache=True, compress_mcp_schemas=True)
        desc = s.describe()
        assert "cache" in desc
        assert "mcp-compress" in desc


# ── MetricsTracker ────────────────────────────────────────────────────────────


class TestMetricsTracker:
    def test_record_and_summary(self, tmp_path):
        from src.utog.metrics.tracker import MetricsTracker, RequestMetrics
        tracker = MetricsTracker(db_path=tmp_path / "metrics.db")
        m = RequestMetrics(
            request_id="test-1",
            original_input_tokens=1000,
            optimized_input_tokens=300,
            output_tokens=200,
            cache_hit=False,
        )
        tracker.record(m)
        summary = tracker.get_summary()
        assert summary["total_requests"] == 1
        assert summary["total_tokens_saved"] == 700

    def test_cache_hit_tracking(self, tmp_path):
        from src.utog.metrics.tracker import MetricsTracker, RequestMetrics
        tracker = MetricsTracker(db_path=tmp_path / "metrics.db")
        for i in range(5):
            m = RequestMetrics(
                request_id=f"req-{i}",
                original_input_tokens=100,
                optimized_input_tokens=50 if i % 2 else 0,
                cache_hit=(i % 2 == 0),
            )
            tracker.record(m)
        summary = tracker.get_summary()
        assert summary["cache_hits"] == 3

    def test_dashboard_output(self, tmp_path):
        from src.utog.metrics.tracker import MetricsTracker, RequestMetrics
        tracker = MetricsTracker(db_path=tmp_path / "metrics.db")
        tracker.record(RequestMetrics(request_id="x", original_input_tokens=500, optimized_input_tokens=200))
        dashboard = tracker.get_dashboard()
        assert "Token Savings" in dashboard
        assert "Cache" in dashboard


# ── DynamicMCPLoader ──────────────────────────────────────────────────────────


class TestDynamicMCPLoader:
    def test_register_and_load(self):
        from src.utog.mcp.dynamic_loader import DynamicMCPLoader
        loader = DynamicMCPLoader()
        tools = [{"name": "read_file"}, {"name": "write_file"}]
        loader.register_static("filesystem", tools, keywords=["file", "read", "write"])
        loaded = loader.load("filesystem")
        assert len(loaded) == 2

    def test_auto_detect(self):
        from src.utog.mcp.dynamic_loader import DynamicMCPLoader
        loader = DynamicMCPLoader()
        loader.register_static("github", [{"name": "github_search"}], keywords=["github", "repo", "pull", "issue"])
        loader.register_static("filesystem", [{"name": "read_file"}], keywords=["file", "read", "path"])
        loaded = loader.load_for_query("read a file from disk")
        assert any(t["name"] == "read_file" for t in loaded)

    def test_lazy_loading(self):
        from src.utog.mcp.dynamic_loader import DynamicMCPLoader
        call_count = {"n": 0}

        def expensive_loader():
            call_count["n"] += 1
            return [{"name": "expensive_tool"}]

        loader = DynamicMCPLoader()
        loader.register("heavy", expensive_loader)

        assert call_count["n"] == 0  # not called yet
        loader.load("heavy")
        assert call_count["n"] == 1
        loader.load("heavy")
        assert call_count["n"] == 1  # cached, not called again

    def test_unload(self):
        from src.utog.mcp.dynamic_loader import DynamicMCPLoader
        loader = DynamicMCPLoader()
        loader.register_static("grp", [{"name": "t"}])
        loader.load("grp")
        loader.unload("grp")
        assert "grp" not in loader._loaded
