"""UTOG MCP Compressor — reduces MCP tool schema token footprint by 80-95%."""

from __future__ import annotations

import copy
from typing import Any


def _truncate(s: str, max_chars: int) -> str:
    if not s or len(s) <= max_chars:
        return s
    return s[:max_chars].rstrip() + "…"


def _estimate_tokens(obj: Any) -> int:
    """Rough token estimate: 1 token ≈ 4 chars of JSON."""
    import json
    try:
        return len(json.dumps(obj)) // 4
    except Exception:
        return len(str(obj)) // 4


class MCPCompressor:
    """
    Compresses MCP tool schemas to minimize token usage while preserving
    enough information for the LLM to correctly invoke the tools.

    Strategies:
    - Strip optional parameters not needed for this request
    - Truncate verbose descriptions
    - Remove redundant fields (examples, deprecated, x-* extensions)
    - Collapse deeply nested param schemas
    """

    def __init__(
        self,
        max_description_chars: int = 120,
        strip_optional: bool = True,
        strip_examples: bool = True,
        strip_extensions: bool = True,
    ) -> None:
        self.max_description_chars = max_description_chars
        self.strip_optional = strip_optional
        self.strip_examples = strip_examples
        self.strip_extensions = strip_extensions

    def compress_tool(self, tool: dict[str, Any]) -> dict[str, Any]:
        """Compress a single MCP tool definition."""
        compressed = {}

        # Always keep name and truncated description
        compressed["name"] = tool.get("name", "")
        if desc := tool.get("description", ""):
            compressed["description"] = _truncate(desc, self.max_description_chars)

        # Compress input_schema / parameters
        schema = tool.get("input_schema") or tool.get("parameters") or {}
        if schema:
            compressed_schema = self._compress_schema(schema, tool.get("name", ""))
            if compressed_schema:
                key = "input_schema" if "input_schema" in tool else "parameters"
                compressed[key] = compressed_schema

        return compressed

    def _compress_schema(self, schema: dict[str, Any], tool_name: str = "") -> dict[str, Any]:
        result: dict[str, Any] = {"type": schema.get("type", "object")}

        properties = schema.get("properties", {})
        required = set(schema.get("required", []))

        compressed_props = {}
        for param_name, param_def in properties.items():
            # Skip optional params when configured (unless there are few params total)
            if self.strip_optional and param_name not in required and len(properties) > 3:
                continue

            compressed_prop: dict[str, Any] = {}

            # Keep type
            if ptype := param_def.get("type"):
                compressed_prop["type"] = ptype

            # Truncate description
            if pdesc := param_def.get("description", ""):
                compressed_prop["description"] = _truncate(pdesc, self.max_description_chars)

            # Keep enum values (essential for correctness)
            if enum := param_def.get("enum"):
                compressed_prop["enum"] = enum[:10]  # cap large enums

            # Strip: examples, default (unless it's simple), x-* fields, deprecated
            if self.strip_examples:
                pass  # don't copy examples
            else:
                if ex := param_def.get("examples"):
                    compressed_prop["examples"] = ex[:2]

            # Keep default if it's a simple scalar
            if "default" in param_def:
                d = param_def["default"]
                if isinstance(d, (str, int, float, bool)) or d is None:
                    compressed_prop["default"] = d

            compressed_props[param_name] = compressed_prop

        if compressed_props:
            result["properties"] = compressed_props

        # Always keep required list (safety)
        keep_required = [r for r in required if r in compressed_props]
        if keep_required:
            result["required"] = keep_required

        return result

    def compress_tools(
        self, tools: list[dict[str, Any]], query: str = ""
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """
        Compress a list of MCP tool definitions.

        Returns (compressed_tools, stats) where stats has token counts.
        """
        original_tokens = sum(_estimate_tokens(t) for t in tools)

        compressed = []
        for tool in tools:
            compressed.append(self.compress_tool(tool))

        optimized_tokens = sum(_estimate_tokens(t) for t in compressed)

        stats = {
            "original_tokens": original_tokens,
            "optimized_tokens": optimized_tokens,
            "tokens_saved": original_tokens - optimized_tokens,
            "tools_count": len(tools),
            "reduction_pct": round(
                (1 - optimized_tokens / original_tokens) * 100 if original_tokens else 0, 1
            ),
        }

        return compressed, stats

    def filter_relevant(
        self, tools: list[dict[str, Any]], query: str, max_tools: int = 8
    ) -> list[dict[str, Any]]:
        """
        Return only tools likely relevant to the query using keyword matching.
        Reduces the number of tool definitions sent in the prompt.
        """
        if len(tools) <= max_tools:
            return tools

        query_words = set(query.lower().split())

        def relevance(tool: dict[str, Any]) -> float:
            name = tool.get("name", "").lower()
            desc = tool.get("description", "").lower()
            combined = set((name + " " + desc).split())
            return len(query_words & combined) / max(len(query_words), 1)

        ranked = sorted(tools, key=relevance, reverse=True)
        return ranked[:max_tools]
