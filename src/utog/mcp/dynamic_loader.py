"""UTOG Dynamic MCP Loader — lazy-loads tools on demand to avoid paying schema tokens upfront."""

from __future__ import annotations

import re
from typing import Any, Callable


class DynamicMCPLoader:
    """
    Manages a registry of MCP tool loaders. Tools are not materialized until
    explicitly requested, avoiding the token overhead of including all schemas.

    Usage:
        loader = DynamicMCPLoader()
        loader.register("github", lambda: [...])
        loader.register("filesystem", lambda: [...])

        # Only loads and returns tools relevant to query
        tools = loader.load_for_query("read file README.md", ["filesystem"])
    """

    def __init__(self) -> None:
        # name → loader callable (returns list of tool dicts)
        self._registry: dict[str, Callable[[], list[dict[str, Any]]]] = {}
        # Cached loaded tools
        self._loaded: dict[str, list[dict[str, Any]]] = {}
        # Keywords that suggest tool relevance
        self._hints: dict[str, list[str]] = {}

    def register(
        self,
        name: str,
        loader: Callable[[], list[dict[str, Any]]],
        keywords: list[str] | None = None,
    ) -> None:
        """Register a tool group with an optional keyword hint list."""
        self._registry[name] = loader
        if keywords:
            self._hints[name] = [k.lower() for k in keywords]

    def register_static(
        self,
        name: str,
        tools: list[dict[str, Any]],
        keywords: list[str] | None = None,
    ) -> None:
        """Register pre-built (static) tools directly."""
        self.register(name, lambda t=tools: t, keywords)

    def load(self, name: str) -> list[dict[str, Any]]:
        """Load (and cache) a named tool group."""
        if name not in self._loaded:
            loader = self._registry.get(name)
            if loader is None:
                raise KeyError(f"No tool group registered: '{name}'")
            self._loaded[name] = loader()
        return self._loaded[name]

    def load_multiple(self, names: list[str]) -> list[dict[str, Any]]:
        """Load and flatten multiple tool groups."""
        result = []
        for name in names:
            result.extend(self.load(name))
        return result

    def load_for_query(
        self,
        query: str,
        explicit: list[str] | None = None,
        max_groups: int = 4,
    ) -> list[dict[str, Any]]:
        """
        Smart load: uses explicit list if provided, otherwise auto-detects
        relevant tool groups from query keywords.
        """
        if explicit:
            return self.load_multiple(explicit)

        return self.load_multiple(self._auto_detect(query, max_groups))

    def _auto_detect(self, query: str, max_groups: int) -> list[str]:
        """Detect which tool groups are relevant by keyword matching."""
        query_lower = query.lower()
        query_words = set(re.findall(r"\w+", query_lower))

        scored: list[tuple[float, str]] = []
        for name, hints in self._hints.items():
            if not hints:
                continue
            hint_words = set(w for h in hints for w in h.split())
            score = len(query_words & hint_words) / max(len(hint_words), 1)
            if score > 0:
                scored.append((score, name))

        scored.sort(reverse=True)
        return [name for _, name in scored[:max_groups]]

    def list_registered(self) -> list[str]:
        return list(self._registry.keys())

    def unload(self, name: str) -> None:
        """Evict a cached tool group to free memory."""
        self._loaded.pop(name, None)

    def unload_all(self) -> None:
        self._loaded.clear()
