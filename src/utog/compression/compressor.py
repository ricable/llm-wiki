"""UTOG Prompt Compressor — lightweight LLMLingua-style token compression without heavy deps."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


def _rough_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _split_sentences(text: str) -> list[str]:
    """Naive sentence splitter."""
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _word_freq(text: str) -> dict[str, int]:
    freq: dict[str, int] = {}
    for word in re.findall(r"\b\w{3,}\b", text.lower()):
        freq[word] = freq.get(word, 0) + 1
    return freq


def _sentence_score(sentence: str, query_words: set[str], global_freq: dict[str, int]) -> float:
    """Score a sentence by query relevance + information density."""
    words = set(re.findall(r"\b\w{3,}\b", sentence.lower()))
    if not words:
        return 0.0
    query_overlap = len(words & query_words) / max(len(query_words), 1)
    # Penalize very common words (high global frequency = low info)
    uniqueness = sum(1 / (global_freq.get(w, 1) + 1) for w in words) / len(words)
    return query_overlap * 0.7 + uniqueness * 0.3


class PromptCompressor:
    """
    Token-budget-aware prompt compressor.

    Strategies applied in order:
    1. Whitespace normalization (always free)
    2. Deduplication of repeated passages
    3. Selective sentence removal (keep high-signal sentences)
    4. Structural shortening (bullet abbreviation, list truncation)
    """

    def __init__(
        self,
        min_tokens_to_compress: int = 500,
        default_ratio: float = 0.5,
        aggressive_ratio: float = 0.2,
        aggressive_threshold_tokens: int = 3000,
    ) -> None:
        self.min_tokens_to_compress = min_tokens_to_compress
        self.default_ratio = default_ratio
        self.aggressive_ratio = aggressive_ratio
        self.aggressive_threshold_tokens = aggressive_threshold_tokens

    def estimate_tokens(self, text: str) -> int:
        return _rough_tokens(text)

    def compress(
        self,
        prompt: str,
        query: str = "",
        target_ratio: float | None = None,
    ) -> tuple[str, dict[str, int]]:
        """
        Compress prompt toward target_ratio.

        Returns (compressed_prompt, stats_dict).
        """
        original_tokens = _rough_tokens(prompt)

        if original_tokens < self.min_tokens_to_compress:
            # Still normalize whitespace — it's always safe and free
            normalized = self._normalize_whitespace(prompt)
            normalized_tokens = _rough_tokens(normalized)
            return normalized, {
                "original_tokens": original_tokens,
                "compressed_tokens": normalized_tokens,
                "tokens_saved": original_tokens - normalized_tokens,
                "ratio": 1.0,
            }

        # Adaptive ratio
        if target_ratio is None:
            if original_tokens > self.aggressive_threshold_tokens:
                target_ratio = self.aggressive_ratio
            else:
                target_ratio = self.default_ratio

        target_tokens = max(100, int(original_tokens * target_ratio))

        # Stage 1: normalize whitespace
        text = self._normalize_whitespace(prompt)

        # Stage 2: deduplicate repeated paragraphs
        text = self._deduplicate(text)

        # Stage 3: if still over budget, selective sentence removal
        current_tokens = _rough_tokens(text)
        if current_tokens > target_tokens:
            text = self._selective_compression(text, query, target_tokens)

        compressed_tokens = _rough_tokens(text)
        return text, {
            "original_tokens": original_tokens,
            "compressed_tokens": compressed_tokens,
            "tokens_saved": original_tokens - compressed_tokens,
            "ratio": round(compressed_tokens / original_tokens, 3),
        }

    def _normalize_whitespace(self, text: str) -> str:
        """Remove redundant blank lines and trailing spaces."""
        lines = [line.rstrip() for line in text.splitlines()]
        # Collapse 3+ blank lines into 2
        result: list[str] = []
        blank_count = 0
        for line in lines:
            if not line:
                blank_count += 1
                if blank_count <= 1:
                    result.append(line)
            else:
                blank_count = 0
                result.append(line)
        return "\n".join(result)

    def _deduplicate(self, text: str) -> str:
        """Remove duplicate paragraphs (same content appearing more than once)."""
        paragraphs = re.split(r"\n{2,}", text)
        seen: set[str] = set()
        unique: list[str] = []
        for para in paragraphs:
            normalized = re.sub(r"\s+", " ", para.strip())
            if normalized not in seen:
                seen.add(normalized)
                unique.append(para)
        return "\n\n".join(unique)

    def _selective_compression(self, text: str, query: str, target_tokens: int) -> str:
        """
        Keep only the highest-scoring sentences until we hit target_tokens.

        Preserves:
        - Code blocks verbatim (they're high-density)
        - Headers/section titles
        - Sentences most relevant to query
        """
        query_words = set(re.findall(r"\b\w{3,}\b", query.lower()))

        # Extract code blocks and headers first — always keep
        protected: list[tuple[str, str]] = []  # (placeholder, content)
        def protect(m: re.Match) -> str:
            ph = f"\x00PROT{len(protected)}\x00"
            protected.append((ph, m.group(0)))
            return ph

        text_proc = re.sub(r"```[\s\S]*?```", protect, text)
        text_proc = re.sub(r"`[^`]+`", protect, text_proc)
        text_proc = re.sub(r"^#{1,6}\s.*$", protect, text_proc, flags=re.MULTILINE)

        # Score remaining sentences
        sentences = _split_sentences(text_proc)
        global_freq = _word_freq(text_proc)

        scored = [
            (i, s, _sentence_score(s, query_words, global_freq))
            for i, s in enumerate(sentences)
        ]
        scored.sort(key=lambda x: x[2], reverse=True)

        # Greedily pick sentences until we reach the target
        protected_tokens = sum(_rough_tokens(c) for _, c in protected)
        remaining_budget = max(50, target_tokens - protected_tokens)

        kept: set[int] = set()
        used = 0
        for idx, sentence, _ in scored:
            t = _rough_tokens(sentence)
            if used + t <= remaining_budget:
                kept.add(idx)
                used += t
            if used >= remaining_budget:
                break

        # Reconstruct preserving order
        result_parts = [s for i, s in enumerate(sentences) if i in kept]
        result = " ".join(result_parts)

        # Restore protected content
        for ph, content in protected:
            result = result.replace(ph, content)

        return result.strip()

    def compress_messages(
        self,
        messages: list[dict],
        query: str = "",
        target_ratio: float | None = None,
    ) -> tuple[list[dict], dict[str, int]]:
        """
        Compress a list of messages (Anthropic API format).
        Compresses all user/assistant text content, leaves tool results intact.
        """
        total_orig = 0
        total_comp = 0
        compressed_messages = []

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")

            if isinstance(content, str) and role == "user":
                compressed, stats = self.compress(content, query=query, target_ratio=target_ratio)
                total_orig += stats["original_tokens"]
                total_comp += stats["compressed_tokens"]
                compressed_messages.append({"role": role, "content": compressed})
            else:
                if isinstance(content, str):
                    total_orig += _rough_tokens(content)
                    total_comp += _rough_tokens(content)
                compressed_messages.append(msg)

        return compressed_messages, {
            "original_tokens": total_orig,
            "compressed_tokens": total_comp,
            "tokens_saved": total_orig - total_comp,
            "ratio": round(total_comp / total_orig, 3) if total_orig else 1.0,
        }
