"""UTOG QMD — Query-centric Markdown formatter for structured RAG/doc prompts."""

from __future__ import annotations

import re
import textwrap
from typing import Any


class QMDFormatter:
    """
    Formats prompts for RAG and document workflows in a token-efficient
    structured style. Replaces verbose prose wrappers with compact,
    high-signal templates.
    """

    def __init__(self, max_chunk_chars: int = 1200, max_chunks: int = 6) -> None:
        self.max_chunk_chars = max_chunk_chars
        self.max_chunks = max_chunks

    def format_rag_prompt(
        self,
        query: str,
        chunks: list[str | dict],
        instruction: str = "Answer based on the provided context.",
    ) -> str:
        """
        Formats retrieved chunks into a compact RAG prompt.

        Input chunks can be strings or dicts with 'content'/'source' keys.
        """
        formatted_chunks = []
        for i, chunk in enumerate(chunks[: self.max_chunks]):
            if isinstance(chunk, dict):
                content = chunk.get("content", chunk.get("text", str(chunk)))
                source = chunk.get("source", chunk.get("file", ""))
                source_tag = f" [{source}]" if source else ""
                content = content[: self.max_chunk_chars]
                formatted_chunks.append(f"[{i+1}{source_tag}]\n{content}")
            else:
                formatted_chunks.append(f"[{i+1}]\n{str(chunk)[: self.max_chunk_chars]}")

        chunks_section = "\n\n".join(formatted_chunks)

        return f"""\
Q: {query}

CONTEXT:
{chunks_section}

{instruction}"""

    def format_doc_prompt(
        self,
        doc: str,
        query: str,
        doc_label: str = "Document",
        instruction: str = "Extract the answer to the query from the document.",
    ) -> str:
        """Formats a document for analysis with a specific query."""
        truncated_doc = doc[: self.max_chunk_chars * self.max_chunks]
        return f"""\
Q: {query}

{doc_label.upper()}:
{truncated_doc}

{instruction}"""

    def format_multi_source_prompt(
        self,
        query: str,
        sources: list[dict[str, str]],
        instruction: str = "Synthesize an answer from all sources.",
    ) -> str:
        """
        Formats multiple named sources into a compact synthesis prompt.

        sources: [{"name": "...", "content": "..."}]
        """
        parts = []
        for s in sources[: self.max_chunks]:
            name = s.get("name", "Source")
            content = s.get("content", "")[:self.max_chunk_chars]
            parts.append(f"[{name}]\n{content}")

        return f"""\
QUERY: {query}

SOURCES:
{"---".join(parts)}

{instruction}"""

    def format_extraction_prompt(
        self,
        content: str,
        fields: list[str],
        output_format: str = "json",
    ) -> str:
        """
        Formats a structured extraction prompt.

        fields: list of field names to extract
        output_format: "json" | "table" | "list"
        """
        fields_str = ", ".join(f'"{f}"' for f in fields)

        if output_format == "json":
            schema = "{" + ", ".join(f'"{f}": "..."' for f in fields) + "}"
            fmt_instruction = f"Return JSON: {schema}"
        elif output_format == "table":
            fmt_instruction = "Return a markdown table with columns: " + " | ".join(fields)
        else:
            fmt_instruction = "Return a list with fields: " + ", ".join(fields)

        truncated = content[: self.max_chunk_chars * 3]
        return f"""\
Extract [{fields_str}] from the text.
{fmt_instruction}

TEXT:
{truncated}"""

    def format_chat_with_context(
        self,
        messages: list[dict[str, str]],
        context: str,
        max_context_chars: int = 2000,
    ) -> list[dict[str, str]]:
        """
        Prepend a compressed context block to a message list.
        Mutates a copy of messages, not in-place.
        """
        truncated_ctx = context[:max_context_chars]
        system_ctx = f"[CONTEXT]\n{truncated_ctx}\n[/CONTEXT]"

        result = list(messages)
        if result and result[0].get("role") == "system":
            result[0] = {
                "role": "system",
                "content": result[0]["content"] + "\n\n" + system_ctx,
            }
        else:
            result.insert(0, {"role": "user", "content": system_ctx})

        return result

    @staticmethod
    def strip_boilerplate(prompt: str) -> str:
        """
        Remove common verbose LLM prompt boilerplate phrases to save tokens.
        """
        patterns = [
            r"(?i)please\s+",
            r"(?i)could\s+you\s+",
            r"(?i)i\s+would\s+like\s+you\s+to\s+",
            r"(?i)as\s+an?\s+ai\s+assistant[,.]?\s*",
            r"(?i)based\s+on\s+the\s+(following|above|provided)\s+",
            r"(?i)your\s+task\s+is\s+to\s+",
            r"(?i)in\s+order\s+to\s+",
        ]
        result = prompt
        for pat in patterns:
            result = re.sub(pat, "", result)
        return re.sub(r" {2,}", " ", result).strip()
