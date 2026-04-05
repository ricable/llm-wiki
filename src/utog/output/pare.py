"""UTOG Pare — output optimizer that converts verbose LLM output into compact, structured form."""

from __future__ import annotations

import json
import re
from typing import Any


def _rough_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class PareOptimizer:
    """
    Optimizes LLM output for downstream consumption:

    - CLI logs → extract structured key:value lines, drop noise
    - JSON → minify and truncate oversized arrays
    - Markdown prose → compress repeated sections
    - Code → keep as-is (already dense)
    """

    def __init__(self, max_output_chars: int = 8000) -> None:
        self.max_output_chars = max_output_chars

    def optimize(self, output: str, output_type: str = "auto") -> tuple[str, dict[str, Any]]:
        """
        Optimize output string. Returns (optimized, stats).

        output_type: "auto" | "log" | "json" | "markdown" | "code" | "prose"
        """
        original_tokens = _rough_tokens(output)

        if output_type == "auto":
            output_type = self.detect_type(output)

        if output_type == "json":
            optimized = self._optimize_json(output)
        elif output_type == "log":
            optimized = self._optimize_log(output)
        elif output_type == "markdown":
            optimized = self._optimize_markdown(output)
        elif output_type == "code":
            optimized = output  # code is already dense; don't touch
        else:
            optimized = self._optimize_prose(output)

        # Final safety cap
        if len(optimized) > self.max_output_chars:
            optimized = optimized[: self.max_output_chars] + "\n…[truncated]"

        optimized_tokens = _rough_tokens(optimized)
        return optimized, {
            "output_type": output_type,
            "original_tokens": original_tokens,
            "optimized_tokens": optimized_tokens,
            "tokens_saved": original_tokens - optimized_tokens,
            "reduction_pct": round(
                (1 - optimized_tokens / original_tokens) * 100 if original_tokens else 0, 1
            ),
        }

    def detect_type(self, output: str) -> str:
        """Heuristically detect the type of output."""
        stripped = output.strip()

        # JSON detection
        if (stripped.startswith("{") and stripped.endswith("}")) or (
            stripped.startswith("[") and stripped.endswith("]")
        ):
            try:
                json.loads(stripped)
                return "json"
            except json.JSONDecodeError:
                pass

        # Code block detection
        if "```" in stripped or re.search(r"^\s{4}", stripped, re.MULTILINE):
            code_lines = sum(1 for l in stripped.splitlines() if l.startswith("    ") or l.startswith("```"))
            total_lines = max(len(stripped.splitlines()), 1)
            if code_lines / total_lines > 0.3:
                return "code"

        # CLI log detection
        log_patterns = [
            r"^\d{4}-\d{2}-\d{2}",                      # ISO timestamps
            r"^\[(INFO|ERROR|WARN|DEBUG|TRACE|FATAL)\]",  # bracket log levels
            r"^(INFO|ERROR|WARN|DEBUG|TRACE|FATAL)[:\s]", # bare log levels
            r"^[A-Z_]+:\s",                               # KEY: message style
            r"^\s+at\s+\w+",                              # stack traces
            r"Traceback \(most recent",                   # Python tracebacks
        ]
        log_score = sum(
            1 for pat in log_patterns
            if re.search(pat, stripped, re.MULTILINE)
        )
        if log_score >= 1:
            return "log"

        # Markdown detection
        md_patterns = [r"^#{1,6}\s", r"^\*\*", r"^\|.*\|", r"^- "]
        md_score = sum(
            1 for pat in md_patterns
            if re.search(pat, stripped, re.MULTILINE)
        )
        if md_score >= 2:
            return "markdown"

        return "prose"

    def _optimize_json(self, output: str) -> str:
        """Minify JSON and truncate oversized arrays."""
        try:
            data = json.loads(output.strip())
            data = self._truncate_json(data)
            return json.dumps(data, separators=(",", ":"))
        except json.JSONDecodeError:
            return output

    def _truncate_json(self, obj: Any, max_array: int = 20, depth: int = 0) -> Any:
        if isinstance(obj, list):
            truncated = [self._truncate_json(x, max_array, depth + 1) for x in obj[:max_array]]
            if len(obj) > max_array:
                truncated.append(f"…+{len(obj) - max_array} more")
            return truncated
        if isinstance(obj, dict):
            return {k: self._truncate_json(v, max_array, depth + 1) for k, v in obj.items()}
        if isinstance(obj, str) and len(obj) > 500:
            return obj[:497] + "…"
        return obj

    def _optimize_log(self, output: str) -> str:
        """
        Extract signal from CLI logs:
        - Keep ERROR/WARN lines
        - Keep lines with key=value pairs
        - Deduplicate repeated identical lines
        - Drop ANSI escape codes
        """
        # Strip ANSI escapes
        ansi = re.compile(r"\x1b\[[0-9;]*m")
        lines = [ansi.sub("", l) for l in output.splitlines()]

        seen: set[str] = set()
        important: list[str] = []

        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue

            # Dedup
            sig = re.sub(r"\d{2}:\d{2}:\d{2}", "TIME", stripped)
            if sig in seen:
                continue
            seen.add(sig)

            # Priority: errors, warnings, key=value data lines
            is_error = bool(re.search(r"error|fail|exception|traceback", stripped, re.I))
            is_warn = bool(re.search(r"warn|deprecat", stripped, re.I))
            is_data = bool(re.search(r"\w+=\w+|: \w", stripped))
            is_result = bool(re.search(r"success|complete|done|saved|written", stripped, re.I))

            if is_error or is_warn or is_result or (is_data and len(stripped) < 200):
                important.append(stripped)

        return "\n".join(important) if important else output[:self.max_output_chars]

    def _optimize_markdown(self, output: str) -> str:
        """Remove excessive blank lines and truncate repeated sections."""
        lines = output.splitlines()
        result: list[str] = []
        blank_count = 0
        seen_headings: set[str] = set()

        for line in lines:
            stripped = line.strip()

            if not stripped:
                blank_count += 1
                if blank_count <= 1:
                    result.append("")
                continue

            blank_count = 0

            # Deduplicate headings
            if re.match(r"^#{1,6}\s", stripped):
                h_text = re.sub(r"^#{1,6}\s+", "", stripped)
                if h_text in seen_headings:
                    continue
                seen_headings.add(h_text)

            result.append(line)

        return "\n".join(result)

    def _optimize_prose(self, output: str) -> str:
        """Compact prose: remove filler, collapse whitespace."""
        filler_patterns = [
            r"(?i)\bof course[,.]?\s*",
            r"(?i)\bsure[,!]?\s+",
            r"(?i)\bcertainly[,!]?\s+",
            r"(?i)\bgreat question[.!]?\s*",
            r"(?i)\bi('d| would) (be )?happy to\s+",
            r"(?i)\blet me\s+(explain|break|walk)\s+",
        ]
        text = output
        for pat in filler_patterns:
            text = re.sub(pat, "", text)

        # Collapse multiple spaces
        text = re.sub(r"[ \t]{2,}", " ", text)
        # Collapse 3+ blank lines to 2
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
