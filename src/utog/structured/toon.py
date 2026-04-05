"""UTOG TOON Encoder — compact token-efficient encoding for structured/tabular data."""

from __future__ import annotations

import csv
import io
import json
import re
from typing import Any


class TOONEncoder:
    """
    TOON (Token-Optimized Object Notation) — an encoding layer that
    converts structured data (JSON, CSV, tables) into the most compact
    representation the LLM can still parse reliably.

    Strategies:
    - Abbreviate long repeated keys to single letters + schema header
    - Strip null/empty values
    - Compact list notation: [a,b,c] instead of YAML block lists
    - Numeric precision reduction
    - Repeated-key schema hoisting
    """

    def encode(self, data: Any, schema_hint: str = "") -> str:
        """Encode arbitrary data to TOON format."""
        if isinstance(data, list) and all(isinstance(x, dict) for x in data):
            return self._encode_records(data)
        if isinstance(data, dict):
            return self._encode_dict(data)
        if isinstance(data, (list, tuple)):
            return self._encode_list(data)
        return str(data)

    def _encode_records(self, records: list[dict[str, Any]]) -> str:
        """
        Hoist repeated keys into a schema header.

        Input:  [{"name":"Alice","age":30},{"name":"Bob","age":25}]
        Output: SCHEMA:name,age\nAlice,30\nBob,25
        """
        if not records:
            return ""

        # Get union of all keys, preserving insertion order
        all_keys: list[str] = []
        seen: set[str] = set()
        for rec in records:
            for k in rec:
                if k not in seen:
                    all_keys.append(k)
                    seen.add(k)

        lines = ["SCHEMA:" + ",".join(all_keys)]
        for rec in records:
            row_vals = []
            for k in all_keys:
                v = rec.get(k, "")
                if v is None:
                    row_vals.append("")
                elif isinstance(v, float):
                    row_vals.append(f"{v:.4g}")
                else:
                    row_vals.append(str(v).replace(",", ";"))
            lines.append(",".join(row_vals))

        return "\n".join(lines)

    def _encode_dict(self, d: dict[str, Any], depth: int = 0) -> str:
        """Compact dict encoding — strips nulls, abbreviates structure."""
        parts = []
        for k, v in d.items():
            if v is None or v == "" or v == [] or v == {}:
                continue
            if isinstance(v, dict):
                inner = self._encode_dict(v, depth + 1)
                parts.append(f"{k}:{{{inner}}}")
            elif isinstance(v, list):
                parts.append(f"{k}:[{self._encode_list_inline(v)}]")
            elif isinstance(v, float):
                parts.append(f"{k}:{v:.4g}")
            else:
                parts.append(f"{k}:{v}")
        return "|".join(parts)

    def _encode_list_inline(self, lst: list[Any]) -> str:
        parts = []
        for item in lst:
            if isinstance(item, dict):
                parts.append("{" + self._encode_dict(item) + "}")
            elif isinstance(item, float):
                parts.append(f"{item:.4g}")
            elif item is None:
                parts.append("")
            else:
                parts.append(str(item))
        return ",".join(parts)

    def _encode_list(self, lst: list[Any] | tuple) -> str:
        return "[" + self._encode_list_inline(list(lst)) + "]"

    def decode_records(self, toon: str) -> list[dict[str, Any]]:
        """Decode SCHEMA:... format back to list of dicts."""
        lines = toon.strip().splitlines()
        if not lines or not lines[0].startswith("SCHEMA:"):
            raise ValueError("Not a TOON record format")

        keys = lines[0][len("SCHEMA:"):].split(",")
        records = []
        for line in lines[1:]:
            if not line.strip():
                continue
            vals = line.split(",")
            rec = {}
            for i, k in enumerate(keys):
                rec[k] = vals[i] if i < len(vals) else ""
            records.append(rec)
        return records

    @staticmethod
    def from_json(json_str: str) -> str:
        """Convenience: encode JSON string to TOON."""
        enc = TOONEncoder()
        return enc.encode(json.loads(json_str))

    @staticmethod
    def from_csv(csv_str: str) -> str:
        """Convenience: encode CSV string to TOON record format."""
        reader = csv.DictReader(io.StringIO(csv_str.strip()))
        records = list(reader)
        enc = TOONEncoder()
        return enc.encode(records)

    @staticmethod
    def estimate_savings(original: Any) -> dict[str, int]:
        """Estimate token savings by comparing JSON vs TOON encoding."""
        enc = TOONEncoder()
        json_str = json.dumps(original, separators=(",", ":"))
        toon_str = enc.encode(original)
        orig_tokens = len(json_str) // 4
        toon_tokens = len(toon_str) // 4
        return {
            "json_tokens": orig_tokens,
            "toon_tokens": toon_tokens,
            "tokens_saved": orig_tokens - toon_tokens,
            "reduction_pct": round((1 - toon_tokens / max(orig_tokens, 1)) * 100, 1),
        }
