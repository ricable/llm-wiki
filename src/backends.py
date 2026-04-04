"""
backends.py — Pluggable storage backend for scale (Phase 9).

Scale strategy:
  Small  (<100 docs)   → Markdown (default, no extra deps)
  Medium (100–1k docs) → DuckDB
  Large  (1k–10k docs) → Neo4j
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


# ── Abstract interface ────────────────────────────────────────────────────────

class GraphBackend(ABC):
    """Abstract storage backend for entity/relation graph data."""

    @abstractmethod
    async def upsert_entity(self, name: str, entity_type: str, description: str, source: str) -> None:
        """Insert or update an entity."""

    @abstractmethod
    async def upsert_relation(self, from_entity: str, relation: str, to_entity: str, source: str) -> None:
        """Insert or update a relation edge."""

    @abstractmethod
    async def query_entities(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        """Return top_k entities matching the query."""

    @abstractmethod
    async def query_relations(self, entity: str) -> list[dict[str, Any]]:
        """Return all relations involving the given entity."""

    @abstractmethod
    async def get_stats(self) -> dict[str, int]:
        """Return {entities: N, relations: N} counts."""

    @abstractmethod
    async def close(self) -> None:
        """Release connections."""


# ── Markdown backend (default, small scale) ──────────────────────────────────

class MarkdownBackend(GraphBackend):
    """
    Stores entity/relation metadata as frontmatter in wiki .md files.
    Suitable for < 100 documents.
    Uses the existing Obsidian vault structure — no extra dependencies.
    """

    def __init__(self, entities_dir: Path, relations_path: Path):
        self.entities_dir = entities_dir
        self.relations_path = relations_path

    async def upsert_entity(self, name: str, entity_type: str, description: str, source: str) -> None:
        from src.utils import slugify, read_md, write_md, today_str
        slug = slugify(name)
        path = self.entities_dir / f"{slug}.md"
        meta, body = read_md(path)
        if not meta:
            meta = {"title": name, "entity_type": entity_type, "type": "entity",
                    "date": today_str(), "tags": ["entity", entity_type]}
        meta["updated"] = today_str()
        # Append source reference if not already present
        source_link = f"[[{source}]]"
        if source_link not in body:
            body = body + f"\n\n## Sources\n- {source_link}\n" if "## Sources" not in body else body
        write_md(path, meta, body)

    async def upsert_relation(self, from_entity: str, relation: str, to_entity: str, source: str) -> None:
        from src.utils import slugify, read_md, write_md, today_str
        # Store relations as a YAML list in a central relations index
        import yaml
        meta, body = read_md(self.relations_path)
        if not meta:
            meta = {"title": "Relations Index", "type": "map"}
            body = "# Relations\n\n| From | Relation | To | Source |\n|------|---------|----|---------|\n"
        row = f"| [[{slugify(from_entity)}\\|{from_entity}]] | {relation} | [[{slugify(to_entity)}\\|{to_entity}]] | [[{source}]] |\n"
        body = body + row
        write_md(self.relations_path, meta, body)

    async def query_entities(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        from src.utils import read_md
        results = []
        query_lower = query.lower()
        for path in self.entities_dir.glob("*.md"):
            meta, body = read_md(path)
            if query_lower in path.stem or query_lower in (meta.get("title", "") or "").lower():
                results.append({"name": meta.get("title", path.stem), "path": str(path), "meta": meta})
        return results[:top_k]

    async def query_relations(self, entity: str) -> list[dict[str, Any]]:
        from src.utils import read_md
        entity_lower = entity.lower()
        _, body = read_md(self.relations_path)
        rows = []
        for line in body.splitlines():
            if "|" in line and entity_lower in line.lower():
                parts = [p.strip() for p in line.split("|") if p.strip()]
                if len(parts) >= 3:
                    rows.append({"from": parts[0], "relation": parts[1], "to": parts[2]})
        return rows

    async def get_stats(self) -> dict[str, int]:
        entity_count = len(list(self.entities_dir.glob("*.md")))
        _, body = read_md(self.relations_path)
        # Count non-header table rows
        relation_count = sum(1 for l in body.splitlines() if l.startswith("|") and "---" not in l and "Relation" not in l)
        return {"entities": entity_count, "relations": relation_count}

    async def close(self) -> None:
        pass  # No connections to close


# ── DuckDB backend (medium scale: 100–1k docs) ───────────────────────────────

class DuckDBBackend(GraphBackend):
    """
    Stores entities/relations in a local DuckDB database.
    Suitable for 100–1,000 documents.
    Install: pip install duckdb
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._conn = None

    async def _get_conn(self):
        if self._conn is None:
            try:
                import duckdb
            except ImportError:
                raise ImportError("DuckDB backend requires: pip install duckdb")
            self._conn = duckdb.connect(self.db_path)
            self._init_schema()
        return self._conn

    def _init_schema(self) -> None:
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS entities (
                id       VARCHAR PRIMARY KEY,
                name     VARCHAR NOT NULL,
                type     VARCHAR,
                description TEXT,
                source   VARCHAR,
                updated  TIMESTAMP DEFAULT current_timestamp
            )
        """)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS relations (
                id        INTEGER PRIMARY KEY,
                from_ent  VARCHAR NOT NULL,
                relation  VARCHAR NOT NULL,
                to_ent    VARCHAR NOT NULL,
                source    VARCHAR,
                created   TIMESTAMP DEFAULT current_timestamp
            )
        """)
        self._conn.execute("CREATE SEQUENCE IF NOT EXISTS rel_seq START 1")

    async def upsert_entity(self, name: str, entity_type: str, description: str, source: str) -> None:
        from src.utils import slugify
        conn = await self._get_conn()
        conn.execute("""
            INSERT INTO entities (id, name, type, description, source, updated)
            VALUES (?, ?, ?, ?, ?, current_timestamp)
            ON CONFLICT (id) DO UPDATE SET
                description = excluded.description,
                source = excluded.source,
                updated = current_timestamp
        """, [slugify(name), name, entity_type, description, source])

    async def upsert_relation(self, from_entity: str, relation: str, to_entity: str, source: str) -> None:
        conn = await self._get_conn()
        # Check for duplicate before insert
        existing = conn.execute("""
            SELECT id FROM relations
            WHERE from_ent = ? AND relation = ? AND to_ent = ?
        """, [from_entity, relation, to_entity]).fetchone()
        if not existing:
            conn.execute("""
                INSERT INTO relations (id, from_ent, relation, to_ent, source)
                VALUES (nextval('rel_seq'), ?, ?, ?, ?)
            """, [from_entity, relation, to_entity, source])

    async def query_entities(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        conn = await self._get_conn()
        rows = conn.execute("""
            SELECT name, type, description, source
            FROM entities
            WHERE lower(name) LIKE ? OR lower(description) LIKE ?
            LIMIT ?
        """, [f"%{query.lower()}%", f"%{query.lower()}%", top_k]).fetchall()
        return [{"name": r[0], "type": r[1], "description": r[2], "source": r[3]} for r in rows]

    async def query_relations(self, entity: str) -> list[dict[str, Any]]:
        conn = await self._get_conn()
        rows = conn.execute("""
            SELECT from_ent, relation, to_ent, source
            FROM relations
            WHERE from_ent = ? OR to_ent = ?
        """, [entity, entity]).fetchall()
        return [{"from": r[0], "relation": r[1], "to": r[2], "source": r[3]} for r in rows]

    async def get_stats(self) -> dict[str, int]:
        conn = await self._get_conn()
        e = conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
        r = conn.execute("SELECT COUNT(*) FROM relations").fetchone()[0]
        return {"entities": e, "relations": r}

    async def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None


# ── Neo4j backend (large scale: 1k–10k docs) ─────────────────────────────────

class Neo4jBackend(GraphBackend):
    """
    Stores entities/relations in a Neo4j graph database.
    Suitable for 1,000–10,000 documents.
    Install: pip install neo4j
    Config env vars:
      NEO4J_URI=bolt://localhost:7687
      NEO4J_USER=neo4j
      NEO4J_PASSWORD=password
    """

    def __init__(self):
        self.uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user = os.getenv("NEO4J_USER", "neo4j")
        self.password = os.getenv("NEO4J_PASSWORD", "password")
        self._driver = None

    async def _get_driver(self):
        if self._driver is None:
            try:
                from neo4j import AsyncGraphDatabase
            except ImportError:
                raise ImportError("Neo4j backend requires: pip install neo4j")
            self._driver = AsyncGraphDatabase.driver(
                self.uri, auth=(self.user, self.password)
            )
        return self._driver

    async def upsert_entity(self, name: str, entity_type: str, description: str, source: str) -> None:
        driver = await self._get_driver()
        async with driver.session() as session:
            await session.run("""
                MERGE (e:Entity {name: $name})
                SET e.type = $type,
                    e.description = $description,
                    e.source = $source,
                    e.updated = datetime()
            """, name=name, type=entity_type, description=description, source=source)

    async def upsert_relation(self, from_entity: str, relation: str, to_entity: str, source: str) -> None:
        driver = await self._get_driver()
        # Sanitize relation label (Neo4j requires valid identifier)
        rel_label = relation.upper().replace(" ", "_").replace("-", "_")
        async with driver.session() as session:
            await session.run(f"""
                MERGE (a:Entity {{name: $from}})
                MERGE (b:Entity {{name: $to}})
                MERGE (a)-[r:{rel_label}]->(b)
                SET r.source = $source, r.created = datetime()
            """, **{"from": from_entity, "to": to_entity, "source": source})

    async def query_entities(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        driver = await self._get_driver()
        async with driver.session() as session:
            result = await session.run("""
                MATCH (e:Entity)
                WHERE toLower(e.name) CONTAINS toLower($query)
                   OR toLower(e.description) CONTAINS toLower($query)
                RETURN e.name AS name, e.type AS type, e.description AS description
                LIMIT $limit
            """, query=query, limit=top_k)
            return [{"name": r["name"], "type": r["type"], "description": r["description"]}
                    async for r in result]

    async def query_relations(self, entity: str) -> list[dict[str, Any]]:
        driver = await self._get_driver()
        async with driver.session() as session:
            result = await session.run("""
                MATCH (a:Entity {name: $entity})-[r]->(b:Entity)
                RETURN a.name AS from, type(r) AS relation, b.name AS to
                UNION
                MATCH (a:Entity)-[r]->(b:Entity {name: $entity})
                RETURN a.name AS from, type(r) AS relation, b.name AS to
            """, entity=entity)
            return [{"from": r["from"], "relation": r["relation"], "to": r["to"]}
                    async for r in result]

    async def get_stats(self) -> dict[str, int]:
        driver = await self._get_driver()
        async with driver.session() as session:
            e = await session.run("MATCH (e:Entity) RETURN count(e) AS n")
            r = await session.run("MATCH ()-[r]->() RETURN count(r) AS n")
            e_count = (await e.single())["n"]
            r_count = (await r.single())["n"]
            return {"entities": e_count, "relations": r_count}

    async def close(self) -> None:
        if self._driver:
            await self._driver.close()
            self._driver = None


# ── Factory ───────────────────────────────────────────────────────────────────

def get_backend(doc_count_estimate: int | None = None) -> GraphBackend:
    """
    Select the appropriate backend based on env var or estimated doc count.

    BACKEND_TYPE env var overrides auto-selection:
      markdown  → MarkdownBackend
      duckdb    → DuckDBBackend
      neo4j     → Neo4jBackend
    """
    from src.config import ENTITIES_DIR, WIKI_DIR

    backend_type = os.getenv("BACKEND_TYPE", "auto").lower()

    if backend_type == "auto":
        n = doc_count_estimate or 0
        if n >= 1000:
            backend_type = "neo4j"
        elif n >= 100:
            backend_type = "duckdb"
        else:
            backend_type = "markdown"

    if backend_type == "neo4j":
        return Neo4jBackend()
    elif backend_type == "duckdb":
        db_path = os.getenv("DUCKDB_PATH", str(WIKI_DIR.parent / "03_graph" / "knowledge.duckdb"))
        return DuckDBBackend(db_path)
    else:
        relations_path = WIKI_DIR / "maps" / "relations-index.md"
        return MarkdownBackend(ENTITIES_DIR, relations_path)
