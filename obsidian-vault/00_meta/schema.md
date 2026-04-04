---
title: Knowledge Schema
type: meta
---

# LLM Wiki — Schema & Rules

This document defines the structure and rules for the knowledge base.
The LLM librarian agent must follow these rules when creating or updating pages.

---

## Page Types

| Type | Location | Purpose |
|------|----------|---------|
| `source` | `02_wiki/sources/` | Compiled summary of a raw source |
| `concept` | `02_wiki/concepts/` | Evolving definition of an idea/technique |
| `entity` | `02_wiki/entities/` | Named thing: person, org, tool, paper, dataset |
| `synthesis` | `02_wiki/syntheses/` | Answer to a query, cross-source reasoning |
| `map` | `02_wiki/maps/` | Structural overview (lint report, index maps) |
| `meta` | `00_meta/` | System files (index, log, this schema) |

---

## Frontmatter Fields

### All pages
```yaml
title: string        # human-readable title
type: source|concept|entity|synthesis|map|meta
date: YYYY-MM-DD     # creation date
updated: YYYY-MM-DD  # last modification
tags: [tag1, tag2]
```

### Source pages
```yaml
source_file: filename.md   # original raw file
author: string             # optional
url: string                # optional
```

### Entity pages
```yaml
entity_type: person|org|tool|paper|dataset|concept
```

---

## Linking Rules

1. **Always** use `[[slug|Human Name]]` for cross-references
2. Entity names must be **consistent** across all pages — use the canonical name
3. Every source page must link to the entities and concepts it introduces
4. Every concept page must have a `## Sources` section

---

## Writing Style

- Present tense, third person
- Lead with a 1-sentence definition or TL;DR
- Use bullet lists for attributes, numbered lists for processes
- Avoid filler words: "it is important to note that…" → just state the fact
- Max section depth: H3

---

## Ingest Protocol (agent reference)

```
FOR each new source:
  1. Parse via RAG-Anything
  2. Extract entities via LightRAG
  3. Create:
     - sources/ page
     - concept/ updates (for each key concept)
     - entities/ updates (for each entity)
  4. Add backlinks to all referenced pages
  5. Update 00_meta/index.md
  6. Append 00_meta/log.md
```

---

## Graph Density Target

- Each page should have **≥ 3 outgoing [[WikiLinks]]**
- Orphan pages (0 incoming links) should be reviewed in the lint report
