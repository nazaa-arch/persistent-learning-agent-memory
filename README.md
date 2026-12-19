# Persistent Learning Agent Memory Engine (`hindsight`-style)

[![CI](https://github.com/MuhammadNaza/persistent-learning-agent-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/MuhammadNaza/persistent-learning-agent-memory/actions/workflows/ci.yml)
[![Update](https://img.shields.io/badge/Update-2026--12--19-blue.svg)](#changelog)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A **hindsight-style persistent learning memory engine** for AI agents backed by **SQLite FTS5**. Instead of dumping raw chat transcripts into a log, it distills agent task execution traces into structured **lessons learned**, **anti-patterns**, and **reusable playbooks**—with automatic deduplication, confidence reinforcement, and recency-decay recall ranking.

- **Zero external Python runtime dependencies** (Python 3.10+ stdlib: `sqlite3` with FTS5, `json`, `hashlib`, `argparse`, `datetime`).
- **Built-in JSON-RPC 2.0 stdio MCP server** (`hindsight-memory mcp`) plus a **TypeScript MCP template** (`ts/`).

---

## Memory Architecture

```text
Task Execution Trace (task, outcome, steps, errors, resolution, tags)
        │
        ▼
┌─────────────────────┐
│   LessonExtractor   │  Distills raw traces into structured knowledge:
│  (extractor.py)     │   • lesson       (failure_cause -> fix_pattern)
│                     │   • anti_pattern (repeated / unrecovered failures)
│                     │   • playbook     (verified multi-step workflows)
└─────────┬───────────┘
          │ SHA-256 normalized fingerprint
          ▼
┌─────────────────────┐
│     MemoryStore     │  SQLite + FTS5 (porter unicode61):
│     (store.py)      │   • Deduplication by fingerprint (merges tags & evidence)
│                     │   • Confidence reinforcement (+helpful / -contradicted)
│                     │   • Hybrid Recall Ranking:
│                     │       0.50 * BM25_relevance
│                     │     + 0.35 * confidence * recency_decay
│                     │     + 0.15 * log_evidence_weight
└─────────┬───────────┘
          │
    ┌─────┴──────┐
    ▼            ▼
   CLI       MCP Server (Python stdio / TypeScript bridge)
```

---

## Quick Start

### 1. Run Tests (Zero Dependencies)

```bash
python -m unittest discover -s tests -v
```

### 2. Optional Editable Install

```bash
pip install -e .
```

You can invoke the CLI either as `hindsight-memory` (after install) or directly via `python -m hindsight_memory`.

---

## CLI Usage

```bash
# Import sample execution traces
python -m hindsight_memory --db memory.db import-runs examples/sample_runs.json

# Record a single task run
python -m hindsight_memory --db memory.db record \
  --task "Fix SQLite lock contention in worker pool" \
  --outcome recovered \
  --error "sqlite3.OperationalError: database is locked" \
  --resolution "Enable PRAGMA journal_mode=WAL and busy_timeout=5000ms" \
  --tag sqlite --tag concurrency

# Recall ranked lessons using FTS5 BM25 + confidence + recency decay
python -m hindsight_memory --db memory.db recall "sqlite database locked" --limit 5

# Reinforce or penalize a lesson after applying it
python -m hindsight_memory --db memory.db reinforce lsn_<id> --outcome helpful --note "Confirmed in prod"

# List verified playbooks
python -m hindsight_memory --db memory.db playbooks --tag docker

# Inspect store statistics
python -m hindsight_memory --db memory.db stats
```

---

## MCP Server (Python & TypeScript)

### Python Stdio MCP Server (Zero Dependencies)

Start the server directly:

```bash
python -m hindsight_memory --db memory.db mcp
```

Example MCP client configuration (`mcp_config.json`):

```json
{
  "mcpServers": {
    "hindsight-memory": {
      "command": "python",
      "args": ["-m", "hindsight_memory", "--db", "hindsight_memory.db", "mcp"]
    }
  }
}
```

### Exposed MCP Tools

| Tool | Description |
| :--- | :--- |
| `record_task_run` | Records a task trace, distills lessons/anti-patterns/playbooks, and deduplicates in SQLite FTS5. |
| `recall_lessons` | Searches memory with FTS5 BM25 combined with confidence, evidence count, and exponential recency decay. |
| `reinforce_lesson` | Adjusts a lesson's confidence (`helpful`, `confirmed`, `unhelpful`, `contradicted`, `obsolete`) and refreshes recency. |
| `list_playbooks` | Lists verified reusable playbooks ordered by confidence and evidence. |

### TypeScript MCP Server Template (`ts/`)

A TypeScript MCP bridge using `@modelcontextprotocol/sdk` and `zod` is provided in [`ts/`](ts/):

```bash
cd ts
npm install
npm run build
HINDSIGHT_DB=../memory.db npm start
```

---

## Project Structure

```text
persistent-learning-agent-memory/
├── .github/workflows/ci.yml
├── examples/
│   └── sample_runs.json
├── hindsight_memory/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── extractor.py
│   ├── mcp_server.py
│   └── store.py
├── tests/
│   ├── __init__.py
│   ├── test_extractor_and_store.py
│   └── test_mcp_and_cli.py
├── ts/
│   ├── package.json
│   ├── tsconfig.json
│   └── src/index.ts
├── CHANGELOG.md
├── LICENSE
├── pyproject.toml
└── README.md
```

---

## License

MIT License — see [LICENSE](LICENSE).
