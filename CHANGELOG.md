# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-27 (`update`)

### Stable Release
- Promoted to stable `v1.0.0` release.

## [0.1.0] - 2026-12-19

### Added
- Zero-dependency Python 3.10+ hindsight-style learning memory engine (`hindsight_memory`).
- `LessonExtractor` (`hindsight_memory/extractor.py`) to distill raw task execution traces into structured `Lesson` records (`lesson`, `anti_pattern`, `playbook`) with failure causes, fix patterns, confidence scores, tags, and deduplication fingerprints.
- `MemoryStore` (`hindsight_memory/store.py`) backed by SQLite + FTS5 with automatic deduplication, confidence reinforcement, exponential recency decay, and hybrid BM25 + confidence + recency recall ranking.
- JSON-RPC 2.0 stdio MCP server (`hindsight_memory/mcp_server.py`) exposing `record_task_run`, `recall_lessons`, `reinforce_lesson`, and `list_playbooks`.
- Command-line interface (`hindsight-memory` / `python -m hindsight_memory`) for recording runs, recalling lessons, reinforcing confidence, listing playbooks, importing batch traces, and launching the MCP server.
- TypeScript MCP server template (`ts/`) bridging to the Python memory engine.
- Sample execution traces (`examples/sample_runs.json`) and unit test suite (`tests/`).
