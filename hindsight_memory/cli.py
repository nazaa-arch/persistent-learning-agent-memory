"""Command-line interface for the Hindsight persistent learning agent memory engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from .mcp_server import MCPServer
from .store import MemoryStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hindsight-memory",
        description="Persistent learning agent memory engine backed by SQLite FTS5.",
    )
    parser.add_argument(
        "--db",
        default="hindsight_memory.db",
        help="Path to SQLite memory database (default: hindsight_memory.db).",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # record
    p_record = sub.add_parser("record", help="Record a task run and extract lessons.")
    p_record.add_argument("--task", required=True, help="Task description.")
    p_record.add_argument(
        "--outcome",
        default="success",
        choices=["success", "failure", "recovered", "partial"],
        help="Execution outcome.",
    )
    p_record.add_argument("--error", action="append", default=[], help="Error encountered (repeatable).")
    p_record.add_argument("--resolution", default="", help="Fix pattern or verified outcome rule.")
    p_record.add_argument("--tag", action="append", default=[], help="Tag (repeatable).")
    p_record.add_argument("--steps-json", default="[]", help="JSON array of step objects.")

    # import-runs
    p_import = sub.add_parser("import-runs", help="Import a JSON file containing one or more task runs.")
    p_import.add_argument("file", help="Path to JSON file with a run object or array of runs.")

    # recall
    p_recall = sub.add_parser("recall", help="Recall ranked lessons for a query.")
    p_recall.add_argument("query", help="Search query.")
    p_recall.add_argument("--limit", type=int, default=5)
    p_recall.add_argument("--type", dest="lesson_type", choices=["lesson", "anti_pattern", "playbook"])
    p_recall.add_argument("--tag", action="append", default=[])
    p_recall.add_argument("--min-confidence", type=float, default=0.0)
    p_recall.add_argument("--half-life-days", type=float, default=45.0)

    # reinforce
    p_reinf = sub.add_parser("reinforce", help="Reinforce or penalize a lesson by ID.")
    p_reinf.add_argument("lesson_id", help="Lesson ID (e.g. lsn_...).")
    p_reinf.add_argument(
        "--outcome",
        default="helpful",
        choices=["helpful", "confirmed", "unhelpful", "contradicted", "obsolete"],
    )
    p_reinf.add_argument("--delta", type=float, default=None)
    p_reinf.add_argument("--note", default=None)

    # playbooks
    p_pb = sub.add_parser("playbooks", help="List reusable playbooks.")
    p_pb.add_argument("--tag", default=None)
    p_pb.add_argument("--min-confidence", type=float, default=0.0)
    p_pb.add_argument("--limit", type=int, default=20)

    # stats
    sub.add_parser("stats", help="Show memory store statistics.")

    # mcp
    sub.add_parser("mcp", help="Run the JSON-RPC 2.0 stdio MCP server.")

    return parser


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    with MemoryStore(args.db) as store:
        if args.command == "record":
            try:
                steps = json.loads(args.steps_json)
            except json.JSONDecodeError as exc:
                print(f"Invalid --steps-json: {exc}", file=sys.stderr)
                return 2
            result = store.record_task_run(
                {
                    "task": args.task,
                    "outcome": args.outcome,
                    "errors": args.error,
                    "resolution": args.resolution,
                    "tags": args.tag,
                    "steps": steps,
                }
            )
            _print_json(result)
            return 0

        if args.command == "import-runs":
            raw = json.loads(Path(args.file).read_text(encoding="utf-8"))
            runs = raw if isinstance(raw, list) else [raw]
            summary = [store.record_task_run(r) for r in runs]
            _print_json(
                {
                    "imported_runs": len(summary),
                    "total_extracted": sum(item["extracted_count"] for item in summary),
                    "new_lessons": sum(item["new_count"] for item in summary),
                    "merged_lessons": sum(item["merged_count"] for item in summary),
                    "runs": summary,
                }
            )
            return 0

        if args.command == "recall":
            results = store.recall_lessons(
                query=args.query,
                limit=args.limit,
                lesson_type=args.lesson_type,
                tags=args.tag or None,
                min_confidence=args.min_confidence,
                half_life_days=args.half_life_days,
            )
            _print_json({"query": args.query, "count": len(results), "results": results})
            return 0

        if args.command == "reinforce":
            try:
                updated = store.reinforce_lesson(
                    lesson_id=args.lesson_id,
                    delta=args.delta,
                    outcome=args.outcome,
                    note=args.note,
                )
            except KeyError as exc:
                print(str(exc), file=sys.stderr)
                return 1
            _print_json(updated)
            return 0

        if args.command == "playbooks":
            playbooks = store.list_playbooks(
                tag=args.tag,
                min_confidence=args.min_confidence,
                limit=args.limit,
            )
            _print_json({"count": len(playbooks), "playbooks": playbooks})
            return 0

        if args.command == "stats":
            _print_json(store.stats())
            return 0

        if args.command == "mcp":
            MCPServer(store).serve_stdio()
            return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
