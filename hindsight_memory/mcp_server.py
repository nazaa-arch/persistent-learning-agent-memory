"""Zero-dependency JSON-RPC 2.0 stdio MCP server for the Hindsight learning memory engine."""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from . import __version__
from .store import MemoryStore


PROTOCOL_VERSION = "2024-11-05"

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "record_task_run",
        "description": (
            "Record an agent task execution trace, distill lessons learned, anti-patterns, "
            "and reusable playbooks, and persist/deduplicate them in SQLite FTS5."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Short description of the task executed."},
                "outcome": {
                    "type": "string",
                    "enum": ["success", "failure", "recovered", "partial"],
                    "default": "success",
                },
                "steps": {
                    "type": "array",
                    "description": "Ordered execution steps with tool, action, status, and optional error.",
                    "items": {"type": "object"},
                },
                "errors": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Errors encountered during execution.",
                },
                "resolution": {
                    "type": "string",
                    "description": "How the failure was fixed or the final verified outcome rule.",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional domain or tool tags.",
                },
                "run_id": {"type": "string"},
                "timestamp": {"type": "string"},
            },
            "required": ["task"],
        },
    },
    {
        "name": "recall_lessons",
        "description": (
            "Search persistent learning memory using FTS5 BM25 combined with confidence, "
            "evidence count, and exponential recency decay."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural language task or error query."},
                "limit": {"type": "integer", "default": 5, "minimum": 1, "maximum": 50},
                "lesson_type": {
                    "type": "string",
                    "enum": ["lesson", "anti_pattern", "playbook"],
                },
                "tags": {"type": "array", "items": {"type": "string"}},
                "min_confidence": {"type": "number", "default": 0.0, "minimum": 0.0, "maximum": 1.0},
                "half_life_days": {"type": "number", "default": 45.0, "minimum": 1.0},
            },
            "required": ["query"],
        },
    },
    {
        "name": "reinforce_lesson",
        "description": (
            "Reinforce or penalize a lesson's confidence after applying it in a downstream task."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "lesson_id": {"type": "string", "description": "Target lesson_id (e.g., lsn_...)."},
                "outcome": {
                    "type": "string",
                    "enum": ["helpful", "confirmed", "unhelpful", "contradicted", "obsolete"],
                    "default": "helpful",
                },
                "delta": {
                    "type": "number",
                    "description": "Optional explicit confidence delta overriding outcome preset.",
                },
                "note": {
                    "type": "string",
                    "description": "Optional note appended to the lesson's fix_pattern.",
                },
            },
            "required": ["lesson_id"],
        },
    },
    {
        "name": "list_playbooks",
        "description": "List verified multi-step playbooks ordered by confidence and evidence.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tag": {"type": "string", "description": "Optional tag filter."},
                "min_confidence": {"type": "number", "default": 0.0},
                "limit": {"type": "integer", "default": 20, "minimum": 1, "maximum": 100},
            },
        },
    },
]


class MCPServer:
    """JSON-RPC 2.0 MCP server wrapping a `MemoryStore`."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 message and return a response dict (or None for notifications)."""
        if not isinstance(message, dict):
            return self._error(None, -32600, "Invalid Request: expected JSON object.")

        req_id = message.get("id")
        method = message.get("method")
        params = message.get("params") or {}

        if not isinstance(method, str):
            return self._error(req_id, -32600, "Invalid Request: missing 'method'.")

        # Notifications have no 'id' and expect no response.
        if req_id is None and method.startswith("notifications/"):
            return None

        if method == "initialize":
            return self._result(
                req_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": "hindsight-memory",
                        "version": __version__,
                    },
                },
            )

        if method == "ping":
            return self._result(req_id, {})

        if method == "tools/list":
            return self._result(req_id, {"tools": TOOL_DEFINITIONS})

        if method == "tools/call":
            if not isinstance(params, dict):
                return self._error(req_id, -32602, "Invalid params for tools/call.")
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(tool_name, str) or not isinstance(arguments, dict):
                return self._error(req_id, -32602, "tools/call requires string 'name' and object 'arguments'.")
            return self._call_tool(req_id, tool_name, arguments)

        return self._error(req_id, -32601, f"Method not found: {method}")

    def _call_tool(self, req_id: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "record_task_run":
                payload = self.store.record_task_run(arguments)
            elif name == "recall_lessons":
                payload = {
                    "query": arguments.get("query", ""),
                    "results": self.store.recall_lessons(
                        query=str(arguments.get("query", "")),
                        limit=int(arguments.get("limit", 5)),
                        lesson_type=arguments.get("lesson_type"),
                        tags=arguments.get("tags"),
                        min_confidence=float(arguments.get("min_confidence", 0.0)),
                        half_life_days=float(arguments.get("half_life_days", 45.0)),
                    ),
                }
            elif name == "reinforce_lesson":
                lesson_id = str(arguments.get("lesson_id", "")).strip()
                if not lesson_id:
                    raise ValueError("Missing required parameter: lesson_id")
                payload = self.store.reinforce_lesson(
                    lesson_id=lesson_id,
                    delta=arguments.get("delta"),
                    outcome=str(arguments.get("outcome", "helpful")),
                    note=arguments.get("note"),
                )
            elif name == "list_playbooks":
                payload = {
                    "playbooks": self.store.list_playbooks(
                        tag=arguments.get("tag"),
                        min_confidence=float(arguments.get("min_confidence", 0.0)),
                        limit=int(arguments.get("limit", 20)),
                    )
                }
            else:
                return self._error(req_id, -32602, f"Unknown tool: {name}")
        except (KeyError, ValueError, TypeError) as exc:
            return self._result(
                req_id,
                {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                },
            )

        return self._result(
            req_id,
            {
                "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                "structuredContent": payload,
                "isError": False,
            },
        )

    def serve_stdio(
        self,
        in_stream: TextIO | None = None,
        out_stream: TextIO | None = None,
    ) -> None:
        """Read newline-delimited JSON-RPC 2.0 requests from stdin and write responses to stdout."""
        reader = in_stream or sys.stdin
        writer = out_stream or sys.stdout

        for raw_line in reader:
            line = raw_line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                response = self._error(None, -32700, f"Parse error: {exc}")
            else:
                response = self.handle_message(message)

            if response is not None:
                writer.write(json.dumps(response) + "\n")
                writer.flush()

    @staticmethod
    def _result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}
