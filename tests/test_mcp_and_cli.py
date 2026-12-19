"""Unit tests for the JSON-RPC 2.0 stdio MCP server and CLI."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from hindsight_memory.cli import main as cli_main
from hindsight_memory.mcp_server import MCPServer
from hindsight_memory.store import MemoryStore


class TestMCPServer(unittest.TestCase):
    def setUp(self) -> None:
        self.store = MemoryStore(":memory:")
        self.server = MCPServer(self.store)

    def tearDown(self) -> None:
        self.store.close()

    def test_initialize_and_list_tools(self) -> None:
        init_resp = self.server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertIsNotNone(init_resp)
        assert init_resp is not None
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "hindsight-memory")

        list_resp = self.server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert list_resp is not None
        tool_names = {t["name"] for t in list_resp["result"]["tools"]}
        self.assertEqual(
            tool_names,
            {"record_task_run", "recall_lessons", "reinforce_lesson", "list_playbooks"},
        )

    def test_mcp_tool_roundtrip(self) -> None:
        # 1. record_task_run
        rec = self.server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "record_task_run",
                    "arguments": {
                        "task": "Fix OAuth token refresh 401 failure",
                        "outcome": "recovered",
                        "errors": ["HTTP 401 Unauthorized: expired refresh token"],
                        "steps": [
                            {"tool": "http", "action": "Call /api/me", "status": "failed", "error": "401 Unauthorized"},
                            {"tool": "auth", "action": "Rotate refresh token with lock", "status": "success"},
                            {"tool": "http", "action": "Retry /api/me", "status": "success"},
                        ],
                        "resolution": "Serialize token refresh behind an async mutex to avoid race revocations.",
                        "tags": ["auth"],
                    },
                },
            }
        )
        assert rec is not None
        self.assertFalse(rec["result"]["isError"])
        recorded = rec["result"]["structuredContent"]
        self.assertGreaterEqual(recorded["extracted_count"], 2)
        lesson_id = recorded["lessons"][0]["lesson_id"]

        # 2. recall_lessons
        recalled = self.server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "recall_lessons",
                    "arguments": {"query": "OAuth 401 refresh token race", "limit": 5},
                },
            }
        )
        assert recalled is not None
        results = recalled["result"]["structuredContent"]["results"]
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0]["lesson_id"], lesson_id)

        # 3. reinforce_lesson
        reinforced = self.server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "reinforce_lesson",
                    "arguments": {"lesson_id": lesson_id, "outcome": "confirmed"},
                },
            }
        )
        assert reinforced is not None
        self.assertFalse(reinforced["result"]["isError"])
        self.assertEqual(reinforced["result"]["structuredContent"]["reinforcement_count"], 1)

        # 4. list_playbooks
        playbooks = self.server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {
                    "name": "list_playbooks",
                    "arguments": {"tag": "auth"},
                },
            }
        )
        assert playbooks is not None
        self.assertGreaterEqual(len(playbooks["result"]["structuredContent"]["playbooks"]), 1)

    def test_serve_stdio_handles_notifications_and_parse_errors(self) -> None:
        in_buf = io.StringIO(
            "\n".join(
                [
                    json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                    json.dumps({"jsonrpc": "2.0", "id": 99, "method": "ping"}),
                    "{not valid json",
                ]
            )
            + "\n"
        )
        out_buf = io.StringIO()
        self.server.serve_stdio(in_stream=in_buf, out_stream=out_buf)

        lines = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["id"], 99)
        self.assertEqual(lines[0]["result"], {})
        self.assertEqual(lines[1]["error"]["code"], -32700)


class TestCLI(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, dict]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(argv)
        output = buf.getvalue().strip()
        return code, json.loads(output) if output else {}

    def test_cli_import_recall_reinforce_playbooks_stats(self) -> None:
        sample_path = Path(__file__).resolve().parent.parent / "examples" / "sample_runs.json"
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "memory.db")

            code, imp = self._run_cli(["--db", db_path, "import-runs", str(sample_path)])
            self.assertEqual(code, 0)
            self.assertEqual(imp["imported_runs"], 3)
            self.assertGreaterEqual(imp["new_lessons"], 3)

            code, rec = self._run_cli(["--db", db_path, "recall", "SQLite database locked", "--limit", "3"])
            self.assertEqual(code, 0)
            self.assertGreaterEqual(rec["count"], 1)
            top_id = rec["results"][0]["lesson_id"]

            code, reinf = self._run_cli(["--db", db_path, "reinforce", top_id, "--outcome", "helpful"])
            self.assertEqual(code, 0)
            self.assertEqual(reinf["reinforcement_count"], 1)

            code, pbs = self._run_cli(["--db", db_path, "playbooks", "--tag", "docker"])
            self.assertEqual(code, 0)
            self.assertGreaterEqual(pbs["count"], 1)

            code, st = self._run_cli(["--db", db_path, "stats"])
            self.assertEqual(code, 0)
            self.assertEqual(st["total_task_runs"], 3)


if __name__ == "__main__":
    unittest.main()
