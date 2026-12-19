"""Unit tests for LessonExtractor and SQLite FTS5 MemoryStore."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import unittest

from hindsight_memory.extractor import Lesson, LessonExtractor, compute_fingerprint
from hindsight_memory.store import MemoryStore


class TestLessonExtractor(unittest.TestCase):
    def setUp(self) -> None:
        self.extractor = LessonExtractor()

    def test_extracts_recovery_lesson_and_playbook(self) -> None:
        run = {
            "task": "Fix SQLite lock contention in worker pool",
            "outcome": "recovered",
            "errors": ["sqlite3.OperationalError: database is locked"],
            "steps": [
                {"tool": "pytest", "action": "Run concurrency test", "status": "failed", "error": "database is locked"},
                {"tool": "edit_file", "action": "Enable PRAGMA journal_mode=WAL", "status": "success"},
                {"tool": "pytest", "action": "Re-run concurrency test", "status": "success"},
            ],
            "resolution": "Enable WAL mode and busy_timeout=5000ms.",
            "tags": ["concurrency"],
        }
        lessons = self.extractor.extract(run)
        types = {l.lesson_type for l in lessons}
        self.assertIn("lesson", types)
        self.assertIn("playbook", types)

        recovery = next(l for l in lessons if l.lesson_type == "lesson")
        self.assertIn("database is locked", recovery.failure_cause)
        self.assertIn("WAL mode", recovery.fix_pattern)
        self.assertIn("sqlite", recovery.tags)
        self.assertIn("concurrency", recovery.tags)
        self.assertGreaterEqual(recovery.confidence, 0.7)

    def test_extracts_anti_pattern_on_repeated_failure(self) -> None:
        run = {
            "task": "Fetch paginated GitHub releases",
            "outcome": "failure",
            "errors": ["HTTP 429 Too Many Requests"],
            "steps": [
                {"tool": "http_get", "action": "Fetch page 1", "status": "failed", "error": "HTTP 429"},
                {"tool": "http_get", "action": "Retry immediately", "status": "failed", "error": "HTTP 429"},
            ],
            "resolution": "Respect Retry-After header and use exponential backoff.",
        }
        lessons = self.extractor.extract(run)
        anti_patterns = [l for l in lessons if l.lesson_type == "anti_pattern"]
        self.assertEqual(len(anti_patterns), 1)
        ap = anti_patterns[0]
        self.assertIn("Repeated failed attempts", ap.failure_cause)
        self.assertIn("rate-limit", ap.tags)
        self.assertIn("anti-pattern", ap.tags)

    def test_extract_requires_non_empty_task(self) -> None:
        with self.assertRaises(ValueError):
            self.extractor.extract({"task": "   ", "outcome": "success"})


class TestMemoryStore(unittest.TestCase):
    def setUp(self) -> None:
        self.store = MemoryStore(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_deduplication_merges_evidence_tags_and_boosts_confidence(self) -> None:
        run_one = {
            "task": "Migrate queue to SQLite",
            "outcome": "recovered",
            "errors": ["database is locked"],
            "resolution": "Enable WAL mode and busy_timeout.",
            "tags": ["worker"],
        }
        run_two = {
            "task": "Migrate queue to SQLite under heavy load",
            "outcome": "recovered",
            "errors": ["database is locked"],
            "resolution": "Enable WAL mode and busy_timeout.",
            "tags": ["production"],
        }

        res1 = self.store.record_task_run(run_one)
        res2 = self.store.record_task_run(run_two)

        self.assertEqual(res1["new_count"], 1)
        self.assertEqual(res2["new_count"], 0)
        self.assertEqual(res2["merged_count"], 1)

        lesson1 = res1["lessons"][0]
        lesson2 = res2["lessons"][0]
        self.assertEqual(lesson1["lesson_id"], lesson2["lesson_id"])
        self.assertEqual(lesson2["evidence_count"], 2)
        self.assertGreater(lesson2["confidence"], lesson1["confidence"])
        self.assertIn("worker", lesson2["tags"])
        self.assertIn("production", lesson2["tags"])

    def test_fts5_recall_ranking_and_filters(self) -> None:
        self.store.record_task_run(
            {
                "task": "Fix SQLite lock error during parallel writes",
                "outcome": "recovered",
                "errors": ["sqlite3.OperationalError: database is locked"],
                "resolution": "Turn on PRAGMA journal_mode=WAL.",
                "tags": ["sqlite"],
            }
        )
        self.store.record_task_run(
            {
                "task": "Build slim Python Docker container",
                "outcome": "success",
                "steps": [
                    {"tool": "edit_file", "action": "Add multi-stage Dockerfile", "status": "success"},
                    {"tool": "shell", "action": "Run docker build and healthcheck", "status": "success"},
                ],
                "resolution": "Use python:3.13-slim multi-stage build.",
                "tags": ["docker"],
            }
        )

        results = self.store.recall_lessons("sqlite database locked WAL", limit=3)
        self.assertGreaterEqual(len(results), 1)
        self.assertIn("sqlite", results[0]["tags"])
        self.assertGreater(results[0]["score"], 0.0)

        playbooks = self.store.recall_lessons("docker container", lesson_type="playbook")
        self.assertEqual(len(playbooks), 1)
        self.assertEqual(playbooks[0]["lesson_type"], "playbook")

    def test_recency_decay_prefers_fresher_lesson(self) -> None:
        now = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)
        old_ts = (now - timedelta(days=180)).isoformat().replace("+00:00", "Z")
        new_ts = (now - timedelta(days=1)).isoformat().replace("+00:00", "Z")

        old_fp = compute_fingerprint("lesson", "timeout connecting to postgres", "increase pool timeout old")
        new_fp = compute_fingerprint("lesson", "timeout connecting to postgres", "increase pool timeout new")

        self.store.upsert_lesson(
            Lesson(
                lesson_id="lsn_old",
                fingerprint=old_fp,
                lesson_type="lesson",
                title="Old postgres timeout fix",
                task_context="Postgres timeout",
                failure_cause="timeout connecting to postgres",
                fix_pattern="increase pool timeout old",
                confidence=0.80,
                tags=["sql", "timeout"],
                created_at=old_ts,
                updated_at=old_ts,
            )
        )
        self.store.upsert_lesson(
            Lesson(
                lesson_id="lsn_new",
                fingerprint=new_fp,
                lesson_type="lesson",
                title="New postgres timeout fix",
                task_context="Postgres timeout",
                failure_cause="timeout connecting to postgres",
                fix_pattern="increase pool timeout new",
                confidence=0.80,
                tags=["sql", "timeout"],
                created_at=new_ts,
                updated_at=new_ts,
            )
        )

        recalled = self.store.recall_lessons("postgres timeout", limit=2, half_life_days=30.0, now=now)
        self.assertEqual(len(recalled), 2)
        self.assertEqual(recalled[0]["lesson_id"], "lsn_new")
        self.assertGreater(recalled[0]["decay_factor"], recalled[1]["decay_factor"])
        self.assertGreater(recalled[0]["effective_confidence"], recalled[1]["effective_confidence"])

    def test_reinforce_lesson_and_list_playbooks(self) -> None:
        res = self.store.record_task_run(
            {
                "task": "Run CI lint and unit test pipeline",
                "outcome": "success",
                "steps": [
                    {"tool": "shell", "action": "Run python -m unittest discover -s tests -v", "status": "success"},
                    {"tool": "shell", "action": "Verify zero external runtime dependencies", "status": "success"},
                ],
                "resolution": "Always run stdlib unittest discovery in CI.",
                "tags": ["ci", "python"],
            }
        )
        lesson_id = res["lessons"][0]["lesson_id"]
        before = res["lessons"][0]["confidence"]

        boosted = self.store.reinforce_lesson(lesson_id, outcome="helpful", note="Worked on Python 3.13 too")
        self.assertGreater(boosted["confidence"], before)
        self.assertEqual(boosted["reinforcement_count"], 1)
        self.assertIn("Worked on Python 3.13 too", boosted["fix_pattern"])

        penalized = self.store.reinforce_lesson(lesson_id, outcome="contradicted")
        self.assertLess(penalized["confidence"], boosted["confidence"])

        with self.assertRaises(KeyError):
            self.store.reinforce_lesson("lsn_does_not_exist")

        playbooks = self.store.list_playbooks(tag="ci")
        self.assertEqual(len(playbooks), 1)
        self.assertEqual(playbooks[0]["lesson_id"], lesson_id)

        stats = self.store.stats()
        self.assertEqual(stats["total_task_runs"], 1)
        self.assertEqual(stats["total_lessons"], 1)


if __name__ == "__main__":
    unittest.main()
