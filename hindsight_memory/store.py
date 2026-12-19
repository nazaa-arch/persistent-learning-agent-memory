"""SQLite + FTS5 persistent store with deduplication, confidence reinforcement, and decay-weighted recall."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
from typing import Any

from .extractor import Lesson, LessonExtractor, clamp_confidence, utc_now_iso


_FTS_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS task_runs (
    run_id TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    outcome TEXT NOT NULL,
    raw_json TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS lessons (
    lesson_id TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL UNIQUE,
    lesson_type TEXT NOT NULL,
    title TEXT NOT NULL,
    task_context TEXT NOT NULL,
    failure_cause TEXT NOT NULL,
    fix_pattern TEXT NOT NULL,
    confidence REAL NOT NULL,
    tags_json TEXT NOT NULL,
    evidence_count INTEGER NOT NULL DEFAULT 1,
    reinforcement_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_recalled_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_lessons_type ON lessons(lesson_type);
CREATE INDEX IF NOT EXISTS idx_lessons_confidence ON lessons(confidence DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS lessons_fts USING fts5(
    lesson_id UNINDEXED,
    title,
    task_context,
    failure_cause,
    fix_pattern,
    tags,
    lesson_type,
    tokenize='porter unicode61'
);
"""


def _parse_iso(ts: str | None) -> datetime:
    if not ts:
        return datetime.now(timezone.utc)
    normalized = ts.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _build_fts_query(query: str) -> str:
    tokens = _FTS_TOKEN_RE.findall((query or "").lower())
    # Deduplicate while preserving order
    unique: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        if len(tok) >= 2 and tok not in seen:
            seen.add(tok)
            unique.append(tok)
    if not unique:
        return ""
    return " OR ".join(f'"{tok}"*' if len(tok) >= 4 else f'"{tok}"' for tok in unique[:16])


class MemoryStore:
    """Persistent SQLite + FTS5 learning memory store for AI agents."""

    def __init__(self, db_path: str | Path = "hindsight_memory.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._configure()
        self._init_schema()

    def _configure(self) -> None:
        self._conn.execute("PRAGMA foreign_keys = ON;")
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.execute("PRAGMA synchronous = NORMAL;")

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(_SCHEMA_SQL)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _row_to_lesson(self, row: sqlite3.Row) -> Lesson:
        return Lesson(
            lesson_id=row["lesson_id"],
            fingerprint=row["fingerprint"],
            lesson_type=row["lesson_type"],
            title=row["title"],
            task_context=row["task_context"],
            failure_cause=row["failure_cause"],
            fix_pattern=row["fix_pattern"],
            confidence=float(row["confidence"]),
            tags=json.loads(row["tags_json"]),
            evidence_count=int(row["evidence_count"]),
            reinforcement_count=int(row["reinforcement_count"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            last_recalled_at=row["last_recalled_at"],
        )

    def _sync_fts(self, lesson: Lesson) -> None:
        self._conn.execute(
            "DELETE FROM lessons_fts WHERE lesson_id = ?",
            (lesson.lesson_id,),
        )
        self._conn.execute(
            """
            INSERT INTO lessons_fts (
                lesson_id, title, task_context, failure_cause, fix_pattern, tags, lesson_type
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                lesson.lesson_id,
                lesson.title,
                lesson.task_context,
                lesson.failure_cause,
                lesson.fix_pattern,
                " ".join(lesson.tags),
                lesson.lesson_type,
            ),
        )

    def upsert_lesson(self, lesson: Lesson) -> tuple[Lesson, bool]:
        """Insert a new lesson or deduplicate & reinforce an existing one with the same fingerprint.

        Returns `(stored_lesson, is_new)`.
        """
        existing_row = self._conn.execute(
            "SELECT * FROM lessons WHERE fingerprint = ?",
            (lesson.fingerprint,),
        ).fetchone()

        with self._conn:
            if existing_row is None:
                self._conn.execute(
                    """
                    INSERT INTO lessons (
                        lesson_id, fingerprint, lesson_type, title, task_context,
                        failure_cause, fix_pattern, confidence, tags_json,
                        evidence_count, reinforcement_count, created_at, updated_at, last_recalled_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        lesson.lesson_id,
                        lesson.fingerprint,
                        lesson.lesson_type,
                        lesson.title,
                        lesson.task_context,
                        lesson.failure_cause,
                        lesson.fix_pattern,
                        clamp_confidence(lesson.confidence),
                        json.dumps(sorted(set(lesson.tags))),
                        lesson.evidence_count,
                        lesson.reinforcement_count,
                        lesson.created_at,
                        lesson.updated_at,
                        lesson.last_recalled_at,
                    ),
                )
                self._sync_fts(lesson)
                return lesson, True

            existing = self._row_to_lesson(existing_row)
            merged_tags = sorted(set(existing.tags) | set(lesson.tags))
            boosted_conf = clamp_confidence(
                existing.confidence + 0.08 * (1.0 - existing.confidence)
            )
            updated_context = (
                lesson.task_context
                if len(lesson.task_context) > len(existing.task_context)
                else existing.task_context
            )
            updated_fix = (
                lesson.fix_pattern
                if len(lesson.fix_pattern) > len(existing.fix_pattern)
                else existing.fix_pattern
            )
            now_ts = lesson.updated_at or utc_now_iso()

            merged = Lesson(
                lesson_id=existing.lesson_id,
                fingerprint=existing.fingerprint,
                lesson_type=existing.lesson_type,
                title=existing.title,
                task_context=updated_context,
                failure_cause=existing.failure_cause,
                fix_pattern=updated_fix,
                confidence=boosted_conf,
                tags=merged_tags,
                evidence_count=existing.evidence_count + max(1, lesson.evidence_count),
                reinforcement_count=existing.reinforcement_count,
                created_at=existing.created_at,
                updated_at=now_ts,
                last_recalled_at=existing.last_recalled_at,
            )
            self._conn.execute(
                """
                UPDATE lessons
                SET task_context = ?, fix_pattern = ?, confidence = ?, tags_json = ?,
                    evidence_count = ?, updated_at = ?
                WHERE lesson_id = ?
                """,
                (
                    merged.task_context,
                    merged.fix_pattern,
                    merged.confidence,
                    json.dumps(merged.tags),
                    merged.evidence_count,
                    merged.updated_at,
                    merged.lesson_id,
                ),
            )
            self._sync_fts(merged)
            return merged, False

    def record_task_run(
        self,
        run: dict[str, Any],
        *,
        extractor: LessonExtractor | None = None,
    ) -> dict[str, Any]:
        """Record a task run trace, extract structured lessons, and persist/deduplicate them."""
        active_extractor = extractor or LessonExtractor()
        recorded_at = str(run.get("timestamp") or utc_now_iso())
        run_id = str(run.get("run_id") or "").strip()
        if not run_id:
            digest = hashlib.sha256(
                f"{run.get('task', '')}|{recorded_at}|{json.dumps(run, sort_keys=True)}".encode("utf-8")
            ).hexdigest()[:12]
            run_id = f"run_{digest}"

        extracted = active_extractor.extract(run)

        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO task_runs (run_id, task, outcome, raw_json, recorded_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    str(run.get("task", "")),
                    str(run.get("outcome", "success")).lower(),
                    json.dumps(run, sort_keys=True),
                    recorded_at,
                ),
            )

        stored_lessons: list[dict[str, Any]] = []
        new_count = 0
        merged_count = 0
        for lesson in extracted:
            stored, is_new = self.upsert_lesson(lesson)
            if is_new:
                new_count += 1
            else:
                merged_count += 1
            item = stored.to_dict()
            item["status"] = "created" if is_new else "merged"
            stored_lessons.append(item)

        return {
            "run_id": run_id,
            "extracted_count": len(extracted),
            "new_count": new_count,
            "merged_count": merged_count,
            "lessons": stored_lessons,
        }

    def recall_lessons(
        self,
        query: str,
        *,
        limit: int = 5,
        lesson_type: str | None = None,
        tags: list[str] | None = None,
        min_confidence: float = 0.0,
        half_life_days: float = 45.0,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Recall lessons ranked by hybrid FTS5 BM25 relevance, confidence, evidence, and time decay."""
        current_time = now.astimezone(timezone.utc) if now else datetime.now(timezone.utc)
        fts_query = _build_fts_query(query)
        candidate_limit = max(25, limit * 5)

        params: list[Any] = []
        where_clauses = ["l.confidence >= ?"]
        params.append(float(min_confidence))

        if lesson_type:
            where_clauses.append("l.lesson_type = ?")
            params.append(lesson_type.strip().lower())

        if fts_query:
            sql = f"""
                SELECT l.*, bm25(lessons_fts, 2.5, 1.5, 2.0, 2.0, 1.2, 0.5) AS bm25_rank
                FROM lessons_fts
                JOIN lessons AS l ON l.lesson_id = lessons_fts.lesson_id
                WHERE lessons_fts MATCH ? AND {' AND '.join(where_clauses)}
                ORDER BY bm25_rank ASC
                LIMIT ?
            """
            rows = self._conn.execute(sql, [fts_query, *params, candidate_limit]).fetchall()
        else:
            sql = f"""
                SELECT l.*, 0.0 AS bm25_rank
                FROM lessons AS l
                WHERE {' AND '.join(where_clauses)}
                ORDER BY l.confidence DESC, l.updated_at DESC
                LIMIT ?
            """
            rows = self._conn.execute(sql, [*params, candidate_limit]).fetchall()

        required_tags = {t.strip().lower() for t in (tags or []) if t.strip()}
        scored: list[dict[str, Any]] = []

        for row in rows:
            lesson = self._row_to_lesson(row)
            if required_tags and not required_tags.issubset(set(lesson.tags)):
                continue

            raw_bm25 = float(row["bm25_rank"])
            if fts_query:
                # In SQLite FTS5, more negative bm25() means a stronger match.
                magnitude = max(0.0, -raw_bm25)
                text_score = 0.15 + 0.85 * (magnitude / (1.0 + magnitude))
            else:
                text_score = 0.5

            anchor_ts = lesson.updated_at
            if lesson.last_recalled_at and lesson.last_recalled_at > anchor_ts:
                anchor_ts = lesson.last_recalled_at
            age_days = max(0.0, (current_time - _parse_iso(anchor_ts)).total_seconds() / 86400.0)
            decay_factor = math.exp(-math.log(2.0) * age_days / max(1.0, half_life_days))

            effective_confidence = lesson.confidence * (0.35 + 0.65 * decay_factor)
            evidence_score = min(1.0, math.log1p(lesson.evidence_count) / math.log1p(10))
            final_score = (
                0.50 * text_score
                + 0.35 * effective_confidence
                + 0.15 * evidence_score
            )

            entry = lesson.to_dict()
            entry["score"] = round(final_score, 4)
            entry["text_score"] = round(text_score, 4)
            entry["decay_factor"] = round(decay_factor, 4)
            entry["effective_confidence"] = round(effective_confidence, 4)
            scored.append(entry)

        scored.sort(key=lambda item: (item["score"], item["confidence"]), reverse=True)
        top_results = scored[: max(1, int(limit))]

        if top_results:
            recalled_at = current_time.replace(microsecond=0).isoformat().replace("+00:00", "Z")
            with self._conn:
                self._conn.executemany(
                    "UPDATE lessons SET last_recalled_at = ? WHERE lesson_id = ?",
                    [(recalled_at, item["lesson_id"]) for item in top_results],
                )
            for item in top_results:
                item["last_recalled_at"] = recalled_at

        return top_results

    def reinforce_lesson(
        self,
        lesson_id: str,
        *,
        delta: float | None = None,
        outcome: str = "helpful",
        note: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Adjust a lesson's confidence based on downstream feedback and refresh its recency."""
        row = self._conn.execute(
            "SELECT * FROM lessons WHERE lesson_id = ?",
            (lesson_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Lesson not found: {lesson_id}")

        lesson = self._row_to_lesson(row)
        outcome_key = (outcome or "helpful").strip().lower()
        if delta is None:
            delta_map = {
                "helpful": 0.12,
                "confirmed": 0.15,
                "unhelpful": -0.15,
                "contradicted": -0.22,
                "obsolete": -0.25,
            }
            delta = delta_map.get(outcome_key, 0.10)

        new_confidence = clamp_confidence(lesson.confidence + float(delta))
        updated_fix = lesson.fix_pattern
        if note and note.strip() and note.strip() not in updated_fix:
            updated_fix = f"{updated_fix} | Note: {note.strip()}"

        ts = (
            now.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
            if now
            else utc_now_iso()
        )
        updated = Lesson(
            lesson_id=lesson.lesson_id,
            fingerprint=lesson.fingerprint,
            lesson_type=lesson.lesson_type,
            title=lesson.title,
            task_context=lesson.task_context,
            failure_cause=lesson.failure_cause,
            fix_pattern=updated_fix,
            confidence=new_confidence,
            tags=lesson.tags,
            evidence_count=lesson.evidence_count,
            reinforcement_count=lesson.reinforcement_count + 1,
            created_at=lesson.created_at,
            updated_at=ts,
            last_recalled_at=lesson.last_recalled_at,
        )

        with self._conn:
            self._conn.execute(
                """
                UPDATE lessons
                SET confidence = ?, fix_pattern = ?, reinforcement_count = ?, updated_at = ?
                WHERE lesson_id = ?
                """,
                (
                    updated.confidence,
                    updated.fix_pattern,
                    updated.reinforcement_count,
                    updated.updated_at,
                    updated.lesson_id,
                ),
            )
            self._sync_fts(updated)

        result = updated.to_dict()
        result["previous_confidence"] = lesson.confidence
        result["delta_applied"] = round(updated.confidence - lesson.confidence, 4)
        return result

    def list_playbooks(
        self,
        *,
        tag: str | None = None,
        min_confidence: float = 0.0,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """List stored reusable playbooks ordered by confidence and evidence."""
        rows = self._conn.execute(
            """
            SELECT * FROM lessons
            WHERE lesson_type = 'playbook' AND confidence >= ?
            ORDER BY confidence DESC, evidence_count DESC, updated_at DESC
            LIMIT ?
            """,
            (float(min_confidence), max(1, int(limit)) * 3),
        ).fetchall()

        results: list[dict[str, Any]] = []
        tag_filter = tag.strip().lower() if tag else None
        for row in rows:
            lesson = self._row_to_lesson(row)
            if tag_filter and tag_filter not in lesson.tags:
                continue
            results.append(lesson.to_dict())
            if len(results) >= int(limit):
                break
        return results

    def get_lesson(self, lesson_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM lessons WHERE lesson_id = ?",
            (lesson_id,),
        ).fetchone()
        return self._row_to_lesson(row).to_dict() if row else None

    def stats(self) -> dict[str, Any]:
        run_count = int(self._conn.execute("SELECT COUNT(*) FROM task_runs").fetchone()[0])
        type_rows = self._conn.execute(
            "SELECT lesson_type, COUNT(*) AS cnt, AVG(confidence) AS avg_conf FROM lessons GROUP BY lesson_type"
        ).fetchall()
        by_type = {
            r["lesson_type"]: {
                "count": int(r["cnt"]),
                "avg_confidence": round(float(r["avg_conf"]), 4),
            }
            for r in type_rows
        }
        total_lessons = sum(v["count"] for v in by_type.values())
        return {
            "db_path": self.db_path,
            "total_task_runs": run_count,
            "total_lessons": total_lessons,
            "by_type": by_type,
        }
