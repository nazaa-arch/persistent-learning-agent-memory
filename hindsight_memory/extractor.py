"""Distills raw agent task execution traces into structured lessons, anti-patterns, and playbooks."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import re
from typing import Any


VALID_LESSON_TYPES = ("lesson", "anti_pattern", "playbook")

_DOMAIN_TAG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sqlite", re.compile(r"\b(sqlite|fts5|database is locked|wal)\b", re.IGNORECASE)),
    ("sql", re.compile(r"\b(sql|postgres|mysql|migration|schema|query)\b", re.IGNORECASE)),
    ("timeout", re.compile(r"\b(timeout|timed out|deadline exceeded)\b", re.IGNORECASE)),
    ("rate-limit", re.compile(r"\b(429|rate limit|too many requests|backoff)\b", re.IGNORECASE)),
    ("auth", re.compile(r"\b(401|403|unauthorized|forbidden|token|oauth|api key|credential)\b", re.IGNORECASE)),
    ("network", re.compile(r"\b(connection refused|econnreset|dns|ssl|tls|http|socket)\b", re.IGNORECASE)),
    ("filesystem", re.compile(r"\b(enoent|permission denied|file not found|path|directory)\b", re.IGNORECASE)),
    ("git", re.compile(r"\b(git|rebase|merge conflict|branch|commit)\b", re.IGNORECASE)),
    ("docker", re.compile(r"\b(docker|container|dockerfile|compose|image)\b", re.IGNORECASE)),
    ("python", re.compile(r"\b(python|pip|venv|pytest|unittest|traceback|importerror)\b", re.IGNORECASE)),
    ("typescript", re.compile(r"\b(typescript|tsc|npm|node|tsconfig|mcp)\b", re.IGNORECASE)),
    ("testing", re.compile(r"\b(test|flaky|assertion|mock|fixture|ci)\b", re.IGNORECASE)),
)


def utc_now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def normalize_text(text: str) -> str:
    """Normalize text for deterministic fingerprinting and deduplication."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    cleaned = re.sub(r"[^a-z0-9\s\-_/:.]", "", cleaned)
    return cleaned.strip()


def compute_fingerprint(lesson_type: str, failure_cause: str, fix_pattern: str) -> str:
    """Compute a stable SHA-256 fingerprint for deduplicating lessons."""
    payload = "|".join(
        [
            normalize_text(lesson_type),
            normalize_text(failure_cause),
            normalize_text(fix_pattern),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def clamp_confidence(value: float) -> float:
    """Clamp confidence to the valid [0.05, 0.99] range."""
    return round(max(0.05, min(0.99, float(value))), 4)


@dataclass
class TaskRun:
    """Structured representation of an agent task execution trace."""

    task: str
    outcome: str = "success"
    steps: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    resolution: str = ""
    tags: list[str] = field(default_factory=list)
    run_id: str | None = None
    timestamp: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskRun":
        return cls(
            task=str(data.get("task", "")).strip(),
            outcome=str(data.get("outcome", "success")).strip().lower() or "success",
            steps=list(data.get("steps") or []),
            errors=[str(e).strip() for e in (data.get("errors") or []) if str(e).strip()],
            resolution=str(data.get("resolution", "")).strip(),
            tags=[str(t).strip().lower() for t in (data.get("tags") or []) if str(t).strip()],
            run_id=str(data["run_id"]).strip() if data.get("run_id") else None,
            timestamp=str(data["timestamp"]).strip() if data.get("timestamp") else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "task": self.task,
            "outcome": self.outcome,
            "steps": self.steps,
            "errors": self.errors,
            "resolution": self.resolution,
            "tags": self.tags,
            "timestamp": self.timestamp,
        }


@dataclass
class Lesson:
    """Distilled, reusable knowledge record extracted from one or more task runs."""

    lesson_id: str
    fingerprint: str
    lesson_type: str
    title: str
    task_context: str
    failure_cause: str
    fix_pattern: str
    confidence: float
    tags: list[str] = field(default_factory=list)
    evidence_count: int = 1
    reinforcement_count: int = 0
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    last_recalled_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "lesson_id": self.lesson_id,
            "fingerprint": self.fingerprint,
            "lesson_type": self.lesson_type,
            "title": self.title,
            "task_context": self.task_context,
            "failure_cause": self.failure_cause,
            "fix_pattern": self.fix_pattern,
            "confidence": self.confidence,
            "tags": list(self.tags),
            "evidence_count": self.evidence_count,
            "reinforcement_count": self.reinforcement_count,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_recalled_at": self.last_recalled_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Lesson":
        return cls(
            lesson_id=str(data["lesson_id"]),
            fingerprint=str(data["fingerprint"]),
            lesson_type=str(data["lesson_type"]),
            title=str(data["title"]),
            task_context=str(data.get("task_context", "")),
            failure_cause=str(data.get("failure_cause", "")),
            fix_pattern=str(data.get("fix_pattern", "")),
            confidence=clamp_confidence(float(data.get("confidence", 0.5))),
            tags=list(data.get("tags") or []),
            evidence_count=int(data.get("evidence_count", 1)),
            reinforcement_count=int(data.get("reinforcement_count", 0)),
            created_at=str(data.get("created_at", utc_now_iso())),
            updated_at=str(data.get("updated_at", utc_now_iso())),
            last_recalled_at=data.get("last_recalled_at"),
        )


class LessonExtractor:
    """Extracts structured lessons learned, anti-patterns, and playbooks from execution traces."""

    def extract(self, run: dict[str, Any] | TaskRun) -> list[Lesson]:
        """Distill a single task execution trace into zero or more structured `Lesson` records."""
        parsed = run if isinstance(run, TaskRun) else TaskRun.from_dict(run)
        if not parsed.task:
            raise ValueError("TaskRun must include a non-empty 'task' description.")

        timestamp = parsed.timestamp or utc_now_iso()
        failed_steps = [s for s in parsed.steps if self._is_failed_step(s)]
        succeeded_steps = [s for s in parsed.steps if self._is_succeeded_step(s)]

        step_errors = [
            str(s.get("error") or s.get("output") or "").strip()
            for s in failed_steps
            if str(s.get("error") or s.get("output") or "").strip()
        ]
        all_errors = self._dedupe_preserve_order(parsed.errors + step_errors)
        tags = self._infer_tags(parsed, all_errors)

        lessons: list[Lesson] = []
        is_recovered = parsed.outcome in ("success", "recovered", "partial") and (
            bool(all_errors) or bool(failed_steps)
        )

        # 1. Recovery lesson: failure occurred, then a concrete fix/resolution succeeded.
        if is_recovered:
            failure_cause = self._summarize_failure(all_errors, failed_steps)
            fix_pattern = self._summarize_fix(parsed.resolution, succeeded_steps)
            confidence = 0.78 if parsed.outcome in ("success", "recovered") else 0.62
            lessons.append(
                self._build_lesson(
                    lesson_type="lesson",
                    title=self._make_title("Lesson", parsed.task, failure_cause),
                    task_context=parsed.task,
                    failure_cause=failure_cause,
                    fix_pattern=fix_pattern,
                    confidence=confidence,
                    tags=tags,
                    timestamp=timestamp,
                )
            )

        # 2. Anti-pattern: explicit failure outcome OR repeated failed steps with same tool/action.
        repeated_action = self._find_repeated_failed_action(failed_steps)
        if parsed.outcome == "failure" or repeated_action is not None:
            if repeated_action is not None:
                cause = (
                    f"Repeated failed attempts on '{repeated_action}': "
                    f"{self._summarize_failure(all_errors, failed_steps)}"
                )
                avoidance = (
                    parsed.resolution
                    or f"Stop retrying '{repeated_action}' blindly; inspect error state and change strategy before retrying."
                )
                confidence = 0.74
            else:
                cause = self._summarize_failure(all_errors, failed_steps)
                avoidance = (
                    parsed.resolution
                    or "Avoid repeating this failing sequence without pre-flight validation and error handling."
                )
                confidence = 0.68

            lessons.append(
                self._build_lesson(
                    lesson_type="anti_pattern",
                    title=self._make_title("Anti-pattern", parsed.task, cause),
                    task_context=parsed.task,
                    failure_cause=cause,
                    fix_pattern=avoidance,
                    confidence=confidence,
                    tags=self._dedupe_preserve_order(tags + ["anti-pattern"]),
                    timestamp=timestamp,
                )
            )

        # 3. Playbook: successful multi-step execution trace (or clean success with resolution).
        if parsed.outcome in ("success", "recovered") and (
            len(succeeded_steps) >= 2 or (not all_errors and (parsed.resolution or succeeded_steps))
        ):
            playbook_steps = self._format_playbook_steps(succeeded_steps, parsed.resolution)
            if playbook_steps:
                confidence = 0.80 if not all_errors else 0.72
                lessons.append(
                    self._build_lesson(
                        lesson_type="playbook",
                        title=self._make_title("Playbook", parsed.task, ""),
                        task_context=parsed.task,
                        failure_cause="Standard verified workflow",
                        fix_pattern=playbook_steps,
                        confidence=confidence,
                        tags=self._dedupe_preserve_order(tags + ["playbook"]),
                        timestamp=timestamp,
                    )
                )

        # Fallback: ensure a trace with a resolution always yields at least one lesson.
        if not lessons and parsed.resolution:
            lessons.append(
                self._build_lesson(
                    lesson_type="lesson",
                    title=self._make_title("Lesson", parsed.task, ""),
                    task_context=parsed.task,
                    failure_cause="Task execution insight",
                    fix_pattern=parsed.resolution,
                    confidence=0.60,
                    tags=tags,
                    timestamp=timestamp,
                )
            )

        return lessons

    def _build_lesson(
        self,
        *,
        lesson_type: str,
        title: str,
        task_context: str,
        failure_cause: str,
        fix_pattern: str,
        confidence: float,
        tags: list[str],
        timestamp: str,
    ) -> Lesson:
        fingerprint = compute_fingerprint(lesson_type, failure_cause, fix_pattern)
        lesson_id = f"lsn_{fingerprint[:12]}"
        return Lesson(
            lesson_id=lesson_id,
            fingerprint=fingerprint,
            lesson_type=lesson_type,
            title=title[:140],
            task_context=task_context,
            failure_cause=failure_cause,
            fix_pattern=fix_pattern,
            confidence=clamp_confidence(confidence),
            tags=sorted(set(t.lower() for t in tags if t)),
            evidence_count=1,
            reinforcement_count=0,
            created_at=timestamp,
            updated_at=timestamp,
            last_recalled_at=None,
        )

    @staticmethod
    def _is_failed_step(step: dict[str, Any]) -> bool:
        status = str(step.get("status", "")).strip().lower()
        return status in ("error", "failed", "failure", "timeout") or bool(step.get("error"))

    @staticmethod
    def _is_succeeded_step(step: dict[str, Any]) -> bool:
        status = str(step.get("status", "")).strip().lower()
        if status in ("ok", "success", "succeeded", "passed"):
            return True
        return not status and not step.get("error")

    @staticmethod
    def _summarize_failure(errors: list[str], failed_steps: list[dict[str, Any]]) -> str:
        if errors:
            return "; ".join(errors[:2])
        if failed_steps:
            actions = [
                str(s.get("action") or s.get("tool") or "step").strip()
                for s in failed_steps[:2]
            ]
            return f"Failed during: {', '.join(actions)}"
        return "Unspecified execution failure"

    @staticmethod
    def _summarize_fix(resolution: str, succeeded_steps: list[dict[str, Any]]) -> str:
        if resolution:
            return resolution
        if succeeded_steps:
            actions = [
                str(s.get("action") or s.get("notes") or s.get("tool") or "").strip()
                for s in succeeded_steps[-2:]
                if str(s.get("action") or s.get("notes") or s.get("tool") or "").strip()
            ]
            if actions:
                return " -> ".join(actions)
        return "Verify preconditions and apply targeted recovery."

    @staticmethod
    def _format_playbook_steps(succeeded_steps: list[dict[str, Any]], resolution: str) -> str:
        parts: list[str] = []
        for idx, step in enumerate(succeeded_steps, start=1):
            tool = str(step.get("tool", "")).strip()
            action = str(step.get("action") or step.get("notes") or "").strip()
            if tool and action:
                parts.append(f"{idx}. [{tool}] {action}")
            elif action:
                parts.append(f"{idx}. {action}")
            elif tool:
                parts.append(f"{idx}. [{tool}]")
        if resolution and resolution not in " ".join(parts):
            parts.append(f"Outcome rule: {resolution}")
        return " | ".join(parts)

    @staticmethod
    def _find_repeated_failed_action(failed_steps: list[dict[str, Any]]) -> str | None:
        counts: dict[str, int] = {}
        for step in failed_steps:
            key = str(step.get("tool") or step.get("action") or "").strip().lower()
            if not key:
                continue
            counts[key] = counts.get(key, 0) + 1
            if counts[key] >= 2:
                return key
        return None

    @staticmethod
    def _make_title(prefix: str, task: str, detail: str) -> str:
        short_task = re.sub(r"\s+", " ", task).strip()
        if len(short_task) > 72:
            short_task = short_task[:69].rstrip() + "..."
        if detail:
            short_detail = re.sub(r"\s+", " ", detail).strip()
            if len(short_detail) > 48:
                short_detail = short_detail[:45].rstrip() + "..."
            return f"{prefix}: {short_task} ({short_detail})"
        return f"{prefix}: {short_task}"

    @staticmethod
    def _infer_tags(run: TaskRun, errors: list[str]) -> list[str]:
        tags = list(run.tags)
        corpus_parts = [run.task, run.resolution] + errors
        for step in run.steps:
            tool = str(step.get("tool", "")).strip().lower()
            if tool:
                tags.append(re.sub(r"[^a-z0-9\-_]", "-", tool))
            for field_name in ("action", "error", "notes"):
                val = str(step.get(field_name, "")).strip()
                if val:
                    corpus_parts.append(val)

        corpus = " ".join(corpus_parts)
        for tag, pattern in _DOMAIN_TAG_PATTERNS:
            if pattern.search(corpus):
                tags.append(tag)

        return LessonExtractor._dedupe_preserve_order(t for t in tags if t)

    @staticmethod
    def _dedupe_preserve_order(items: Any) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for item in items:
            if item not in seen:
                seen.add(item)
                result.append(item)
        return result
