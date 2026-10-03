"""Persistent task queue for autonomous missions."""

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PENDING = "PENDING"
READY = "READY"
RUNNING = "RUNNING"
BLOCKED = "BLOCKED"
COMPLETED = "COMPLETED"
FAILED = "FAILED"
RETRYING = "RETRYING"
SKIPPED = "SKIPPED"
SIMULATED = "SIMULATED"
NOT_VERIFIED = "NOT_VERIFIED"
CANCELLED = "CANCELLED"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write(path: Path, data: Any) -> None:
    """Write JSON via a temp file and rename.

    The ledger is the one file that records which real posts already exist. A
    plain `write_text` truncates first, so a crash or a full disk mid-write left
    a truncated ledger that no longer listed the completed publishes -- and the
    next run republished them. Losing that memory is worse than any crash.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, ensure_ascii=False, default=str)
    try:
        fd, tmp = tempfile.mkstemp(suffix=".tmp", prefix=f".{path.name}.",
                                   dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, str(path))
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except OSError:
        path.write_text(payload, encoding="utf-8")


class TaskManager:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tasks: List[Dict[str, Any]] = self._load()

    def _load(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text(encoding="utf-8-sig"))

    def save(self) -> None:
        _atomic_write(self.path, self.tasks)

    def ensure_tasks(self, tasks: List[Dict[str, Any]], role: str,
                     mission_id: str = "default-mission") -> None:
        # Scoped to the mission, not just the title. Keying on (title,
        # objective) alone meant a task that completed today blocked the same
        # task tomorrow forever: the ledger never expired, so after one
        # successful cycle every platform reported "already COMPLETED" and the
        # worker sat in standby permanently. One mission is one day's work.
        existing = {(t.get("mission_id", ""), t["title"], t.get("objective", ""))
                    for t in self.tasks
                    if t.get("status") not in (CANCELLED,)}
        for item in tasks:
            key = (item.get("mission_id", mission_id), item["title"],
                   item.get("objective", ""))
            if key in existing:
                continue
            self.tasks.append({
                "id": item.get("id", f"task-{uuid.uuid4().hex[:10]}"),
                "mission_id": item.get("mission_id", mission_id),
                "skill_id": item.get("skill_id", ""),
                "title": item["title"],
                "description": item.get("description", ""),
                "objective": item.get("objective", ""),
                "role": role,
                "priority": int(item.get("priority", 50)),
                "status": item.get("status", READY),
                "dependencies": item.get("dependencies", []),
                "inputs": item.get("inputs", {}),
                "created_at": _now(), "started_at": None,
                "completed_at": None, "retry_count": 0,
                "max_retries": int(item.get("max_retries", 2)),
                "result": None, "evidence": [], "error": None,
                "reward": 0.0, "next_action": item.get("next_action", ""),
                "parent_task_id": item.get("parent_task_id"),
            })
        self.save()

    def next_ready(self) -> Dict[str, Any] | None:
        completed = {t["id"] for t in self.tasks if t["status"] == COMPLETED}
        candidates = [t for t in self.tasks if t["status"] in (PENDING, READY)]
        ready = [t for t in candidates
                 if all(d in completed for d in t.get("dependencies", []))]
        for task in candidates:
            dependencies = [self._task_by_id(dep) for dep in task.get("dependencies", [])]
            if task not in ready and any(dep and dep["status"] in (FAILED, BLOCKED, CANCELLED, NOT_VERIFIED)
                                         for dep in dependencies):
                task["status"] = BLOCKED
        if any(task["status"] == BLOCKED for task in candidates):
            self.save()
        if not ready:
            return None
        task = sorted(ready, key=lambda t: (-t["priority"], t["created_at"]))[0]
        task["status"] = RUNNING
        task["started_at"] = _now()
        self.save()
        return task

    def _task_by_id(self, task_id: str,
                    mission_id: Optional[str] = None) -> Dict[str, Any] | None:
        """Find a task, preferring the current mission's copy.

        Platform task ids repeat across days (`publish-facebook` is reused), so
        a bare id lookup would keep returning yesterday's COMPLETED task and
        report the platform as already published. Scoping the lookup to the
        mission is what makes the rollover real.
        """
        matches = [task for task in self.tasks if task["id"] == task_id]
        if not matches:
            return None
        if mission_id:
            for task in matches:
                if task.get("mission_id") == mission_id:
                    return task
        return matches[-1]

    def complete(self, task: Dict[str, Any], result: str, evidence: List[str], reward: float) -> None:
        task.update(status=COMPLETED, completed_at=_now(), result=result,
                    evidence=evidence, reward=reward, error=None)
        self.save()

    def fail(self, task: Dict[str, Any], error: str, reward: float = -1.0) -> None:
        task["retry_count"] += 1
        task["error"] = error
        task["reward"] = reward
        task["status"] = RETRYING if task["retry_count"] < task["max_retries"] else FAILED
        self.save()

    def simulate(self, task: Dict[str, Any], result: str, evidence: List[str]) -> None:
        task.update(status=SIMULATED, completed_at=_now(), result=result,
                    evidence=evidence, reward=0.0, error=None)
        self.save()

    def mark_not_verified(self, task: Dict[str, Any], result: str,
                          evidence: Optional[List[str]] = None) -> None:
        """Record that a task could not reach a verified real outcome.

        Used when credentials, permissions, CAPTCHA/2FA, approval gates, or an
        external service prevent real verification. This is an honest state,
        never a fabricated success.
        """
        task.update(status=NOT_VERIFIED, completed_at=_now(), result=result,
                    evidence=evidence or [], reward=0.0, error=None)
        self.save()

    def block(self, task: Dict[str, Any], reason: str,
              evidence: Optional[List[str]] = None) -> None:
        """Mark a task BLOCKED by a genuine blocker requiring human attention."""
        task.update(status=BLOCKED, completed_at=_now(), result=reason,
                    evidence=evidence if evidence is not None else task.get("evidence", []),
                    reward=0.0, error=reason)
        self.save()

    def add_follow_up(self, parent: Dict[str, Any], title: str,
                      skill_id: str, objective: str, priority: int = 50) -> Dict[str, Any]:
        follow_up = {
            "id": f"{parent['id']}-followup-{uuid.uuid4().hex[:6]}",
            "mission_id": parent.get("mission_id", "default-mission"),
            "skill_id": skill_id,
            "title": title,
            "objective": objective,
            "priority": priority,
            "dependencies": [parent["id"]],
            "parent_task_id": parent["id"],
        }
        self.ensure_tasks([follow_up], parent.get("role", ""),
                          parent.get("mission_id", "default-mission"))
        return self.tasks[-1]

    def summary(self) -> Dict[str, int]:
        statuses = (PENDING, READY, RUNNING, BLOCKED, COMPLETED, FAILED,
                    RETRYING, SKIPPED, SIMULATED, NOT_VERIFIED, CANCELLED)
        return {status: sum(t["status"] == status for t in self.tasks)
                for status in statuses}
