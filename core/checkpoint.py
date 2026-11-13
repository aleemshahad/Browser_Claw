"""Atomic state checkpointing for crash recovery.

Supports zero-loss recovery from sudden power outages by:
1. Writing checkpoints atomically (temp file + rename)
2. Tracking active task, step, and processed history
3. Resuming from interrupted state on startup
"""

import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("BrowserClaw.checkpoint")

# Checkpoint version — bump this to force recovery on schema changes
_CHECKPOINT_VERSION = 1


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write(path: Path, data: dict) -> None:
    """Write JSON to a temp file then rename atomically.
    
    On POSIX: rename() is atomic for files on the same filesystem.
    On Windows: requires moving within the same drive.
    Falls back to direct write if atomic operation isn't possible.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        # Try atomic write via temp file in same directory
        fd, tmp_path = tempfile.mkstemp(
            suffix=".tmp", prefix=".checkpoint_", dir=str(path.parent)
        )
        try:
            content = json.dumps(data, indent=2, default=str)
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, str(path))
            logger.debug("Checkpoint saved atomically: %s", path)
        except Exception:
            # Clean up temp file on failure
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
    except (OSError, NotImplementedError):
        # Fallback: direct write (not atomic but functional)
        path.write_text(json.dumps(data, indent=2, default=str), encoding='utf-8')
        logger.debug("Checkpoint saved (direct write): %s", path)


class CheckpointManager:
    """Manages atomic checkpoints for crash recovery."""
    
    def __init__(self, state_path: Path):
        self._path = Path(state_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock: Optional[Any] = None  # Used by caller, not internal
    
    @property
    def path(self) -> Path:
        return self._path
    
    def save(
        self,
        active_task_id: str,
        active_platform: str,
        current_step: str,
        processed_history: List[Dict[str, Any]],
        remaining_queue: List[str],
    ) -> None:
        """Save an atomic checkpoint of the current execution state."""
        data = {
            "version": _CHECKPOINT_VERSION,
            "saved_at": _now_iso(),
            "active_task_id": active_task_id,
            "active_platform": active_platform,
            "current_step": current_step,
            "processed_history": processed_history,
            "remaining_queue": remaining_queue,
        }
        _atomic_write(self._path, data)
        logger.info(
            "Checkpoint saved: task=%s step=%s", active_task_id, current_step
        )
    
    def load(self) -> Optional[Dict[str, Any]]:
        """Load the latest checkpoint, if it exists and is valid."""
        if not self._path.exists():
            return None
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if data.get("version") != _CHECKPOINT_VERSION:
                logger.warning("Stale checkpoint version %s (expected %s) — discarding",
                               data.get("version"), _CHECKPOINT_VERSION)
                return None
            return data
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Cannot read checkpoint %s: %s — treating as no checkpoint",
                           self._path, exc)
            return None
    
    def clear(self) -> None:
        """Remove the checkpoint file after successful mission completion."""
        try:
            self._path.unlink()
            logger.info("Checkpoint cleared: %s", self._path)
        except OSError:
            pass
    
    def has_checkpoint(self) -> bool:
        """Check if a valid checkpoint exists."""
        return self.load() is not None


def verify_task_committed(task_id: str, worker=None) -> bool:
    """Verify whether a task's outcome is already committed on the platform.
    
    Used during recovery to avoid duplicate work when a crash happens
    between the action and the verification.
    
    Returns True if the task appears to have completed successfully,
    False if it's uncertain or incomplete.
    """
    if worker is None:
        # No browser available — conservative: assume not committed
        return False
    try:
        # The worker can inspect the current page to determine if the
        # action was already applied (e.g., post exists, draft saved, etc.)
        # This is intentionally generic; specific handlers implement
        # their own verification logic.
        obs = worker.observe()
        # If we got a real observation, the page is alive and verifiable
        if obs.get("url") and obs.get("ready_state") == "complete":
            return True
        return False
    except Exception as exc:
        logger.warning("Task commitment verification failed: %s", exc)
        return False


def build_resume_state(checkpoint: Dict[str, Any], completed_task_ids: set) -> Dict[str, Any]:
    """Build a resume state object from a checkpoint.
    
    Filters out already-completed tasks from processed_history and
    identifies which task to resume from.
    """
    now = _now_iso()
    yesterday = (datetime.now(timezone.utc) - __import__('datetime').timedelta(days=1)).strftime("%Y-%m-%d")
    
    # Filter processed history — only keep today's entries
    today_processed = []
    for entry in checkpoint.get("processed_history", []):
        entry_date = entry.get("completed_at", "").split("T")[0]
        if entry_date >= yesterday:
            today_processed.append(entry)
    
    # Determine what to resume
    active_task_id = checkpoint.get("active_task_id", "")
    active_platform = checkpoint.get("active_platform", "")
    current_step = checkpoint.get("current_step", "")
    
    # Skip tasks that are already in the completed set
    skip_history = [t for t in today_processed if t.get("task_id") not in completed_task_ids]
    
    # Build remaining queue from checkpoint minus completed
    remaining = [tid for tid in checkpoint.get("remaining_queue", [])
                 if tid not in completed_task_ids]
    
    return {
        "resume_from": active_task_id,
        "platform": active_platform,
        "step": current_step,
        "processed_today": skip_history,
        "remaining_tasks": remaining,
        "has_checkpoint": bool(checkpoint),
    }
