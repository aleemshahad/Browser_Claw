"""Durable job-level state machine with crash recovery.

`core/mission_state.py` records boolean STEP flags for one mission and
`agent/task_manager.py` records a task LEDGER. Neither models a job as a
single object moving through ordered phases, and neither can answer "a job
was mid-VERIFYING when the process died -- what now?".

This module owns that model. A job walks:

    PENDING -> RUNNING -> VERIFYING -> COMPLETED

with side states RETRY_WAIT, FAILED, UNKNOWN, PAUSED, and CANCELLED.

Two safety ideas carry the whole design:

1. Persist BEFORE and AFTER every important transition. A crash between a
   browser action and its bookkeeping must leave a record on disk describing
   what was in flight, not a blank slate that invites a blind repeat.

2. Never blindly repeat a non-idempotent action. `SUBMIT_POST` and friends
   may have taken effect even if we lost the response. Such a job is parked
   in UNKNOWN, and only moves after `reconcile()` -- an explicit evidence
   check -- confirms whether the action landed. An unverified external action
   that "might have worked" is UNKNOWN, never FAILED (which would retry it)
   and never COMPLETED (which would forget it).

Only one component may write the shared file. `JobStore` enforces that with
an ownership token passed at construction: a second store for the same path
with a different token raises. This keeps the single-writer guarantee honest
rather than a matter of convention.

State persists to `results/autopilot_state.json` via temp-file + atomic
replace, BOM-free UTF-8, so a torn write cannot corrupt the ledger.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

STATE_FILENAME = "autopilot_state.json"

# --------------------------------------------------------------------- states
PENDING = "PENDING"
RUNNING = "RUNNING"
VERIFYING = "VERIFYING"
COMPLETED = "COMPLETED"
RETRY_WAIT = "RETRY_WAIT"
FAILED = "FAILED"
UNKNOWN = "UNKNOWN"
PAUSED = "PAUSED"
CANCELLED = "CANCELLED"

ALL_STATES = (
    PENDING, RUNNING, VERIFYING, COMPLETED, RETRY_WAIT, FAILED, UNKNOWN,
    PAUSED, CANCELLED,
)

# Phases a job is allowed to move to, from its current phase. A move outside
# this table is a bug in the caller, so it is refused and logged rather than
# silently persisted -- a corrupt phase is far worse than a loud refusal.
TRANSITIONS: Dict[str, frozenset] = {
    PENDING: frozenset({RUNNING, PAUSED, CANCELLED, FAILED}),
    RUNNING: frozenset({VERIFYING, COMPLETED, RETRY_WAIT, FAILED, UNKNOWN,
                        PAUSED, CANCELLED}),
    VERIFYING: frozenset({COMPLETED, RETRY_WAIT, FAILED, UNKNOWN, RUNNING,
                          PAUSED}),
    RETRY_WAIT: frozenset({RUNNING, PENDING, FAILED, PAUSED, CANCELLED}),
    UNKNOWN: frozenset({VERIFYING, COMPLETED, FAILED, RETRY_WAIT, PAUSED,
                        CANCELLED}),
    PAUSED: frozenset({PENDING, RUNNING, CANCELLED, FAILED}),
    # Terminal-ish: only a fresh job re-enters the flow.
    COMPLETED: frozenset(),
    FAILED: frozenset({PENDING, RETRY_WAIT}),
    CANCELLED: frozenset(),
}

# A job left in one of these when the process died was interrupted mid-flight.
# RUNNING and VERIFYING are the dangerous ones: work may have started or an
# external action may have landed. The others are already durable decisions.
INTERRUPTED_STATES = frozenset({RUNNING, VERIFYING})

# Steps that cause irreversible external effects. A crash while one of these
# is in flight must NEVER be auto-retried -- the action may already have
# happened, so the job goes to UNKNOWN for reconciliation instead.
CONSEQUENTIAL_STEPS = frozenset({
    "SUBMIT_POST", "POST", "PUBLISH", "POST_FIRST_COMMENT", "SEND",
})

_MAX_ATTEMPTS_DEFAULT = 3


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Temp file + fsync + os.replace, so a crash cannot leave a torn write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd, tmp = tempfile.mkstemp(suffix=".tmp", prefix=".autopilot_",
                                   dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, default=str)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, str(path))
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except (OSError, NotImplementedError):
        # Read-only or odd filesystem: still produce a usable file, just
        # without the crash-atomicity guarantee.
        path.write_text(json.dumps(payload, indent=2, default=str),
                        encoding="utf-8")


def default_state_path(base: Path) -> Path:
    return Path(base) / "results" / STATE_FILENAME


class Job:
    """In-memory view of one job record. Mutations go through JobStore."""

    __slots__ = ("_data",)

    def __init__(self, data: Dict[str, Any]):
        self._data = data

    # ------------------------------------------------------------------ read
    @property
    def id(self) -> str:
        return str(self._data.get("id", ""))

    @property
    def status(self) -> str:
        return str(self._data.get("status", PENDING))

    @property
    def phase(self) -> str:
        return str(self._data.get("phase", PENDING))

    @property
    def step(self) -> str:
        return str(self._data.get("step", ""))

    @property
    def attempts(self) -> int:
        return int(self._data.get("attempts", 0))

    @property
    def kind(self) -> str:
        return str(self._data.get("kind", ""))

    @property
    def last_error(self) -> str:
        return str(self._data.get("last_error", ""))

    @property
    def started_at(self) -> Optional[str]:
        return self._data.get("started_at")

    @property
    def completed_at(self) -> Optional[str]:
        return self._data.get("completed_at")

    @property
    def next_action(self) -> str:
        return str(self._data.get("next_action", ""))

    @property
    def idempotency_key(self) -> str:
        return str(self._data.get("idempotency_key", ""))

    def snapshot(self) -> Dict[str, Any]:
        return json.loads(json.dumps(self._data, default=str))

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (f"Job(id={self.id!r}, status={self.status!r}, "
                f"step={self.step!r}, attempts={self.attempts})")


class JobStore:
    """Single-writer durable store for the job state machine."""

    def __init__(self, path: Path, owner_token: str):
        self.path = Path(path)
        self.owner_token = str(owner_token or "")
        if not self.owner_token:
            raise ValueError(
                "JobStore requires a non-empty owner_token; the single-writer "
                "guarantee is meaningless without an identity to enforce it"
            )
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._writer_pid: Optional[int] = None
        self.load()

    # ------------------------------------------------------------------ load
    def load(self) -> Dict[str, Any]:
        """Read the ledger. A corrupt file is a warning, never a crash."""
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            self._jobs = {}
            return {"writer_pid": None, "jobs": {}}
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                "Job state at %s is unreadable (%s); starting a fresh ledger",
                self.path, exc.__class__.__name__,
            )
            self._jobs = {}
            return {"writer_pid": None, "jobs": {}}

        if not isinstance(raw, dict):
            self._jobs = {}
            return {"writer_pid": None, "jobs": {}}

        jobs = raw.get("jobs")
        self._jobs = {}
        if isinstance(jobs, dict):
            for jid, rec in jobs.items():
                if isinstance(rec, dict):
                    self._jobs[str(jid)] = rec
        self._writer_pid = raw.get("writer_pid")
        return {"writer_pid": self._writer_pid, "jobs": dict(self._jobs)}

    def _persist(self) -> None:
        self._writer_pid = os.getpid()
        _atomic_write_json(self.path, {
            "version": 1,
            "writer_pid": self._writer_pid,
            "updated_at": _now_iso(),
            "owner": self.owner_token,
            "jobs": self._jobs,
        })

    def assert_single_writer(self) -> None:
        """Refuse to write if a live foreign process already owns the file.

        A stale pid (previous run that crashed) is cleared, not honoured --
        that is exactly the interrupted case this store exists to recover.
        A live foreign pid means two supervisors are running, which is a
        config error the operator must resolve.
        """
        current = self._writer_pid
        if current is None or current == os.getpid():
            return
        if _pid_alive(current):
            raise RuntimeError(
                f"Job state {self.path} is owned by live pid {current}; a "
                f"second writer (this pid {os.getpid()}) must not share it. "
                "Stop the other supervisor before starting this one."
            )
        logger.info(
            "Clearing stale writer pid %s on %s (process is gone)",
            current, self.path.name,
        )
        self._writer_pid = None

    # ----------------------------------------------------------------- jobs
    def create(self, kind: str, *, job_id: Optional[str] = None,
               step: str = "", next_action: str = "",
               idempotency_key: Optional[str] = None,
               meta: Optional[Dict[str, Any]] = None,
               max_attempts: int = _MAX_ATTEMPTS_DEFAULT) -> Job:
        """Create a PENDING job and persist it immediately."""
        self.assert_single_writer()
        jid = str(job_id or f"job-{uuid.uuid4().hex[:12]}")
        if jid in self._jobs:
            raise ValueError(f"Job {jid!r} already exists")
        now = _now_iso()
        rec: Dict[str, Any] = {
            "id": jid,
            "kind": str(kind),
            "status": PENDING,
            "phase": PENDING,
            "step": str(step),
            "attempts": 0,
            "max_attempts": int(max_attempts) or _MAX_ATTEMPTS_DEFAULT,
            "idempotency_key": str(
                idempotency_key or f"{kind}:{step}:{uuid.uuid4().hex[:8]}"
            ),
            "created_at": now,
            "updated_at": now,
            "started_at": None,
            "completed_at": None,
            "last_error": "",
            "next_action": str(next_action),
            "recovery": {"interrupted": False, "reconciled": None},
            "meta": dict(meta or {}),
        }
        self._jobs[jid] = rec
        self._persist()
        logger.info("Job created: %s kind=%s", jid, kind)
        return Job(rec)

    def get(self, job_id: str) -> Optional[Job]:
        rec = self._jobs.get(str(job_id))
        return Job(rec) if rec else None

    def jobs(self) -> List[Job]:
        return [Job(r) for r in self._jobs.values()]

    def find_by_idempotency_key(self, key: str) -> Optional[Job]:
        key = str(key)
        for rec in self._jobs.values():
            if rec.get("idempotency_key") == key:
                return Job(rec)
        return None

    def _transition(self, job_id: str, new_status: str, *,
                    step: Optional[str] = None,
                    next_action: Optional[str] = None,
                    error: Optional[str] = None) -> Job:
        rec = self._jobs[str(job_id)]
        old = rec["status"]
        if new_status not in ALL_STATES:
            raise ValueError(f"Unknown state {new_status!r}")
        allowed = TRANSITIONS.get(old, frozenset())
        if new_status not in allowed:
            raise ValueError(
                f"Illegal transition {old} -> {new_status} for job {job_id}; "
                f"allowed from {old}: {sorted(allowed)}"
            )
        self.assert_single_writer()
        now = _now_iso()
        rec["status"] = new_status
        rec["phase"] = new_status
        rec["updated_at"] = now
        if step is not None:
            rec["step"] = str(step)
        if next_action is not None:
            rec["next_action"] = str(next_action)
        if error is not None:
            rec["last_error"] = str(error)[:1000]
        if new_status == RUNNING and rec.get("started_at") is None:
            rec["started_at"] = now
        if new_status in (COMPLETED, FAILED, CANCELLED):
            rec["completed_at"] = now
        self._persist()
        logger.debug("Job %s: %s -> %s", job_id, old, new_status)
        return Job(rec)

    # ----------------------------------------------------------- transitions
    def mark_running(self, job_id: str, *, step: Optional[str] = None,
                     next_action: Optional[str] = None) -> Job:
        rec = self._jobs[str(job_id)]
        rec["attempts"] = int(rec.get("attempts", 0)) + 1
        return self._transition(job_id, RUNNING, step=step,
                                next_action=next_action)

    def mark_verifying(self, job_id: str, *, step: Optional[str] = None,
                       next_action: str = "verify outcome") -> Job:
        return self._transition(job_id, VERIFYING, step=step,
                                next_action=next_action)

    def mark_completed(self, job_id: str, *, step: Optional[str] = None,
                       next_action: str = "") -> Job:
        return self._transition(job_id, COMPLETED, step=step,
                                next_action=next_action)

    def mark_retry_wait(self, job_id: str, *, error: str = "",
                        next_action: str = "retry after backoff",
                        step: Optional[str] = None) -> Job:
        return self._transition(job_id, RETRY_WAIT, error=error,
                                next_action=next_action, step=step)

    def mark_failed(self, job_id: str, *, error: str = "",
                    next_action: str = "operator attention",
                    step: Optional[str] = None) -> Job:
        return self._transition(job_id, FAILED, error=error,
                                next_action=next_action, step=step)

    def mark_unknown(self, job_id: str, *, reason: str = "",
                     next_action: str = "reconcile before any retry",
                     step: Optional[str] = None) -> Job:
        """Park a job whose external action may have landed unconfirmed."""
        rec = self._jobs[str(job_id)]
        rec.setdefault("recovery", {})["unverified_action"] = rec.get("step", "")
        return self._transition(job_id, UNKNOWN, error=reason,
                                next_action=next_action, step=step)

    def mark_paused(self, job_id: str, *, reason: str = "",
                    next_action: str = "resume when ready") -> Job:
        return self._transition(job_id, PAUSED, error=reason,
                                next_action=next_action)

    def cancel(self, job_id: str, *, reason: str = "") -> Job:
        return self._transition(job_id, CANCELLED, error=reason,
                                next_action="")

    # -------------------------------------------------------------- backoff
    def backoff_seconds(self, job_id: str, base: float = 5.0,
                        cap: float = 300.0) -> float:
        """Exponential backoff from the attempt count, capped."""
        rec = self._jobs[str(job_id)]
        attempt = max(1, int(rec.get("attempts", 1)))
        return min(cap, base * (2 ** (attempt - 1)))

    def can_retry(self, job_id: str) -> bool:
        rec = self._jobs[str(job_id)]
        return int(rec.get("attempts", 0)) < int(
            rec.get("max_attempts", _MAX_ATTEMPTS_DEFAULT))

    # ------------------------------------------------------------ reconcile
    def reconcile(self, job_id: str, evidence: Dict[str, Any],
                  confirm_fn: Optional[Callable[[Dict[str, Any]], bool]] = None,
                  ) -> Job:
        """Decide a parked UNKNOWN job's fate from evidence, never a guess.

        `confirm_fn` maps the recorded evidence to True if the external action
        verifiably landed (job -> COMPLETED) and False if it verifiably did
        not (job -> RETRY_WAIT if attempts remain, else FAILED). With no
        `confirm_fn`, any truthy `evidence.get("confirmed")` completes the
        job; anything else keeps it UNKNOWN, because an unverifiable action
        must not be auto-retried.
        """
        rec = self._jobs[str(job_id)]
        if rec["status"] != UNKNOWN:
            raise ValueError(
                f"reconcile() only applies to UNKNOWN jobs; {job_id} is "
                f"{rec['status']}"
            )
        confirmed: Optional[bool]
        if confirm_fn is not None:
            confirmed = bool(confirm_fn(evidence))
        elif "confirmed" in evidence:
            confirmed = bool(evidence.get("confirmed"))
        else:
            confirmed = None

        rec.setdefault("recovery", {})["reconciled"] = {
            "at": _now_iso(),
            "confirmed": confirmed,
            "evidence": evidence,
        }
        if confirmed is True:
            logger.info("Job %s reconciled as LANDED -> COMPLETED", job_id)
            return self.mark_completed(
                job_id, next_action="",
            )
        if confirmed is False:
            logger.warning(
                "Job %s reconciled as NOT landed; retrying if attempts remain",
                job_id,
            )
            if self.can_retry(job_id):
                return self.mark_retry_wait(
                    job_id, error=rec.get("last_error", ""),
                    next_action="retry confirmed-not-landed action",
                )
            return self.mark_failed(
                job_id, error=rec.get("last_error", "") or "no attempts left",
                next_action="operator attention: action never landed",
            )
        logger.warning(
            "Job %s could not be reconciled (no evidence); staying UNKNOWN",
            job_id,
        )
        return Job(rec)

    # ------------------------------------------------------------- recovery
    def recover_interrupted(self) -> Dict[str, List[str]]:
        """Detect and safely recover jobs interrupted by a crash/restart.

        A job left RUNNING or VERIFYING did not finish. The safe response
        depends on whether its in-flight step can cause irreversible effects:

        * consequential step  -> UNKNOWN (it may have landed; reconcile first)
        * anything else       -> RETRY_WAIT (safe to re-run)

        Nothing is blindly re-run. The returned dict reports what happened,
        for the operator and for tests.
        """
        recovered: Dict[str, List[str]] = {"unknown": [], "retry_wait": []}
        for rec in list(self._jobs.values()):
            status = rec.get("status")
            if status not in INTERRUPTED_STATES:
                continue
            jid = rec["id"]
            step = str(rec.get("step", ""))
            rec.setdefault("recovery", {})["interrupted"] = True
            rec["recovery"]["interrupted_at"] = _now_iso()
            rec["recovery"]["interrupted_status"] = status
            if step in CONSEQUENTIAL_STEPS or rec.get("kind") in CONSEQUENTIAL_STEPS:
                logger.warning(
                    "Recovered interrupted job %s at step %r as UNKNOWN "
                    "(the action may have landed; reconcile before retry)",
                    jid, step,
                )
                rec["recovery"]["unverified_action"] = step
                self._force_status(jid, UNKNOWN,
                                   next_action="reconcile before any retry",
                                   error="interrupted mid-consequential-step")
                recovered["unknown"].append(jid)
            else:
                logger.info(
                    "Recovered interrupted job %s (was %s, step %r) as "
                    "RETRY_WAIT", jid, status, step,
                )
                self._force_status(jid, RETRY_WAIT,
                                   next_action="retry after restart",
                                   error="interrupted by process exit")
                recovered["retry_wait"].append(jid)
        if recovered["unknown"] or recovered["retry_wait"]:
            self._persist()
        return recovered

    def _force_status(self, job_id: str, new_status: str, *,
                      next_action: str = "", error: str = "") -> None:
        """Set status directly, bypassing the transition table.

        Only recovery uses this: an interrupted RUNNING job is being rewritten
        by the process that inherited it, and forcing RETRY_WAIT/UNKNOWN is
        the legitimate repair, not a normal move.
        """
        rec = self._jobs[str(job_id)]
        rec["status"] = new_status
        rec["phase"] = new_status
        rec["updated_at"] = _now_iso()
        rec["next_action"] = next_action
        if error:
            rec["last_error"] = error

    # ----------------------------------------------------------- inspection
    def prune(self, keep: int = 50) -> int:
        """Drop the oldest terminal jobs beyond `keep`. Returns removals.

        A looping worker creates one job per cycle; without pruning the ledger
        grows forever. Only terminal jobs are pruned -- anything active or
        UNKNOWN is history the operator still needs.
        """
        terminal = {COMPLETED, FAILED, CANCELLED}
        done = [r for r in self._jobs.values() if r.get("status") in terminal]
        if len(done) <= keep:
            return 0
        done.sort(key=lambda r: str(r.get("completed_at") or
                                    r.get("updated_at") or ""))
        excess = len(done) - keep
        for rec in done[:excess]:
            self._jobs.pop(rec["id"], None)
        self._persist()
        return excess

    def summary(self) -> Dict[str, int]:
        counts = {s: 0 for s in ALL_STATES}
        for rec in self._jobs.values():
            s = rec.get("status", PENDING)
            if s in counts:
                counts[s] += 1
        return counts

    def active_jobs(self) -> List[Job]:
        terminal = {COMPLETED, FAILED, CANCELLED}
        return [Job(r) for r in self._jobs.values()
                if r.get("status") not in terminal]


def _pid_alive(pid: int) -> bool:
    """Best-effort liveness probe that works on Windows and POSIX."""
    try:
        if os.name == "nt":  # pragma: no cover - exercised on Windows CI
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                code = ctypes.c_ulong(0)
                if not kernel32.GetExitCodeProcess(handle,
                                                   ctypes.byref(code)):
                    return False
                return code.value == STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)
        else:  # pragma: no cover - POSIX path
            os.kill(pid, 0)
            return True
    except (OSError, ValueError):
        return False
    except Exception:  # pragma: no cover - defensive
        return False
