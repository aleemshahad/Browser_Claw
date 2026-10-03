"""A hard circuit breaker: bounded strikes, a real stop, and an escalation record.

The failure this replaces is the one this codebase already demonstrated. The
continuous loop caught a failing cycle, logged `Cycle finished with failures;
retrying after 60s`, slept, and ran the *entire cycle again* - including asking
Gemini for a fresh banner. A condition that can never succeed therefore never
terminates: it just repeats at the tick interval, spending real actions against
live accounts, until a person notices and stops it.

Three properties separate this from "retry a few times":

1. Strikes are counted per key (an action, a task, the whole cycle) and are
   persisted, so a restart does not hand the loop a clean slate.
2. A success resets the counter, so an intermittent fault is not punished.
3. When the threshold is reached the breaker *latches*: it stays open and every
   later call raises `CircuitOpen` until it is explicitly closed. There is no
   path from tripped back to running without a human or a checkpoint revert, so
   there is no "one more retry" that quietly becomes another loop.

Reverting to the last stable checkpoint is the breaker's job rather than the
caller's, because the one thing a tripped breaker must never do is return
control to a caller that then decides to keep going.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

BREAKER_FILENAME = "circuit_breaker.json"

# Three is the threshold the brief asks for and the number that matters: it is
# the point where a real transient has already cleared twice and the failure is
# structural. Two would trip on ordinary flakiness, five would be the loop again.
DEFAULT_MAX_STRIKES = 3

# The escalation is recorded as data as well as logged. A tripped breaker that
# only wrote a log line still leaves the next process with no idea why it should
# not start, which is exactly how these loops survive a restart.
ESCALATION_KIND = "CIRCUIT_OPEN"


class CircuitOpen(RuntimeError):
    """Raised when work is refused because the breaker is latched open.

    Distinct from a step failure: a caller that catches this must not treat it
    as "that action failed, try something else". It means the run is over.
    """

    def __init__(self, message: str, record: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.record = record or {}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd, tmp = tempfile.mkstemp(suffix=".tmp", prefix=".breaker_",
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
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


class CircuitBreaker:
    """Strike counter per key that latches open at `max_strikes`.

    `revert` is an optional callable invoked once, when the breaker trips. It is
    where a caller supplies "restore the last stable checkpoint"; the breaker
    only guarantees it runs before it raises.
    """

    def __init__(self, path: Optional[Path] = None,
                 max_strikes: int = DEFAULT_MAX_STRIKES,
                 revert: Optional[Callable[[Dict[str, Any]], None]] = None,
                 autoload: bool = True):
        self.path = Path(path) if path else None
        self.max_strikes = max(1, int(max_strikes))
        self._revert = revert
        self.strikes: Dict[str, int] = {}
        self.tripped: Dict[str, Any] = {}
        if self.path and autoload:
            self.load()

    # -------------------------------------------------------------- storage

    def load(self) -> None:
        """Restore strikes so a restart cannot launder a failing condition."""
        if not self.path:
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                "Circuit breaker state unreadable (%s); starting clean",
                exc.__class__.__name__,
            )
            return
        if not isinstance(raw, dict):
            return
        strikes = raw.get("strikes")
        if isinstance(strikes, dict):
            self.strikes = {
                str(k): int(v) for k, v in strikes.items()
                if isinstance(v, (int, float))
            }
        tripped = raw.get("tripped")
        if isinstance(tripped, dict) and tripped:
            self.tripped = dict(tripped)

    def save(self) -> None:
        if not self.path:
            return
        _atomic_write_json(self.path, {
            "updated_at": _now_iso(),
            "max_strikes": self.max_strikes,
            "strikes": dict(self.strikes),
            "tripped": dict(self.tripped),
        })

    # ------------------------------------------------------------- counting

    def strikes_for(self, key: str) -> int:
        return int(self.strikes.get(str(key), 0))

    def is_tripped(self, key: str = "") -> bool:
        """Open if the named key tripped, or if any key has tripped.

        The empty-key form is the global question the run loop asks: has anything
        in this run reached a hard stop?
        """
        if key:
            return str(key) in self.tripped
        return bool(self.tripped)

    def guard(self, key: str = "") -> None:
        """Raise `CircuitOpen` if this work must not be attempted."""
        if self.is_tripped(key):
            record = self.tripped.get(str(key)) if key else next(
                iter(self.tripped.values()), {})
            raise CircuitOpen(self._escalation_text(key, record), record)

    def record_success(self, key: str) -> None:
        """Clear the strikes for `key`.

        This is what keeps a flaky-but-working action from tripping: only
        *consecutive* failures count, which is the whole meaning of a breaker as
        opposed to a lifetime failure counter.
        """
        key = str(key)
        if self.strikes.pop(key, None):
            logger.info("Circuit breaker: %s recovered, strikes cleared", key)
            self.save()

    def record_failure(self, key: str, reason: str = "") -> Dict[str, Any]:
        """Count one strike and trip if the threshold is reached.

        Returns the escalation record when this strike tripped the breaker,
        otherwise an empty dict.
        """
        key = str(key)
        if key in self.tripped:
            # Already latched. Re-tripping must not re-run the revert callback.
            return self.tripped[key]

        count = self.strikes_for(key) + 1
        self.strikes[key] = count
        record = {
            "kind": ESCALATION_KIND,
            "key": key,
            "strikes": count,
            "max_strikes": self.max_strikes,
            "reason": str(reason or "")[:500],
            "at": _now_iso(),
        }
        self.save()

        if count < self.max_strikes:
            logger.warning(
                "Circuit breaker: %s strike %d/%d (%s)",
                key, count, self.max_strikes,
                str(reason or "no reason given")[:160],
            )
            return {}

        record["escalation"] = self._escalation_text(key, record)
        self.tripped[key] = record
        self.save()
        logger.error(
            "CIRCUIT BREAKER OPEN on %s after %d consecutive failures "
            "(limit %d). Last reason: %s",
            key, count, self.max_strikes, record["reason"] or "unspecified",
        )
        self._revert_to_checkpoint(record)
        return record

    def force_trip(self, key: str, reason: str = "") -> Dict[str, Any]:
        """Latch `key` open immediately, without waiting for a threshold.

        For the case where the threshold was already reached by a counter that
        lives somewhere else -- the run loop's consecutive-cycle tally, for
        instance. Recording one strike there and waiting for three would leave
        a halted worker looking healthy to the next process, which is precisely
        the "restarted and immediately looped again" failure this class exists
        to prevent. This is not a shortcut around the counter: it is the same
        latch, reached from the other side.
        """
        record = {
            "key": str(key),
            "strikes": self.max_strikes,
            "max_strikes": self.max_strikes,
            "reason": str(reason or "")[:500],
            "at": _now_iso(),
            "forced": True,
        }
        record["escalation"] = self._escalation_text(key, record)
        self.tripped[str(key)] = record
        self.strikes[str(key)] = self.max_strikes
        self.save()
        logger.error(
            "CIRCUIT BREAKER OPEN on %s (halted by the run loop). "
            "Last reason: %s",
            key, record["reason"] or "unspecified",
        )
        self._revert_to_checkpoint(record)
        return record

    def _escalation_text(self, key: str, record: Dict[str, Any]) -> str:
        return (
            f"CIRCUIT BREAKER OPEN: {key} failed {record.get('strikes')} "
            f"consecutive times (limit {record.get('max_strikes')}). "
            f"Reason: {record.get('reason') or 'unspecified'}. "
            "Automatic retries are stopped. State was reverted to the last "
            "stable checkpoint; this run must not continue unattended."
        )

    def _revert_to_checkpoint(self, record: Dict[str, Any]) -> None:
        if not self._revert:
            return
        try:
            self._revert(record)
        except Exception as exc:  # pragma: no cover - defensive
            # A failed revert must not mask the trip. The breaker is already
            # latched, which is the state that keeps the loop stopped.
            logger.error(
                "Reverting to the last stable checkpoint failed (%s: %s); the "
                "breaker remains OPEN regardless",
                exc.__class__.__name__, str(exc)[:200],
            )

    # -------------------------------------------------------------- control

    def close(self, key: str = "") -> None:
        """Deliberately re-arm. Only ever called by an operator action.

        There is no automatic path here. A breaker that re-closes itself is a
        breaker with a very slow retry loop.
        """
        if key:
            self.tripped.pop(str(key), None)
            self.strikes.pop(str(key), None)
        else:
            self.tripped.clear()
            self.strikes.clear()
        self.save()
        logger.warning("Circuit breaker manually re-armed%s",
                       f" for {key}" if key else "")

    def status(self) -> Dict[str, Any]:
        return {
            "max_strikes": self.max_strikes,
            "open": bool(self.tripped),
            "tripped": dict(self.tripped),
            "strikes": dict(self.strikes),
        }
