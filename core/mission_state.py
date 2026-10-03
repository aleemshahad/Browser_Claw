"""Durable step flags and artifact paths, so a cycle can resume instead of restart.

The amnesia this prevents is concrete and was observed live: the worker pasted an
image-generation prompt into Gemini, Gemini rendered the picture, the worker's
render wait expired before the bytes were collected, and the *next* cycle had no
record that any of that had happened. So it pasted a second prompt, generated a
second image, and the operator stopped a loop that had produced two images and
saved neither.

Nothing in the task ledger could prevent that, because the ledger tracks *tasks*
(`publish-facebook`) and not *steps within a task*. A task being OPEN says only
that the post did not complete; it cannot say "the artwork already exists at this
path", which is the fact that stops the duplicate work.

So state is recorded on two axes:

  * step flags   - `step_2_image_generated`, and so on: coarse, ordered, boolean
  * artifacts    - `downloaded_image_path`: where the output of a completed step
                   actually landed

The contract is that a step is only marked done when its artifact is verifiable.
`mark_image_ready()` is the one non-obvious method: it refuses to mark a flag
for a path that is not a real file, so a crash between "wrote the bytes" and
"recorded the path" cannot leave the tracker claiming work that is not there.

Scoped by `mission_id` so a new day's mission starts with a clean slate instead
of inheriting yesterday's completed steps.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

STATE_FILENAME = "mission_state.json"

# The steps the shared cycle actually has. Kept as constants so a typo in a flag
# name is an AttributeError at import time rather than a silently ignored key.
STEP_PROMPT_READY = "step_1_prompt_ready"
STEP_IMAGE_GENERATED = "step_2_image_generated"
STEP_IMAGE_SAVED = "step_3_image_saved"

KNOWN_STEPS = (STEP_PROMPT_READY, STEP_IMAGE_GENERATED, STEP_IMAGE_SAVED)

ARTIFACT_IMAGE_PATH = "downloaded_image_path"
ARTIFACT_IMAGE_SOURCE = "image_source"
ARTIFACT_IMAGE_BYTES = "image_bytes"
ARTIFACT_CAPTION = "caption"


def default_state_path(base: Path) -> Path:
    return Path(base) / "results" / STATE_FILENAME


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write via temp file + replace, so a crash cannot leave a half-written file.

    Copied in shape from core/checkpoint.py rather than imported: this file is
    read by the cycle before anything else has been imported, and it must not
    depend on the checkpoint machinery it is meant to be a safety net for.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd, tmp = tempfile.mkstemp(suffix=".tmp", prefix=".mission_",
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
        # A read-only or odd filesystem still gets a usable file, just without
        # the crash-atomicity guarantee.
        path.write_text(json.dumps(payload, indent=2, default=str),
                        encoding="utf-8")


class MissionState:
    """Step flags and artifacts for one mission, persisted to JSON."""

    def __init__(self, path: Path, mission_id: str = "daily-social-cycle"):
        self.path = Path(path)
        self.mission_id = str(mission_id or "daily-social-cycle")
        self._data: Dict[str, Any] = {}
        self.load()

    # ------------------------------------------------------------------ load

    def load(self) -> Dict[str, Any]:
        """Read state, discarding it if it belongs to a different mission.

        A corrupt or foreign file is not an error worth raising: the safe
        response to "I cannot trust this tracker" is a fresh one, never a crash
        inside the cycle that was trying to make progress.
        """
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            self._data = self._blank()
            return dict(self._data)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                "Mission state at %s is unreadable (%s); starting a fresh one",
                self.path, exc.__class__.__name__,
            )
            self._data = self._blank()
            return dict(self._data)

        if not isinstance(raw, dict) or raw.get("mission_id") != self.mission_id:
            if isinstance(raw, dict) and raw.get("mission_id"):
                logger.info(
                    "Mission state belongs to %r, not %r; starting clean",
                    raw.get("mission_id"), self.mission_id,
                )
            self._data = self._blank()
            return dict(self._data)

        steps = raw.get("steps")
        artifacts = raw.get("artifacts")
        self._data = {
            "mission_id": self.mission_id,
            "steps": {k: bool(v) for k, v in steps.items()} if isinstance(steps, dict) else {},
            "artifacts": dict(artifacts) if isinstance(artifacts, dict) else {},
            "updated_at": raw.get("updated_at") or _now_iso(),
            "notes": str(raw.get("notes") or ""),
        }
        return dict(self._data)

    def _blank(self) -> Dict[str, Any]:
        return {
            "mission_id": self.mission_id,
            "steps": {},
            "artifacts": {},
            "updated_at": _now_iso(),
            "notes": "",
        }

    # ------------------------------------------------------------------ save

    def save(self) -> None:
        self._data["updated_at"] = _now_iso()
        _atomic_write_json(self.path, self._data)

    # ----------------------------------------------------------- step flags

    def is_done(self, step: str) -> bool:
        return bool(self._data["steps"].get(str(step), False))

    def completed_steps(self) -> List[str]:
        return [s for s in KNOWN_STEPS if self.is_done(s)]

    def mark_done(self, step: str, notes: str = "") -> None:
        """Flag a step complete and persist immediately.

        Saving on every flag matters more than it looks: the whole point is to
        survive a process that dies mid-cycle, and a flag only in memory is
        amnesia with extra steps.
        """
        step = str(step)
        if step not in KNOWN_STEPS:
            raise ValueError(
                f"Unknown step {step!r}; known steps are {list(KNOWN_STEPS)}"
            )
        self._data["steps"][step] = True
        if notes:
            self._data["notes"] = str(notes)[:500]
        self.save()
        logger.info("Mission state: %s marked done", step)

    def mark_pending(self, step: str) -> None:
        """Clear a flag. Used when a recorded artifact turns out to be gone."""
        self._data["steps"][str(step)] = False
        self.save()

    # ------------------------------------------------------------ artifacts

    def set_artifact(self, key: str, value: Any) -> None:
        self._data["artifacts"][str(key)] = value
        self.save()

    def get_artifact(self, key: str, default: Any = "") -> Any:
        return self._data["artifacts"].get(str(key), default)

    # --------------------------------------------------------- image gating

    def mark_image_ready(self, path: str, source: str = "", nbytes: int = 0,
                         ) -> bool:
        """Record a banner artifact, and refuse to claim one that is not real.

        The existence check is the entire point. Marking `image_generated` for a
        path that was never written is how a tracker talks the cycle into
        skipping generation forever and attaching nothing: a flag is only
        allowed to be set from evidence that the file is there.
        """
        resolved = Path(str(path)).expanduser()
        try:
            resolved = resolved.resolve()
        except OSError:
            pass
        if not resolved.is_file():
            logger.warning(
                "Refusing to record image artifact %s: the file does not exist, "
                "so the step is NOT marked done", resolved,
            )
            return False
        try:
            size = int(nbytes) or resolved.stat().st_size
        except OSError as exc:
            logger.warning("Cannot stat %s (%s); not recording the artifact",
                           resolved, exc.__class__.__name__)
            return False
        if size <= 0:
            logger.warning("Refusing to record image artifact %s: it is empty",
                           resolved)
            return False

        self.set_artifact(ARTIFACT_IMAGE_PATH, str(resolved))
        self.set_artifact(ARTIFACT_IMAGE_SOURCE, str(source or "unknown"))
        self.set_artifact(ARTIFACT_IMAGE_BYTES, size)
        self.mark_done(STEP_IMAGE_GENERATED)
        self.mark_done(STEP_IMAGE_SAVED)
        return True

    def recoverable_image_path(self) -> str:
        """A previously saved banner that is still on disk, else "".

        Deliberately re-checks the filesystem. A flag is a claim; a file is
        evidence, and the two disagree whenever something cleaned up `data/`
        between cycles.
        """
        if not self.is_done(STEP_IMAGE_GENERATED):
            return ""
        recorded = str(self.get_artifact(ARTIFACT_IMAGE_PATH, "") or "")
        if not recorded:
            return ""
        candidate = Path(recorded)
        if candidate.is_file() and candidate.stat().st_size > 0:
            return recorded
        logger.info(
            "Mission state claims a saved banner at %s but it is gone; "
            "clearing the flag so the step runs again", recorded,
        )
        self.mark_pending(STEP_IMAGE_GENERATED)
        self.mark_pending(STEP_IMAGE_SAVED)
        return ""

    def reset(self) -> None:
        """Forget everything for this mission. Used on a new mission id."""
        self._data = self._blank()
        self.save()

    # ------------------------------------------------------------ inspection

    def snapshot(self) -> Dict[str, Any]:
        return {
            "mission_id": self._data["mission_id"],
            "steps": dict(self._data["steps"]),
            "artifacts": dict(self._data["artifacts"]),
            "updated_at": self._data["updated_at"],
        }
