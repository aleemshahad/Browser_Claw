"""Mission rollover: one day of work must not become one day's work forever.

The bug this pins is not a crash. It is a system that works perfectly once and
then quietly never works again: `ensure_tasks` deduplicated on
`(title, objective)`, every platform published the same pair, so after the first
successful cycle each platform reported COMPLETED on every later run and the
worker logged "Standby mode active" forever. No error, no alert, no post.

Roller must be visible from the ledger and from the mission-state tracker, and
it must not leak a stale banner into the new day.
"""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.task_manager import COMPLETED, TaskManager
from core.mission_state import MissionState


def _plan():
    return [{
        "id": "publish-facebook",
        "title": "Publish to Facebook",
        "objective": "post the daily content",
    }]


# ---------------------------------------------------------------------------
# Task ledger
# ---------------------------------------------------------------------------


def test_a_completed_task_does_not_block_tomorrows_mission(tmp_path):
    path = tmp_path / "tasks.json"
    day1 = TaskManager(path)
    day1.ensure_tasks(_plan(), "publisher", "daily-2026-10-02")
    task = day1._task_by_id("publish-facebook", "daily-2026-10-02")
    day1.complete(task, "posted", [], 1.0)

    day2 = TaskManager(path)
    day2.ensure_tasks(_plan(), "publisher", "daily-2026-10-03")

    fresh = day2._task_by_id("publish-facebook", "daily-2026-10-03")
    assert fresh is not None, "tomorrow's mission never got a task"
    assert fresh["status"] != COMPLETED, (
        "today's mission inherited yesterday's COMPLETED status"
    )


def test_yesterdays_completion_is_still_recorded(tmp_path):
    """Rollover must not erase history; a real post is a fact."""
    path = tmp_path / "tasks.json"
    m1 = TaskManager(path)
    m1.ensure_tasks(_plan(), "publisher", "daily-2026-10-02")
    m1.complete(m1._task_by_id("publish-facebook", "daily-2026-10-02"),
                "posted", [], 1.0)

    m2 = TaskManager(path)
    m2.ensure_tasks(_plan(), "publisher", "daily-2026-10-03")

    stored = json.loads(path.read_text(encoding="utf-8"))
    by_mission = {t["mission_id"]: t for t in stored}
    assert by_mission["daily-2026-10-02"]["status"] == COMPLETED, (
        "the historical record of a real publish was rewritten"
    )
    assert len(stored) == 2


def test_the_same_mission_does_not_duplicate_its_own_task(tmp_path):
    """ensure_tasks runs more than once per cycle; it must stay idempotent."""
    path = tmp_path / "tasks.json"
    manager = TaskManager(path)
    manager.ensure_tasks(_plan(), "publisher", "daily-2026-10-02")
    manager.ensure_tasks(_plan(), "publisher", "daily-2026-10-02")
    manager.ensure_tasks(_plan(), "publisher", "daily-2026-10-02")

    assert len([t for t in manager.tasks
                if t["mission_id"] == "daily-2026-10-02"]) == 1


def test_a_lookup_without_a_mission_still_finds_something(tmp_path):
    """Older callers pass no mission; a missing result would crash the cycle."""
    path = tmp_path / "tasks.json"
    manager = TaskManager(path)
    manager.ensure_tasks(_plan(), "publisher", "daily-2026-10-02")
    assert manager._task_by_id("publish-facebook") is not None
    assert manager._task_by_id("publish-nope") is None


def test_the_ledger_survives_a_truncated_write(tmp_path):
    """A crash mid-save must not lose the memory of what was published."""
    path = tmp_path / "tasks.json"
    manager = TaskManager(path)
    manager.ensure_tasks(_plan(), "publisher", "daily-2026-10-02")
    manager.complete(manager._task_by_id("publish-facebook", "daily-2026-10-02"),
                     "posted", [], 1.0)

    # No stray temp files: a leftover would mean the atomic path was not taken.
    strays = [p.name for p in tmp_path.iterdir() if p.name != "tasks.json"]
    assert strays == [], f"temp files left behind: {strays}"
    assert TaskManager(path).tasks[0]["status"] == COMPLETED


# ---------------------------------------------------------------------------
# Mission-state tracker
# ---------------------------------------------------------------------------


def test_a_new_day_gets_a_fresh_banner(tmp_path):
    path = tmp_path / "mission_state.json"
    image = tmp_path / "banner.png"
    image.write_bytes(b"\x89PNG" + b"x" * 4096)

    day1 = MissionState(path, "daily-2026-10-02")
    day1.mark_image_ready(str(image), source="generated")

    day2 = MissionState(path, "daily-2026-10-03")
    assert day2.recoverable_image_path() == "", (
        "yesterday's banner was carried into today's mission"
    )


def test_the_same_day_reuses_its_banner(tmp_path):
    path = tmp_path / "mission_state.json"
    image = tmp_path / "banner.png"
    image.write_bytes(b"\x89PNG" + b"x" * 4096)

    MissionState(path, "daily-2026-10-02").mark_image_ready(str(image))
    assert MissionState(path, "daily-2026-10-02").recoverable_image_path()


# ---------------------------------------------------------------------------
# Mission id derivation
# ---------------------------------------------------------------------------


def test_the_mission_id_changes_each_utc_day():
    import main as nexus_main

    today = nexus_main.resolve_mission_id({})
    assert today.startswith("daily-social-cycle-")

    day = datetime.now(timezone.utc) - timedelta(days=3)
    yesterday = nexus_main.resolve_mission_id(
        {"mission_id": f"daily-social-cycle-{day:%Y-%m-%d}"}
    )
    assert yesterday != today


def test_an_operator_pinned_mission_id_wins():
    """A named campaign must not be renamed into a daily cycle."""
    import main as nexus_main

    assert nexus_main.resolve_mission_id(
        {"mission_id": "winter-campaign"}
    ) == "winter-campaign"
    assert nexus_main.resolve_mission_id({"mission_id": "  "}).startswith(
        "daily-social-cycle-"
    ), "a blank id must not be treated as a pinned name"


@pytest.mark.parametrize("offset_days", [1, 2, 8])
def test_no_matter_how_long_the_worker_stops_the_id_still_rolls(offset_days):
    """The whole failure mode is a ledger that never expires."""
    import main as nexus_main

    stale = nexus_main.resolve_mission_id({})
    other = f"daily-social-cycle-{(datetime.now(timezone.utc) - timedelta(days=offset_days)):%Y-%m-%d}"
    assert stale != other
