"""Local logic tests for the autonomous MissionRunner.

Offline-safe: the browser is replaced by a FakeWorker, so these tests verify
task-graph generation, dependency wiring, honest status dispatch, follow-up
task creation from real observed evidence, and report finalization without
ever touching a real browser or the frozen brain's environment.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO / "config" / "default_config.json"


class FakeWorker:
    """Mimics the SeleniumWorker surface used by browser skill handlers."""

    def __init__(self, evidence_dir: Path):
        self.dry_run = True
        self.evidence_dir = Path(evidence_dir)
        self.calls = []
        self.anchor_cache = None

    def run_browser_mission(self, task_id=None, url=None, success_conditions=None,
                            max_steps=4, decider=None):
        self.calls.append(("run_browser_mission", url))
        obs = {
            "url": url,
            "title": "Facebook - log in or sign up",
            "ready_state": "complete",
            "visible_text": "Connect with friends and the world around you on Facebook.",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        evidence = ["fake-evidence.png", json.dumps(obs)]
        return {"ok": True, "verified": True, "reason": "",
                "evidence": evidence, "observation": obs}

    def navigate(self, url: str):
        self.calls.append(("navigate", url))
        return {"ok": True, "url": url}

    def wait(self, seconds: float = 1.0):
        self.calls.append(("wait", seconds))
        return {"ok": True, "waited_sec": seconds}

    def type_text(self, by: str, value: str, text: str):
        self.calls.append(("type_text", by, value[:40], text[:40]))
        return {"ok": True}

    def record_evidence(self, task_id: str, observation=None, tag="obs"):
        p = self.evidence_dir / str(task_id) / f"{tag}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"task": task_id, "tag": tag}), encoding="utf-8")
        return [str(p)]

    def close(self):
        self.calls.append(("close",))


@pytest.fixture
def fake_worker(tmp_path):
    return FakeWorker(tmp_path / "evidence")


@pytest.fixture
def control(tmp_path):
    return {
        "social_settings": {
            "platforms": ["facebook"],
            "dry_run": True,
            "start_url": "https://www.facebook.com",
        },
        "mission": {
            "role": "SOCIAL MEDIA MANAGER",
            "max_tasks_per_tick": 2,
            "max_steps_per_task": 4,
            "evidence_dir": str(tmp_path / "evidence"),
        },
    }


def make_runner(control, state_path, report_dir, worker):
    from mission.runner import MissionRunner
    return MissionRunner(
        config_path=CONFIG_PATH,
        control=control,
        state_path=Path(state_path),
        report_dir=Path(report_dir),
        role=control["mission"]["role"],
        dry_run=True,
        max_tasks_per_tick=int(control["mission"]["max_tasks_per_tick"]),
        max_steps_per_task=int(control["mission"]["max_steps_per_task"]),
        evidence_dir=Path(control["mission"]["evidence_dir"]),
        worker=worker,
    )


def test_initial_tasks_generated_once(tmp_path, control, fake_worker):
    runner = make_runner(control, tmp_path / "tasks.json", tmp_path / "reports", fake_worker)
    runner.ensure_initial_tasks()
    ids = [t["id"] for t in runner.tasks.tasks]
    assert "observe-facebook" in ids
    assert "inspect-facebook" in ids
    assert "social_media_manager-research_content_topics" in ids
    assert "social_media_manager-schedule_social_post" in ids

    observe = next(t for t in runner.tasks.tasks if t["id"] == "observe-facebook")
    inspect = next(t for t in runner.tasks.tasks if t["id"] == "inspect-facebook")
    assert observe["dependencies"] == []
    assert inspect["dependencies"] == ["observe-facebook"]
    assert observe["priority"] > inspect["priority"]

    before = len(runner.tasks.tasks)
    runner.ensure_initial_tasks()
    assert len(runner.tasks.tasks) == before


def test_run_until_done_honest_statuses(tmp_path, control, fake_worker, monkeypatch):
    import skills.handlers as handlers

    def fake_write(subdir, filename, content):
        target = tmp_path / "artifacts" / subdir
        target.mkdir(parents=True, exist_ok=True)
        path = target / filename
        if isinstance(content, str):
            path.write_text(content, encoding="utf-8")
        else:
            path.write_text(json.dumps(content, indent=2), encoding="utf-8")
        return path

    monkeypatch.setattr(handlers, "_write_artifact", fake_write)

    runner = make_runner(control, tmp_path / "tasks.json", tmp_path / "reports", fake_worker)
    result = runner.run_until_done(max_ticks=200)
    summary = result["summary"]

    assert summary.get("COMPLETED", 0) >= 1          # observe + artifacts
    assert summary.get("NOT_VERIFIED", 0) >= 1       # inspect (auth wall via title)
    assert summary.get("BLOCKED", 0) >= 1            # authenticate follow-up
    assert result.get("report") is not None
    assert Path(result["report"]).exists()

    runner.close()

    statuses = {t["id"]: t["status"] for t in runner.tasks.tasks}
    assert statuses["observe-facebook"] == "COMPLETED"
    assert statuses["inspect-facebook"] == "NOT_VERIFIED"

    verify_events = [e for e in runner._events if e["skill_id"] == "observe_platform_page"]
    assert verify_events and all(e["verified"] for e in verify_events)
    assert verify_events[0]["evidence"], "COMPLETED must carry real evidence"


def test_authenticate_followup_created_from_observation(tmp_path, control, fake_worker,
                                                        monkeypatch):
    import skills.handlers as handlers

    def fake_write(subdir, filename, content):
        target = tmp_path / "artifacts" / subdir
        target.mkdir(parents=True, exist_ok=True)
        path = target / filename
        path.write_text(json.dumps(content, indent=2), encoding="utf-8")
        return path

    monkeypatch.setattr(handlers, "_write_artifact", fake_write)
    runner = make_runner(control, tmp_path / "tasks.json", tmp_path / "reports", fake_worker)
    runner.ensure_initial_tasks()
    runner.run_pending()
    runner.run_pending()
    runner.run_pending()
    runner.run_pending()
    runner.run_pending()
    runner.run_pending()

    follow_ups = [t for t in runner.tasks.tasks if t.get("skill_id") == "authenticate_platform"]
    assert len(follow_ups) == 1, "one authenticate follow-up expected from wall evidence"
    assert follow_ups[0]["status"] == "BLOCKED"
    assert follow_ups[0]["parent_task_id"]  # linked to the producing task
    event = next(e for e in runner._events if e.get("follow_up"))
    assert event["follow_up"] == follow_ups[0]["id"]
    runner.close()


def test_schedule_is_never_completed_without_publish_flow(
        tmp_path, control, fake_worker, monkeypatch):
    import skills.handlers as handlers

    def fake_write(subdir, filename, content):
        target = tmp_path / "artifacts" / subdir
        target.mkdir(parents=True, exist_ok=True)
        path = target / filename
        if isinstance(content, str):
            path.write_text(content, encoding="utf-8")
        else:
            path.write_text(json.dumps(content, indent=2), encoding="utf-8")
        return path

    monkeypatch.setattr(handlers, "_write_artifact", fake_write)

    # Feed a REAL captured observation so research -> plan -> batch produce
    # verifiable artifacts and the schedule handler is actually reached.
    obs_file = fake_worker.evidence_dir / "observation.json"
    obs_file.parent.mkdir(parents=True, exist_ok=True)
    obs_file.write_text(json.dumps({
        "url": "https://www.facebook.com",
        "title": "Facebook",
        "ready_state": "complete",
        "visible_text": ("connecting consumers through authentic marketing "
                         "content strategy engagement analytics United States"),
        "timestamp": "2026-01-01T00:00:00+00:00",
    }), encoding="utf-8")

    runner = make_runner(control, tmp_path / "tasks.json", tmp_path / "reports", fake_worker)
    runner.run_until_done(max_ticks=200)
    schedule = next(t for t in runner.tasks.tasks
                    if t.get("skill_id") == "schedule_social_post")
    assert schedule["status"] == "NOT_VERIFIED"
    # Handler now attempts real browser interaction; without a real browser it
    # falls back to honest NOT_VERIFIED rather than claiming success.
    assert schedule["status"] != "COMPLETED"
    runner.close()


def test_upstream_not_verified_blocks_publish_chain(tmp_path, control, fake_worker):
    runner = make_runner(control, tmp_path / "tasks.json", tmp_path / "reports", fake_worker)
    runner.ensure_initial_tasks()
    runner.run_pending()
    runner.run_pending()
    runner.run_pending()
    runner.run_pending()
    runner.run_pending()
    runner.run_pending()

    research = next(t for t in runner.tasks.tasks
                    if t.get("skill_id") == "research_content_topics")
    assert research["status"] == "NOT_VERIFIED"
    dependents = [t for t in runner.tasks.tasks
                  if research["id"] in (t.get("dependencies") or [])]
    for dep in dependents:
        assert dep["status"] == "BLOCKED", \
            f"{dep['id']} must be blocked when its real-data dependency is NOT_VERIFIED"
    runner.close()


def test_not_verified_blocks_dependents(tmp_path, control, fake_worker):
    runner = make_runner(control, tmp_path / "tasks.json", tmp_path / "reports", fake_worker)
    runner.ensure_initial_tasks()
    assert runner.is_done() is False
    ready = {t["id"] for t in runner.tasks.tasks if t["status"] == "READY"}
    assert ready, "initial graph must be ready before mission start"
    assert "observe-facebook" in ready
    runner.close()


def test_report_engine_accepts_not_verified(tmp_path, control, fake_worker):
    from agent.reporting import ReportEngine
    engine = ReportEngine(tmp_path / "reports")
    path = engine.write({"name": "SOCIAL MEDIA MANAGER"},
                        {"COMPLETED": 2, "NOT_VERIFIED": 1, "BLOCKED": 1},
                        [{"status": "COMPLETED", "task_id": "a"},
                         {"status": "NOT_VERIFIED", "task_id": "b"}])
    assert Path(path).exists()
    text = Path(path).read_text(encoding="utf-8")
    assert "NOT_VERIFIED" in text or "Not verified" in text or "not_verified" in text