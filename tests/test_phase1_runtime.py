from pathlib import Path

from agent.runtime import AutonomousRuntime
from agent.task_manager import SIMULATED


ROOT = Path(__file__).resolve().parents[1]


def test_dry_run_is_simulated_and_unverified(tmp_path):
    runtime = AutonomousRuntime(
        ROOT / "config" / "default_config.json",
        tmp_path / "tasks.json",
        tmp_path / "reports",
        dry_run=True,
        max_tasks=1,
    )
    runtime.tasks.ensure_tasks([
        {"id": "dry-run", "skill_id": "research_content_topics", "title": "Dry run"},
    ], runtime.role["name"])

    task = runtime.tasks.next_ready()
    runtime.tasks.simulate(task, "dry-run observation recorded", ["dry-run"])

    assert task["status"] == SIMULATED
    assert task["reward"] == 0.0