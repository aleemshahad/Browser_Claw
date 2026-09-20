import json
from pathlib import Path

from agent.role_manager import RoleManager
from agent.task_manager import COMPLETED, READY, TaskManager
from skills.registry import default_registry
from skills.roles import ROLE_SKILLS


ROOT = Path(__file__).resolve().parents[1]


def test_skill_registry_and_role_mapping():
    registry = default_registry()
    skills = registry.find_by_role("social_media_manager", ROLE_SKILLS)
    assert skills
    assert registry.get("schedule_social_post").risk_level == "high"
    assert registry.find_by_platform("instagram")


def test_role_loading():
    role = RoleManager(ROOT / "config" / "default_config.json").load()
    assert role["name"] == "SOCIAL MEDIA MANAGER"
    assert role["objectives"]


def test_task_dependencies_and_persistence(tmp_path):
    manager = TaskManager(tmp_path / "tasks.json")
    manager.ensure_tasks([
        {"id": "research", "title": "Research", "skill_id": "research_content_topics", "priority": 80},
        {"id": "plan", "title": "Plan", "skill_id": "create_content_plan", "dependencies": ["research"], "priority": 70},
    ], "SOCIAL MEDIA MANAGER")
    first = manager.next_ready()
    assert first["id"] == "research"
    manager.complete(first, "ok", ["source"], 1.0)
    second = manager.next_ready()
    assert second["id"] == "plan"
    reloaded = TaskManager(tmp_path / "tasks.json")
    assert reloaded.summary()[COMPLETED] == 1
    assert reloaded.summary()["RUNNING"] == 1


def test_follow_up_task_is_dependency_bound(tmp_path):
    manager = TaskManager(tmp_path / "tasks.json")
    manager.ensure_tasks([{"id": "parent", "title": "Parent", "skill_id": "research_content_topics"}], "ROLE")
    parent = manager.next_ready()
    manager.complete(parent, "ok", ["evidence"], 0.5)
    follow_up = manager.add_follow_up(parent, "Analyze result", "analyze_social_performance", "Analyze parent result")
    assert follow_up["parent_task_id"] == "parent"
    assert follow_up["dependencies"] == ["parent"]
    assert manager.next_ready()["id"] == follow_up["id"]
