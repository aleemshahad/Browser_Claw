"""Task-to-plan translation for the autonomous runtime."""

from typing import Any, Dict

from skills.registry import default_registry


class Planner:
    def __init__(self):
        self.skills = default_registry()

    def plan(self, task: Dict[str, Any]) -> Dict[str, Any]:
        skill = self.skills.get(task["skill_id"]) if task.get("skill_id") else None
        steps = [
            "observe the real current browser state",
            "execute a real Selenium action: navigate/search_text/search_aria/scroll/click/type",
            "capture real evidence (screenshot + observation JSON)",
            "verify the intended outcome against the actual page",
        ]
        if skill and skill.prerequisites:
            steps.insert(0, f"prerequisites satisfied: {', '.join(skill.prerequisites)}")
        return {
            "task_id": task["id"],
            "skill_id": task.get("skill_id", ""),
            "skill": skill.name if skill else "unbound capability",
            "objective": task.get("objective", ""),
            "steps": steps,
            "success_condition": (skill.success_conditions if skill
                                   else [task.get("next_action") or "verified task result"]),
        }
