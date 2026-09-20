"""Autonomous role -> task -> plan -> verify -> reward runtime."""

import logging
from typing import Any, Dict

from .groq_advisor import GroqAdvisor
from .planner import Planner
from .reporting import ReportEngine
from .role_manager import RoleManager
from .task_manager import TaskManager
from skills.registry import default_registry

logger = logging.getLogger(__name__)


class AutonomousRuntime:
    def __init__(self, config_path, state_path, report_dir, role=None,
                 dry_run=True, max_tasks=5, groq_model="llama-3.1-8b-instant"):
        self.config_path = config_path
        self.role_manager = RoleManager(config_path)
        self.role = self.role_manager.load(role)
        self.tasks = TaskManager(state_path)
        self.advisor = GroqAdvisor(groq_model)
        self.skills = default_registry()
        self.planner = Planner()
        self.reports = ReportEngine(report_dir)
        self.dry_run = dry_run
        self.max_tasks = max_tasks
        self.tiny_brain = None

    def start_agents(self, config: Dict[str, Any]) -> None:
        """Start the TinyBrainAgent if enabled in config."""
        tb_cfg = config.get("tiny_brain", {})
        if not tb_cfg.get("enabled", True):
            logger.info("TinyBrainAgent disabled in config")
            return
        from agents.tiny_brain_agent import TinyBrainAgent
        self.tiny_brain = TinyBrainAgent(
            vision_endpoint=tb_cfg.get("vision_endpoint", ""),
            vision_api_key=tb_cfg.get("vision_api_key"),
            discord_webhook=tb_cfg.get("discord_webhook") or None,
            default_mode=tb_cfg.get("default_mode", "IDLE"),
            tick_interval=float(tb_cfg.get("tick_interval", 5.0)),
        )
        self.tiny_brain.start()
        logger.info("TinyBrainAgent started with mode=%s", tb_cfg.get("default_mode", "IDLE"))

    def run(self) -> Dict[str, Any]:
        print(f"Role: {self.role['name']}")
        print("Loading persistent state...")
        config = {}
        try:
            import json
            from pathlib import Path
            config = json.loads(Path(self.config_path).read_text(encoding="utf-8"))
        except Exception:
            pass
        self.start_agents(config)
        generated = self.advisor.generate_tasks(self.role, {"tasks": self.tasks.summary()})
        generated = self._normalize_tasks(generated)
        self.tasks.ensure_tasks(generated, self.role["name"], self.role["role_id"])
        events = []
        for _ in range(self.max_tasks):
            task = self.tasks.next_ready()
            if not task:
                break
            plan = self.planner.plan(task)
            print(f"\nCurrent Objective: {task['objective']}")
            print(f"Current Task: {task['title']}")
            print("Status: OBSERVING -> PLANNING -> EXECUTING -> VERIFYING")
            if self.dry_run:
                result = "dry-run observation recorded"
                evidence = ["dry-run: no consequential browser action executed"]
                reward = 0.1
                self.tasks.complete(task, result, evidence, reward)
                event = {"task_id": task["id"], "status": "COMPLETED",
                         "skill_id": task.get("skill_id", ""),
                         "plan": plan, "result": result, "reward": reward,
                         "follow_up": bool(task.get("next_action"))}
                print(f"Result: {result}\nReward: {reward:+.2f}")
                events.append(event)
            else:
                self.tasks.fail(task, "live capability execution requires explicit adapter binding")
                events.append({"task_id": task["id"], "status": "FAILED",
                               "error": task["error"], "reward": task["reward"]})
                print(f"Result: {task['error']}")
        report = self.reports.write(self.role, self.tasks.summary(), events)
        print(f"\nReport: {report}")
        print(f"Next task count: {self.tasks.summary().get('READY', 0)}")
        return {"role": self.role, "tasks": self.tasks.summary(),
                "events": events, "report": str(report)}

    def _normalize_tasks(self, generated: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
        """Validate advisor output and fill a bounded skill dependency graph."""
        allowed = self.role.get("available_skills", [])
        by_skill = {skill_id: self.skills.get(skill_id) for skill_id in allowed
                    if skill_id in {skill.skill_id for skill in self.skills.list()}}
        if not generated or not any(item.get("skill_id") for item in generated):
            generated = []
            for skill_id in allowed:
                skill = by_skill.get(skill_id)
                if not skill:
                    continue
                generated.append({
                    "id": f"{self.role['role_id']}-{skill_id}",
                    "skill_id": skill_id,
                    "title": skill.name,
                    "description": skill.description,
                    "objective": skill.purpose,
                    "priority": 70,
                    "dependencies": [],
                    "next_action": skill.success_conditions[0] if skill.success_conditions else "verified result",
                })
        task_ids = {item.get("skill_id"): item.get("id") for item in generated}
        for item in generated:
            skill = by_skill.get(item.get("skill_id"))
            if skill:
                item["dependencies"] = [task_ids[dep] for dep in skill.prerequisites
                                         if dep in task_ids]
        return generated
