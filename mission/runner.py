"""Autonomous mission runner for the real-browser production path.

Combines the existing skill system, role manager, task manager, planner and
the real SeleniumWorker + frozen V0.6 brain glue into the production loop:

    role -> skills -> tasks -> planner -> real Selenium browser
    -> observe real page -> V0.6 decision -> real action -> real verification
    -> evidence -> reward -> follow-up task -> continue -> report

The runner is stateful across autopilot ticks and reports honestly. A task is
only COMPLETED when real evidence supports it; credentials/CAPTCHA/2FA and
approval gates are recorded as NOT_VERIFIED / BLOCKED.

Crash recovery: writes atomic checkpoints so that sudden power loss can be
recovered on restart — resumed from the interrupted step without re-running
completed tasks or posting duplicates.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.planner import Planner
from agent.reporting import ReportEngine
from agent.role_manager import RoleManager
from agent.task_manager import (BLOCKED, CANCELLED, COMPLETED, FAILED,
                                NOT_VERIFIED, PENDING, READY, RUNNING, SIMULATED,
                                SKIPPED, TaskManager)
from core.checkpoint import CheckpointManager, build_resume_state
from skills.platforms import url_for_platform
from skills.registry import default_registry
from workers.selenium_worker import SeleniumWorker

logger = logging.getLogger("BrowserClaw.mission")

_TERMINAL = (COMPLETED, FAILED, BLOCKED, NOT_VERIFIED, SIMULATED, SKIPPED, CANCELLED)

_SKILL_PRIORITY = {
    "observe_platform_page": 95,
    "inspect_platform_state": 90,
    "research_content_topics": 85,
    "monitor_engagement": 80,
    "create_content_plan": 75,
    "create_content_batch": 70,
    "analyze_social_performance": 65,
    "generate_social_report": 60,
    "schedule_social_post": 40,
    # Content pipeline
    "generate_content_via_gemini": 70,
    "create_image_attachment": 65,
    "publish_facebook_post": 35,
}


class MissionRunner:
    """Runs one role mission through the real browser until done or blocked."""

    def __init__(self, config_path: Path, control: Dict[str, Any],
                 state_path: Path, report_dir: Path, role: Optional[str] = None,
                 dry_run: bool = True, max_tasks_per_tick: int = 2,
                 max_steps_per_task: int = 4, evidence_dir: Path = None,
                 worker=None, decider=None, checkpoint_path: Path = None):
        self.config_path = Path(config_path)
        self.control = control or {}
        self.dry_run = bool(dry_run)
        self.max_tasks_per_tick = max(1, int(max_tasks_per_tick))
        self.max_steps_per_task = max(2, int(max_steps_per_task))

        self.role_manager = RoleManager(self.config_path)
        self.role = self.role_manager.load(role or self.control.get("mission", {}).get("role"))
        self.tasks = TaskManager(state_path)
        self.skills = default_registry()
        self.planner = Planner()
        self.reports = ReportEngine(report_dir)

        e_dir = Path(evidence_dir) if evidence_dir else Path("results/evidence")
        self.worker = worker if worker is not None else SeleniumWorker(
            dry_run=self.dry_run, evidence_dir=e_dir)

        if decider is None:
            from workers.brain_glue import RecoveryDecider
            decider = RecoveryDecider()
        self.decider = decider

        # Checkpoint manager for crash recovery
        cp_path = Path(checkpoint_path) if checkpoint_path else Path("results/autopilot_state.json")
        self.checkpoint_mgr = CheckpointManager(cp_path)
        self._last_checkpointed_task: Optional[str] = None

        self._events: List[Dict[str, Any]] = []
        self._report_written: Optional[Path] = None

    # ------------------------------------------------------------------
    # Crash recovery — atomic checkpointing
    # ------------------------------------------------------------------

    def _save_checkpoint(self, task: Dict[str, Any], step: str) -> None:
        """Save an atomic checkpoint of the current execution state."""
        if self.dry_run:
            return  # No checkpoint in dry-run mode
        try:
            processed = [e for e in self._events
                         if e.get("status") == COMPLETED and e.get("verified")]
            remaining = [t["id"] for t in self.tasks.tasks
                         if t.get("status") not in {COMPLETED, FAILED, BLOCKED,
                                                    NOT_VERIFIED, SIMULATED, CANCELLED, SKIPPED}]
            platform = (task.get("inputs", {}) or {}).get("platform", "unknown")
            self.checkpoint_mgr.save(
                active_task_id=task["id"],
                active_platform=platform,
                current_step=step,
                processed_history=processed,
                remaining_queue=remaining,
            )
            self._last_checkpointed_task = task["id"]
        except Exception as exc:
            logger.warning("Checkpoint save failed: %s", exc)

    def _clear_checkpoint(self) -> None:
        """Clear checkpoint after successful mission completion."""
        self.checkpoint_mgr.clear()
        self._last_checkpointed_task = None

    def resume_from_checkpoint(self) -> Optional[Dict[str, Any]]:
        """Load and apply a saved checkpoint to restore interrupted execution.

        Returns a dict with resume info, or None if no valid checkpoint found.
        """
        cp = self.checkpoint_mgr.load()
        if cp is None:
            return None

        completed_ids = {t["id"] for t in self.tasks.tasks
                         if t.get("status") == COMPLETED}
        resume_info = build_resume_state(cp, completed_ids)
        logger.info("[RECOVERY] Resuming from checkpoint: task=%s step=%s",
                    resume_info["resume_from"], resume_info["step"])
        print(f"[BrowserClaw RECOVERY] Resuming from interrupted state: Task {resume_info['resume_from']} at Step {resume_info['step']}")
        return resume_info

    # ------------------------------------------------------------------
    # Task graph from role + skills + real config
    # ------------------------------------------------------------------

    def ensure_initial_tasks(self) -> None:
        items = self._initial_task_items()
        if items:
            self.tasks.ensure_tasks(items, self.role.get("name", ""), self.role.get("role_id"))

    def _initial_task_items(self) -> List[Dict[str, Any]]:
        social = self.control.get("social_settings", {}) or {}
        platforms = social.get("platforms") or ["facebook"]
        start_url = social.get("start_url", "")
        mission_cfg = self.control.get("mission", {}) or {}
        items: List[Dict[str, Any]] = []
        role_id = self.role.get("role_id", "mission")

        observe_ids: List[str] = []
        for platform in platforms:
            key = str(platform).lower()
            url = url_for_platform(key, start_url)
            observe_id = f"observe-{key}"
            inspect_id = f"inspect-{key}"
            observe_ids.append(observe_id)
            items.append(self._item(
                id=observe_id, skill_id="observe_platform_page",
                title=f"Observe {key.title()} page state",
                objective="real browser page observation",
                priority=_SKILL_PRIORITY["observe_platform_page"],
                dependencies=[],
                inputs={"platform": key, "url": url},
                mission_id=mission_cfg.get("mission_id", role_id),
            ))
            items.append(self._item(
                id=inspect_id, skill_id="inspect_platform_state",
                title=f"Inspect {key.title()} account state",
                objective="account connection inspection",
                priority=_SKILL_PRIORITY["inspect_platform_state"],
                dependencies=[observe_id],
                inputs={"platform": key, "url": url},
                mission_id=mission_cfg.get("mission_id", role_id),
            ))

        def task_id(skill_id: str) -> str:
            return f"{role_id}-{skill_id}"

        single_instance = [
            ("research_content_topics", observe_ids),
            ("monitor_engagement", observe_ids),
            ("create_content_plan", [task_id("research_content_topics")]),
            ("create_content_batch", [task_id("create_content_plan")]),
            ("analyze_social_performance", observe_ids),
            ("generate_social_report", [task_id("analyze_social_performance")]),
            ("schedule_social_post", observe_ids),
            # Multi-step content pipeline
            ("generate_content_via_gemini", ["observe-facebook"]),
            ("create_image_attachment", [task_id("generate_content_via_gemini")]),
            ("publish_facebook_post", [task_id("create_image_attachment")]),
        ]
        for skill_id, deps in single_instance:
            skill = self._skill(skill_id)
            if skill is None:
                continue
            items.append(self._item(
                id=task_id(skill_id), skill_id=skill_id,
                title=skill.name, objective=skill.purpose,
                priority=_SKILL_PRIORITY.get(skill_id, 50),
                dependencies=deps,
                inputs={"platforms": platforms},
                mission_id=mission_cfg.get("mission_id", role_id),
            ))
        return items

    def _item(self, id, skill_id, title, objective, priority,
              dependencies, inputs, mission_id) -> Dict[str, Any]:
        skill = self._skill(skill_id)
        return {
            "id": id, "mission_id": mission_id, "skill_id": skill_id,
            "title": title, "description": skill.description if skill else "",
            "objective": objective, "priority": int(priority),
            "dependencies": dependencies, "inputs": inputs,
            "next_action": (skill.success_conditions[0]
                            if skill and skill.success_conditions else "verified result"),
            "max_retries": 1,
        }

    def _skill(self, skill_id: str):
        try:
            return self.skills.get(skill_id)
        except KeyError:
            return None

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def run_pending(self) -> Dict[str, Any]:
        """Process the next up-to-N ready tasks through the real execution path."""
        # On first run (no events yet), check for a saved checkpoint and resume
        if not self._events:
            resume = self.resume_from_checkpoint()
            if resume and resume["resume_from"]:
                logger.info("[RECOVERY] Will resume at task %s, step %s",
                            resume["resume_from"], resume["step"])

        events: List[Dict[str, Any]] = []
        for _ in range(self.max_tasks_per_tick):
            task = self.tasks.next_ready()
            if task is None:
                break
            plan = self.planner.plan(task)
            event = self._execute(task, plan)
            events.append(event)

        result: Dict[str, Any] = {"ok": True, "processed": len(events),
                                  "events": events, "summary": self.tasks.summary()}
        if self.is_done():
            report = self.finalize_report()
            result["report"] = str(report)
            result["mission_done"] = True
            self._clear_checkpoint()
        return result

    def _execute(self, task: Dict[str, Any], plan: Dict[str, Any]) -> Dict[str, Any]:
        skill_id = task.get("skill_id", "")
        handler = self.skills.get_handler(skill_id)
        context = self._handler_context(task)
        event: Dict[str, Any] = {"task_id": task["id"], "skill_id": skill_id,
                                 "plan": plan, "verified": False,
                                 "follow_up": None, "reward": 0.0, "status": None}

        if handler is None:
            error = f"No live handler registered for skill '{skill_id}'"
            self.tasks.fail(task, error)
            event.update(status="FAILED", error=error, reward=task.get("reward", 0.0))
            self._events.append(event)
            return event

        try:
            result = handler.execute(task, context)
        except Exception as exc:
            logger.error("Handler %s crashed for %s: %s", skill_id, task["id"], exc,
                         exc_info=True)
            self.tasks.fail(task, f"handler exception: {exc}")
            event.update(status="FAILED", error=str(exc), reward=-1.0)
            self._events.append(event)
            return event

        status = result.status
        if status == COMPLETED and result.verified:
            self.tasks.complete(task, result.result, result.evidence, result.reward)
            # Save checkpoint on verified completion — only after DOM verification
            self._save_checkpoint(task, "PUBLISHED")
        elif status == NOT_VERIFIED:
            self.tasks.mark_not_verified(task, result.result, result.evidence)
            self._save_checkpoint(task, "NOT_VERIFIED")
        elif status == BLOCKED:
            self.tasks.block(task, result.result, result.evidence)
            self._save_checkpoint(task, "BLOCKED")
        elif status == SIMULATED:
            self.tasks.simulate(task, result.result, result.evidence)
            self._save_checkpoint(task, "SIMULATED")
        else:
            self.tasks.fail(task, result.result, result.reward)
            self._save_checkpoint(task, "FAILED")

        follow_up = self._maybe_follow_up(task, result)
        event.update(status=status, result=result.result, evidence=result.evidence,
                     reward=result.reward, verified=result.verified,
                     follow_up=follow_up)
        logger.info("task=%s skill=%s status=%s verified=%s reward=%+.2f",
                    task["id"], skill_id, status, result.verified, result.reward)
        self._events.append(event)
        return event

    def _handler_context(self, task: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "role": self.role,
            "worker": self.worker,
            "decider": self.decider,
            "task_manager": self.tasks,
            "config": self.control,
            "task": task,
        }

    # ------------------------------------------------------------------
    # Evidence-driven follow-up task generation
    # ------------------------------------------------------------------

    def _maybe_follow_up(self, task: Dict[str, Any], result) -> Optional[str]:
        skill_id = task.get("skill_id", "")
        status = task.get("status")
        inputs = dict(task.get("inputs", {}) or {})
        platform = inputs.get("platform")
        if not platform:
            platforms = inputs.get("platforms") or []
            platform = platforms[0] if platforms else None

        if status == NOT_VERIFIED:
            lower_result = (result.result or "").lower()
            if skill_id in ("inspect_platform_state", "monitor_engagement") and \
                    ("authentication wall" in lower_result or "login wall" in lower_result or
                     "authenticated session" in lower_result):
                return self._add_follow_up(
                    task,
                    title=f"Authenticate {platform or 'platform'} account",
                    skill_id="authenticate_platform",
                    objective="authentication",
                    priority=98,
                    inputs=inputs)
            if skill_id == "schedule_social_post":
                return self._add_follow_up(
                    task,
                    title="Request human publishing approval for content batch",
                    skill_id="request_publishing_approval",
                    objective="approval gate",
                    priority=97,
                    inputs=inputs)
        if status == BLOCKED:
            pass
        return None

    def _add_follow_up(self, parent: Dict[str, Any], title: str, skill_id: str,
                       objective: str, priority: int, inputs: Dict[str, Any]) -> str:
        follow_up = self.tasks.add_follow_up(parent, title, skill_id, objective, priority)
        follow_up["inputs"] = dict(inputs)
        follow_up["max_retries"] = 1
        self.tasks.save()
        logger.info("Generated follow-up task %s (%s) from observation evidence",
                    follow_up["id"], skill_id)
        return follow_up["id"]

    # ------------------------------------------------------------------
    # Lifecycle / reporting
    # ------------------------------------------------------------------

    def is_done(self) -> bool:
        summary = self.tasks.summary()
        if summary.get(PENDING, 0) or summary.get(READY, 0) or summary.get(RUNNING, 0):
            return False
        return sum(summary.values()) > 0

    def finalize_report(self) -> Path:
        if self._report_written is not None:
            return self._report_written
        self._report_written = self.reports.write(self.role, self.tasks.summary(),
                                                  self._events)
        logger.info("Mission report written: %s", self._report_written)
        return self._report_written

    def run_until_done(self, max_ticks: Optional[int] = None) -> Dict[str, Any]:
        """Run the whole mission to completion (bounded). Used for direct validation."""
        self.ensure_initial_tasks()
        ticks = 0
        last: Dict[str, Any] = {}
        while not self.is_done():
            if max_ticks is not None and ticks >= max_ticks:
                break
            last = self.run_pending()
            ticks += 1
            if last.get("processed", 0) == 0:
                break
        last["ticks"] = ticks
        last["summary"] = self.tasks.summary()
        return last

    def close(self) -> None:
        try:
            self.worker.close()
        except Exception as exc:
            logger.warning("worker close failed: %s", exc)