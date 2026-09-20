"""Structured autonomous mission reports."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


class ReportEngine:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def write(self, role: Dict[str, Any], task_summary: Dict[str, int],
              events: list[Dict[str, Any]]) -> Path:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        path = self.directory / f"autonomous_{stamp}.json"
        completed = task_summary.get("COMPLETED", 0)
        total = sum(task_summary.values())
        report = {
            "role": role,
            "tasks": task_summary,
            "metrics": {
                "tasks_total": total,
                "tasks_completed": completed,
                "tasks_failed": task_summary.get("FAILED", 0),
                "tasks_blocked": task_summary.get("BLOCKED", 0),
                "success_rate": completed / total if total else 0.0,
                "retries": task_summary.get("RETRYING", 0),
                "follow_up_tasks": sum(1 for event in events if event.get("follow_up")),
            },
            "events": events,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return path
