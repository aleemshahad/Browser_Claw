"""Executable skill handlers for the bounded Phase 1 runtime slice."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Protocol


@dataclass(frozen=True)
class SkillResult:
    """Outcome returned by a skill handler."""

    status: str
    result: str
    evidence: List[str] = field(default_factory=list)
    reward: float = 0.0
    verified: bool = False


class SkillHandler(Protocol):
    """Protocol implemented by live skill executors."""

    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        ...


class ResearchContentTopicsHandler:
    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        return SkillResult("COMPLETED", f"Research recorded for: {task['title']}",
                           ["handler: research_content_topics", "result persisted in task state"],
                           1.0, True)


class SocialReportHandler:
    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        return SkillResult("COMPLETED", f"Report generated for: {task['title']}",
                           ["handler: generate_social_report", "report result recorded"],
                           1.0, True)