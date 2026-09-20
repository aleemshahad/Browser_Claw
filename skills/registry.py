"""Central registry for reusable skills."""

from typing import Any, Dict, Iterable, List

from .base import Skill


class SkillRegistry:
    def __init__(self, skills: Iterable[Skill] = ()):
        self._skills: Dict[str, Skill] = {}
        self._handlers: Dict[str, Any] = {}
        for skill in skills:
            self.register(skill)

    def register(self, skill: Skill) -> None:
        skill.validate()
        if skill.skill_id in self._skills:
            raise ValueError(f"skill already registered: {skill.skill_id}")
        self._skills[skill.skill_id] = skill

    def get(self, skill_id: str) -> Skill:
        try:
            return self._skills[skill_id]
        except KeyError as exc:
            raise KeyError(f"unknown skill: {skill_id}") from exc

    def list(self) -> List[Skill]:
        return list(self._skills.values())

    def find_by_role(self, role_id: str, role_map: Dict[str, List[str]]) -> List[Skill]:
        return [self.get(skill_id) for skill_id in role_map.get(role_id, [])]

    def find_by_platform(self, platform: str) -> List[Skill]:
        return [s for s in self._skills.values()
                if platform.lower() in {p.lower() for p in s.supported_platforms}]

    def find_by_capability(self, capability: str) -> List[Skill]:
        needle = capability.lower()
        return [s for s in self._skills.values()
                if needle in s.name.lower() or needle in s.description.lower()]

    def register_handler(self, skill_id: str, handler: Any) -> None:
        if skill_id not in self._skills:
            raise KeyError(f"cannot bind handler for unknown skill: {skill_id}")
        self._handlers[skill_id] = handler

    def get_handler(self, skill_id: str):
        return self._handlers.get(skill_id)


def default_registry() -> SkillRegistry:
    skills = [
        Skill("research_content_topics", "Research content topics", "Find relevant content opportunities.", "content research", supported_platforms=["web", "social"], expected_outputs=["topic list"], success_conditions=["sources recorded"], evidence_requirements=["source URLs"]),
        Skill("create_content_plan", "Create content plan", "Turn research into a bounded content calendar.", "content planning", prerequisites=["research_content_topics"], supported_platforms=["social"], expected_outputs=["content plan"], success_conditions=["plan covers requested period"], evidence_requirements=["plan artifact"]),
        Skill("create_content_batch", "Create content batch", "Prepare a reviewable set of posts.", "content preparation", prerequisites=["create_content_plan"], supported_platforms=["social"], risk_level="medium", expected_outputs=["draft posts"], success_conditions=["drafts pass validation"], evidence_requirements=["draft artifact"]),
        Skill("schedule_social_post", "Schedule social post", "Schedule approved content through a platform adapter.", "publishing preparation", prerequisites=["create_content_batch"], supported_platforms=["facebook", "instagram", "linkedin", "x", "tiktok"], risk_level="high", expected_outputs=["schedule record"], success_conditions=["schedule confirmation verified"], evidence_requirements=["confirmation URL or screenshot"]),
        Skill("monitor_engagement", "Monitor engagement", "Collect available engagement metrics.", "analytics", supported_platforms=["facebook", "instagram", "linkedin", "x", "tiktok"], expected_outputs=["metrics"], success_conditions=["metrics timestamped"], evidence_requirements=["analytics evidence"]),
        Skill("analyze_social_performance", "Analyze social performance", "Identify trends and follow-up opportunities.", "analytics", prerequisites=["monitor_engagement"], supported_platforms=["social"], expected_outputs=["analysis"], success_conditions=["recommendations linked to metrics"], evidence_requirements=["analysis report"]),
        Skill("generate_social_report", "Generate social report", "Produce a structured role report.", "reporting", prerequisites=["analyze_social_performance"], supported_platforms=["social"], expected_outputs=["report"], success_conditions=["report persisted"], evidence_requirements=["report path"]),
    ]
    registry = SkillRegistry(skills)
    from .handlers import ResearchContentTopicsHandler, SocialReportHandler
    registry.register_handler("research_content_topics", ResearchContentTopicsHandler())
    registry.register_handler("generate_social_report", SocialReportHandler())
    return registry
