"""Central registry for reusable skills."""

from typing import Any, Dict, Iterable, List

from .base import Skill


class SkillRegistry:
    def __init__(self, skills: Iterable[Skill] = ()):
        self._skills: Dict[str, Skill] = {}
        self._handlers: Dict[str, Any] = {}
        self._playbooks: Dict[str, Any] = {}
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

    # -- deterministic playbooks (two-layer skill system) -------------------

    def register_playbook(self, playbook: Any) -> None:
        playbook.validate()
        self._playbooks[playbook.skill_id] = playbook

    def load_playbooks(self, user_dir: Any = None) -> Dict[str, Any]:
        """Discover built-in, user and entry-point playbooks."""
        from .loader import load_playbooks
        for skill_id, playbook in load_playbooks(user_dir).items():
            self._playbooks[skill_id] = playbook
        return dict(self._playbooks)

    def playbooks(self) -> Dict[str, Any]:
        return dict(self._playbooks)

    def get_playbook(self, skill_id: str) -> Any:
        try:
            return self._playbooks[skill_id]
        except KeyError as exc:
            raise KeyError(f"unknown playbook: {skill_id}") from exc

    def find_playbook_by_platform(self, platform: str) -> List[Any]:
        needle = platform.strip().lower()
        return [p for p in self._playbooks.values()
                if p.platform.lower() == needle]


def default_registry() -> SkillRegistry:
    skills = [
        Skill("observe_platform_page", "Observe platform page state",
              "Navigate a real platform page and record genuine page state.",
              "real browser page observation",
              supported_platforms=["facebook", "instagram", "linkedin", "x", "tiktok", "web"],
              expected_outputs=["observation record", "screenshot"],
              success_conditions=["observation_captured", "evidence_saved"],
              evidence_requirements=["observation JSON", "screenshot"]),
        Skill("inspect_platform_state", "Inspect connected account state",
              "Inspect the authentication/connection state of a real platform account.",
              "account connection inspection",
              prerequisites=["observe_platform_page"],
              supported_platforms=["facebook", "instagram", "linkedin", "x", "tiktok"],
              expected_outputs=["account state observation"],
              success_conditions=["connected account state observed"],
              evidence_requirements=["screenshot", "observation JSON"],
              risk_level="medium"),
        Skill("research_content_topics", "Research content topics",
              "Derive topic candidates from real recorded page observations.",
              "content research",
              prerequisites=["observe_platform_page"],
              supported_platforms=["web", "social"],
              expected_outputs=["topic list"],
              success_conditions=["sources recorded"],
              evidence_requirements=["topics artifact"]),
        Skill("create_content_plan", "Create content plan",
              "Turn research into a bounded content calendar.",
              "content planning",
              prerequisites=["research_content_topics"],
              supported_platforms=["social"],
              expected_outputs=["content plan"],
              success_conditions=["plan covers requested period"],
              evidence_requirements=["plan artifact"]),
        Skill("create_content_batch", "Create content batch",
              "Prepare a reviewable set of draft posts from the plan.",
              "content preparation",
              prerequisites=["create_content_plan"],
              supported_platforms=["social"],
              risk_level="medium",
              expected_outputs=["draft posts"],
              success_conditions=["drafts pass validation"],
              evidence_requirements=["draft artifact"]),
        Skill("schedule_social_post", "Schedule social post",
              "Schedule approved content through a real platform adapter.",
              "publishing preparation",
              prerequisites=["create_content_batch"],
              supported_platforms=["facebook", "instagram", "linkedin", "x", "tiktok"],
              risk_level="high",
              expected_outputs=["schedule record"],
              success_conditions=["schedule confirmation verified on platform"],
              evidence_requirements=["confirmation URL or screenshot"]),
        Skill("monitor_engagement", "Monitor engagement",
              "Collect available real engagement metrics from the platform.",
              "analytics",
              prerequisites=["observe_platform_page"],
              supported_platforms=["facebook", "instagram", "linkedin", "x", "tiktok"],
              expected_outputs=["metrics"],
              success_conditions=["engagement metrics timestamped"],
              evidence_requirements=["analytics evidence"]),
        Skill("analyze_social_performance", "Analyze social performance",
              "Analyze real recorded observations and identify follow-ups.",
              "analytics",
              prerequisites=["observe_platform_page"],
              supported_platforms=["social"],
              expected_outputs=["analysis"],
              success_conditions=["analysis linked to real observations"],
              evidence_requirements=["analysis artifact"]),
        Skill("generate_social_report", "Generate social report",
              "Produce a structured role report from recorded task state.",
              "reporting",
              prerequisites=["analyze_social_performance"],
              supported_platforms=["social"],
              expected_outputs=["report"],
              success_conditions=["report persisted"],
              evidence_requirements=["report path"]),
        Skill("authenticate_platform", "Authenticate platform account",
              "Establish a real authenticated account session.",
              "authentication",
              supported_platforms=["facebook", "instagram", "linkedin", "x", "tiktok"],
              expected_outputs=["authenticated session"],
              success_conditions=["authenticated session verified"],
              evidence_requirements=["session evidence"],
              risk_level="medium"),
        Skill("request_publishing_approval", "Request publishing approval",
              "Escalate publishing to a human for approval.",
              "approval gate",
              supported_platforms=["social"],
              expected_outputs=["approval decision"],
              success_conditions=["approval granted"],
              evidence_requirements=["approval evidence"]),
        # Multi-step content pipeline skills
        Skill("generate_content_via_gemini", "Generate content via Gemini AI",
              "Use Gemini web UI to generate social media post content based on persona instructions.",
              "AI content generation",
              prerequisites=["observe_platform_page"],
              supported_platforms=["web", "gemini"],
              risk_level="low",
              expected_outputs=["post content JSON", "image concept"],
              success_conditions=["content extracted and saved"],
              evidence_requirements=["batch file", "observation screenshot"]),
        Skill("create_image_attachment", "Create image attachment for post",
              "Generate or select an image that matches the post content theme.",
              "image creation",
              prerequisites=["generate_content_via_gemini"],
              supported_platforms=["social"],
              risk_level="low",
              expected_outputs=["image file"],
              success_conditions=["image file created"],
              evidence_requirements=["image path"]),
        Skill("publish_facebook_post", "Publish composed post to Facebook",
              "Post text and image to Facebook using real browser automation.",
              "social media publishing",
              prerequisites=["create_image_attachment"],
              supported_platforms=["facebook"],
              risk_level="high",
              expected_outputs=["published post"],
              success_conditions=["post verified on platform or dry_run evidence captured"],
              evidence_requirements=["screenshot before/after", "post URL if available"]),
    ]
    registry = SkillRegistry(skills)
    registry.load_playbooks()
    return registry
