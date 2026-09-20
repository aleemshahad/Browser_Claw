"""Website-independent skill metadata."""

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class Skill:
    skill_id: str
    name: str
    description: str
    purpose: str
    required_inputs: List[str] = field(default_factory=list)
    optional_inputs: List[str] = field(default_factory=list)
    supported_platforms: List[str] = field(default_factory=list)
    prerequisites: List[str] = field(default_factory=list)
    expected_outputs: List[str] = field(default_factory=list)
    success_conditions: List[str] = field(default_factory=list)
    failure_conditions: List[str] = field(default_factory=list)
    retry_policy: str = "retry twice, then block"
    evidence_requirements: List[str] = field(default_factory=list)
    risk_level: str = "low"

    def validate(self) -> None:
        if not self.skill_id or not self.name:
            raise ValueError("skill_id and name are required")
        if self.risk_level not in {"low", "medium", "high"}:
            raise ValueError(f"invalid risk level: {self.risk_level}")
