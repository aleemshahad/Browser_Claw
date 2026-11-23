"""Layer 1 of the skill system: deterministic, pre-mapped playbooks.

A playbook is data: platform URL, ordered actions, known-good selectors and a
verification step. It contains no prompt text for an LLM to reinterpret, which
keeps token usage at zero for routine work and makes failures reproducible.

Layer 2 (``skills.loader``) registers playbooks from built-ins, user folders and
entry points. Layer 3, when needed, may still ask a model for the caption only.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Tuple
from urllib.parse import urlsplit


@dataclass(frozen=True)
class PlaybookStep:
    """One deterministic browser action."""

    action: str
    intent: str = ""
    selector: str = ""
    fallback_selectors: Tuple[str, ...] = ()
    value: str = ""
    text_key: str = ""
    condition: str = ""
    timeout_sec: float = 10.0
    assertion: str = ""
    critical: bool = True
    js: str = ""
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["fallback_selectors"] = list(self.fallback_selectors)
        return data


@dataclass(frozen=True)
class Playbook:
    """A reusable, pre-mapped platform capability."""

    skill_id: str
    platform: str
    name: str
    description: str
    url: str = ""
    mode: str = "contract"          # contract | direct
    steps: Tuple[PlaybookStep, ...] = field(default_factory=tuple)
    inputs: Tuple[str, ...] = ()     # e.g. caption, query, image_path
    outputs: Tuple[str, ...] = ()    # e.g. post_url, places.json
    risk_level: str = "low"
    requires_session: bool = True

    def validate(self) -> None:
        if not self.skill_id or not self.platform or not self.name:
            raise ValueError("skill_id, platform and name are required")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", self.skill_id):
            raise ValueError(f"invalid skill_id: {self.skill_id!r}")
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", self.platform):
            raise ValueError(f"invalid platform: {self.platform!r}")
        if self.url:
            try:
                parts = urlsplit(self.url)
            except Exception as exc:
                raise ValueError(f"invalid playbook URL: {exc}") from exc
            if parts.scheme not in ("http", "https") or not parts.hostname:
                raise ValueError(f"unsupported playbook URL: {self.url!r}")
            if parts.username or parts.password:
                raise ValueError("playbook URL must not contain credentials")
        if self.mode not in ("contract", "direct"):
            raise ValueError(f"unknown playbook mode: {self.mode}")
        if self.risk_level not in ("low", "medium", "high"):
            raise ValueError(f"invalid playbook risk level: {self.risk_level}")
        if not self.steps:
            raise ValueError(f"playbook {self.skill_id} has no steps")
        allowed = {
            "NAVIGATE", "CLICK", "TYPE", "WAIT_UNTIL", "EXTRACT", "VERIFY",
            "SCREENSHOT", "OPEN_COMPOSER", "ATTACH_MEDIA", "TYPE_CAPTION",
            "SUBMIT_POST", "POST_FIRST_COMMENT", "CAPTURE_MEDIA",
        }
        for step in self.steps:
            if step.action not in allowed:
                raise ValueError(
                    f"playbook {self.skill_id}: unsupported action {step.action}"
                )

    def selectors_for(self, step: PlaybookStep) -> Tuple[str, ...]:
        found = []
        if step.selector:
            found.append(step.selector)
        found.extend(s for s in step.fallback_selectors if s)
        return tuple(found)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["steps"] = [s.to_dict() for s in self.steps]
        data["inputs"] = list(self.inputs)
        data["outputs"] = list(self.outputs)
        return data
