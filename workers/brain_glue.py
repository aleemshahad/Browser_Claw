"""Read-only bridge from real browser observations to the frozen V0.6 brain.

Responsibility split (mandatory):
- The skill/planner layer decides WHAT the mission requires.
- This component decides HOW to recover/navigate the current page.

The frozen V0.6 brain (models/browserclaw_brain_v06.json) is loaded through the
existing v07/brain/v06/inference.V06Brain public API only. Its weights are
never modified and no training occurs here. A deterministic rule-based
policy — operating on the identical 13-feature vector — is used as a
degradation path when the frozen model cannot be loaded, and as an
escalation safeguard when the brain repeatedly proposes WAIT without
progress (a collapse behavior documented in the V0.7 research).
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from .state_encoder import SeleniumStateEncoder

logger = logging.getLogger("BrowserClaw.brain")

ACTION_NAMES = ["WAIT", "SEARCH_TEXT", "SEARCH_ARIA", "SCROLL", "REFIND_ELEMENT"]


@dataclass
class Decision:
    action_name: str
    source: str
    vector: Any
    brain_action: Optional[str] = None
    q_values: Dict[str, float] = field(default_factory=dict)


class _RuleRecoveryPolicy:
    """Deterministic recovery policy over the frozen 13-feature vector."""

    name = "rule-recovery"

    def __init__(self):
        self.on_episode_start()

    def on_episode_start(self) -> None:
        self._searched_text = False
        self._searched_aria = False
        self._scrolled = False
        self._waited = False

    def decide(self, features: Dict[str, float]) -> str:
        if features.get("stale_error", 0.0) > 0.5:
            return "REFIND_ELEMENT"
        if features.get("page_loaded", 1.0) < 0.5:
            return "WAIT"
        if features.get("not_clickable", 0.0) > 0.5 and not self._waited:
            self._waited = True
            return "WAIT"
        count = features.get("element_count", 0.0)
        visible = features.get("element_visible", 0.0)
        if count > 0.0 and visible < 0.5 and not self._scrolled:
            self._scrolled = True
            return "SCROLL"
        if not self._searched_text:
            self._searched_text = True
            return "SEARCH_TEXT"
        if not self._searched_aria:
            self._searched_aria = True
            return "SEARCH_ARIA"
        if not self._scrolled:
            self._scrolled = True
            return "SCROLL"
        if not self._waited:
            self._waited = True
            return "WAIT"
        self.on_episode_start()
        return "REFIND_ELEMENT"


class RecoveryDecider:
    """Encodes observations and chooses the next low-level browser action."""

    def __init__(self, model_path: Optional[str] = None,
                 allow_escalation: bool = True, max_wait_streak: int = 2):
        self.encoder = SeleniumStateEncoder()
        self._rule = _RuleRecoveryPolicy()
        self._brain = None
        self._allow_escalation = bool(allow_escalation)
        self._max_wait_streak = max(1, int(max_wait_streak))
        self._wait_streak = 0
        self._retry_count = 0
        self._consecutive_failures = 0
        self.source = "rule-recovery"
        self.load_error: Optional[str] = None

        try:
            from v07.brain.v06.inference import V06Brain
            brain = V06Brain()
            brain.load(model_path)
            self._brain = brain
            self.source = "v06-brain"
            logger.info("Frozen V0.6 brain loaded read-only: %s", brain.model_path)
        except Exception as exc:
            self.load_error = str(exc)
            logger.warning("Frozen V0.6 brain unavailable (%s) — using rule recovery", exc)

    @property
    def brain_loaded(self) -> bool:
        return self._brain is not None

    def on_episode_start(self) -> None:
        self.encoder.reset_episode()
        self._rule.on_episode_start()
        self._wait_streak = 0
        self._retry_count = 0
        self._consecutive_failures = 0

    def decide(self, observation: Dict[str, Any]) -> Decision:
        vector = self.encoder.encode(
            observation,
            retry_count=self._retry_count,
            consecutive_failures=self._consecutive_failures,
        )
        features = self.encoder.describe(vector)

        brain_action: Optional[str] = None
        q_values: Dict[str, float] = {}

        if self._brain is not None:
            try:
                import numpy as np
                idx, q_values = self._brain.decide(np.asarray(vector, dtype=np.float64))
                brain_action = self._brain.action_name(int(idx))
            except Exception as exc:
                logger.warning("Frozen brain decide() failed (%s) — rule recovery", exc)
                brain_action = None

        if brain_action is None:
            action = self._rule.decide(features)
            self._advance(action)
            return Decision(action_name=action, source="rule-recovery", vector=vector)

        escalate = False
        if brain_action == "WAIT":
            self._wait_streak += 1
            if self._allow_escalation and self._wait_streak >= self._max_wait_streak:
                escalate = True
        else:
            self._wait_streak = 0

        if escalate:
            action = self._rule.decide(features)
            self._advance(action)
            logger.debug("Brain proposed WAIT streak=%d — escalating to %s",
                         self._wait_streak, action)
            self._wait_streak = 0
            return Decision(action_name=action,
                            source="v06-brain+rule-escalation",
                            vector=vector, brain_action=brain_action,
                            q_values=q_values)

        self._advance(brain_action)
        return Decision(action_name=brain_action, source="v06-brain",
                        vector=vector, brain_action=brain_action,
                        q_values=q_values)

    def _advance(self, action: str) -> None:
        if action in ("SEARCH_TEXT", "SEARCH_ARIA", "SCROLL", "REFIND_ELEMENT"):
            self._retry_count += 1
        if action == "REFIND_ELEMENT":
            self._consecutive_failures += 1
