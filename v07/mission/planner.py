"""BrowserClaw V0.7 — Mission Planner

Turns a Mission into the ActionContext the browser/observer consume, and
decides whether the current observation satisfies the mission (goal met).
Keeps all mission->context mapping in one place.
"""

from typing import Optional

from ..browser.adapter import ActionContext
from ..browser.element_detector import ElementEvidence
from .mission import Mission


class Planner:
    def plan(self, mission: Mission) -> ActionContext:
        """Build the ActionContext the brain/browser will operate on."""
        if mission is None:
            return ActionContext()
        return ActionContext(
            target_text=mission.target_text or "",
            target_aria_label=mission.target_aria or "",
            target_tag=mission.target_tag or "button",
        )

    # --- goal evaluation -------------------------------------------------
    def goal_met(
        self,
        context: ActionContext,
        evidence: ElementEvidence,
        discovery_occurred: bool = False,
    ) -> bool:
        """Mission goal = target was found (searched or recovered from a stale
        reference), the DOM state is not stale, and the target element exists,
        is visible, and is clickable.

        Requiring ``discovery_occurred`` closes the false-positive where the
        agent "succeeds" (e.g. by WAIT) on a page where the target element is
        already present from a previous task or a stale DOM snapshot.
        """
        if evidence is None:
            return False
        if not discovery_occurred:
            return False
        if evidence.stale_error:
            return False
        if evidence.candidate_count == 0 or not evidence.element_exists:
            return False
        if not evidence.element_visible:
            return False
        if not evidence.element_clickable:
            return False
        # The element must actually be plausibly related to the target
        # (candidates were already pre-filtered by text/aria in the scan).
        return True

    def goal_reason(
        self,
        context: ActionContext,
        evidence: ElementEvidence,
        discovery_occurred: bool = False,
    ) -> str:
        if not discovery_occurred:
            return "target never searched this run (discovery required)"
        if evidence is None:
            return "no observation available"
        if evidence.stale_error:
            return "still referring to a stale DOM element"
        if evidence.candidate_count == 0:
            return "target not found in DOM"
        if not evidence.element_visible:
            return "target found but not visible"
        if not evidence.element_clickable:
            return "target visible but not clickable"
        return "target located, visible, clickable"