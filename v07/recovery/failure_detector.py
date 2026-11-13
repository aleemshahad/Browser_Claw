"""BrowserClaw V0.7 — Failure Detector

Classifies WHY a step did not achieve the goal, from the evidence + action.
Used by the environment to decide when to stop (terminal) and what hint to log.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from ..browser.adapter import ActionResult
from ..browser.element_detector import ElementEvidence
from ..environment.transition import Transition


class FailureKind(str, Enum):
    NONE = "none"
    ELEMENT_MISSING = "element_missing"
    ELEMENT_HIDDEN = "element_hidden"
    NOT_CLICKABLE = "not_clickable"
    STALE = "stale"
    PAGE_LOADING = "page_loading"
    MUTATION = "mutation"
    SCROLL_NEEDED = "scroll_needed"
    EXECUTION_ERROR = "execution_error"
    RETRY_EXCEEDED = "retry_exceeded"
    STEP_LIMIT = "step_limit"


@dataclass
class FailureReport:
    kind: FailureKind = FailureKind.NONE
    reason: str = ""
    terminal: bool = False


class FailureDetector:
    def detect(self,
               transition: Optional[Transition],
               evidence: Optional[ElementEvidence],
               consecutive_failures: int = 0,
               step: int = 0,
               max_steps: int = 12,
               max_consecutive_failures: int = 5) -> FailureReport:
        """Classify the last step. Returns a (kind, reason, terminal) report."""
        if transition is not None:
            exec_status = ActionResult.SUCCESS
            raw = (transition.evidence or {}).get("execution_status")
            if raw:
                try:
                    exec_status = ActionResult[raw]
                except KeyError:
                    pass
            if exec_status == ActionResult.ERROR:
                return FailureReport(FailureKind.EXECUTION_ERROR,
                                     "action raised an error", False)

        if evidence is not None:
            if evidence.candidate_count == 0:
                return FailureReport(FailureKind.ELEMENT_MISSING,
                                     "target not in DOM", False)
            if not evidence.element_visible:
                if not evidence.page_loaded:
                    return FailureReport(FailureKind.PAGE_LOADING,
                                         "page still loading", False)
                return FailureReport(FailureKind.ELEMENT_HIDDEN,
                                     "target exists but off-screen", False)
            if evidence.not_clickable and transition is not None:
                return FailureReport(FailureKind.NOT_CLICKABLE,
                                     "target visible but blocked", False)
            if evidence.stale_error:
                return FailureReport(FailureKind.STALE,
                                     "element reference stale", False)

        if step >= max_steps:
            return FailureReport(FailureKind.STEP_LIMIT, "max steps reached", True)
        if consecutive_failures >= max_consecutive_failures:
            return FailureReport(FailureKind.RETRY_EXCEEDED,
                                 "consecutive failures exceeded", True)
        return FailureReport()