"""BrowserClaw V0.7 — Result Verifier

The verifier determines if an action achieved its intended goal.
This is separate from whether the action executed without errors.

Verification Levels:
  1. Execution Level: Did the API call succeed? (adapter handles this)
  2. Goal Level: Did the action achieve its purpose? (verifier handles this)

The verifier is website-agnostic. It checks generic properties:
  - Is the element now visible?
  - Is the page now loaded?
  - Is the scroll position changed?
  - Is the stale error cleared?
"""

import logging
from .adapter import (
    BrowserAdapter, BrowserState, ActionContext,
    VerificationResult, VerificationStatus, ExecutionResult
)

logger = logging.getLogger('BrowserClaw.v07.verifier')

WAIT = 0
SEARCH_TEXT = 1
SEARCH_ARIA = 2
SCROLL = 3
REFIND_ELEMENT = 4


class ResultVerifier:
    """Verifies whether an action achieved its goal.

    The verifier is called AFTER execute_action.
    It checks the resulting browser state to determine
    if the action's purpose was fulfilled.
    """

    def __init__(self):
        self.verification_history = []

    def verify(self, action: int, execution_result: ExecutionResult,
               browser_state: BrowserState, context: ActionContext = None
               ) -> VerificationResult:
        """Verify if the action achieved its intended goal.

        Args:
            action: The action that was executed
            execution_result: Result from adapter.execute_action()
            browser_state: State AFTER the action
            context: The action context with target info

        Returns:
            VerificationResult with goal_met and status
        """
        result = self._do_verify(action, execution_result, browser_state, context)
        self.verification_history.append({
            'action': action,
            'exec_status': execution_result.status.value,
            'verif_status': result.status.value,
            'goal_met': result.goal_met,
        })
        return result

    def _do_verify(self, action: int, exec_result: ExecutionResult,
                   state: BrowserState, context: ActionContext
                   ) -> VerificationResult:
        """Core verification logic."""

        # If execution itself failed or was wrong, goal is not met by this action
        if exec_result.status.value in ('error', 'timeout', 'failure'):
            return VerificationResult(
                status=VerificationStatus.GOAL_NOT_ACHIEVED,
                goal_met=False,
                details={'reason': f'execution_{exec_result.status.value}'}
            )

        if action == WAIT:
            return self._verify_wait(state)
        elif action == SEARCH_TEXT:
            return self._verify_search(state, context, 'text')
        elif action == SEARCH_ARIA:
            return self._verify_search(state, context, 'aria')
        elif action == SCROLL:
            return self._verify_scroll(state)
        elif action == REFIND_ELEMENT:
            return self._verify_refind(state)

        return VerificationResult(
            status=VerificationStatus.UNKNOWN,
            goal_met=False
        )

    def _verify_wait(self, state: BrowserState) -> VerificationResult:
        """Verify WAIT: page should be loaded AND element should become accessible.
        
        WAIT only achieves the goal if the page was NOT loaded before and
        is now loaded. If the page was already loaded, WAIT made no progress.
        """
        if state.page_loaded and not state.not_clickable:
            return VerificationResult(
                status=VerificationStatus.PARTIAL_PROGRESS,
                goal_met=False,  # WAIT alone doesn't find the element
                details={'page_loaded': True, 'wait_helped': True}
            )
        return VerificationResult(
            status=VerificationStatus.PARTIAL_PROGRESS,
            goal_met=False,
            details={'page_loaded': state.page_loaded}
        )

    def _verify_search(self, state: BrowserState, context: ActionContext,
                       search_type: str) -> VerificationResult:
        """Verify SEARCH_TEXT or SEARCH_ARIA: element should be found and usable."""
        details = {'search_type': search_type}

        if not state.element_exists:
            return VerificationResult(
                status=VerificationStatus.GOAL_NOT_ACHIEVED,
                goal_met=False,
                details={**details, 'element_exists': False}
            )

        if not state.element_visible:
            return VerificationResult(
                status=VerificationStatus.PARTIAL_PROGRESS,
                goal_met=False,
                details={**details, 'element_exists': True,
                         'element_visible': False}
            )

        if state.not_clickable:
            return VerificationResult(
                status=VerificationStatus.PARTIAL_PROGRESS,
                goal_met=False,
                details={**details, 'element_exists': True,
                         'element_visible': True, 'not_clickable': True}
            )

        return VerificationResult(
            status=VerificationStatus.GOAL_ACHIEVED,
            goal_met=True,
            details={**details, 'element_exists': True,
                     'element_visible': True, 'clickable': True}
        )

    def _verify_scroll(self, state: BrowserState) -> VerificationResult:
        """Verify SCROLL: scroll position should change, element may appear.
        
        SCROLL only achieves the goal if the element is now visible AND
        this is a scenario where visibility was the problem.
        """
        details = {'scroll_position': state.scroll_position}

        if state.element_visible and state.element_exists:
            return VerificationResult(
                status=VerificationStatus.GOAL_ACHIEVED,
                goal_met=True,
                details={**details, 'element_now_visible': True}
            )
        if state.scroll_position > 0.05:
            return VerificationResult(
                status=VerificationStatus.PARTIAL_PROGRESS,
                goal_met=False,
                details={**details, 'element_now_visible': False}
            )

        return VerificationResult(
            status=VerificationStatus.PARTIAL_PROGRESS,
            goal_met=False,
            details={**details, 'reason': 'scroll did not move page'}
        )

    def _verify_refind(self, state: BrowserState) -> VerificationResult:
        """Verify REFIND_ELEMENT: stale error should be cleared."""
        details = {
            'stale_error': state.stale_error_occurred,
            'element_exists': state.element_exists
        }

        if not state.stale_error_occurred and state.element_exists:
            return VerificationResult(
                status=VerificationStatus.GOAL_ACHIEVED,
                goal_met=True,
                details=details
            )

        if not state.stale_error_occurred:
            return VerificationResult(
                status=VerificationStatus.PARTIAL_PROGRESS,
                goal_met=False,
                details={**details, 'stale_cleared': True, 'element_found': False}
            )

        return VerificationResult(
            status=VerificationStatus.GOAL_NOT_ACHIEVED,
            goal_met=False,
            details=details
        )

    def get_statistics(self) -> dict:
        """Return verification statistics."""
        if not self.verification_history:
            return {'total': 0}

        total = len(self.verification_history)
        goals_met = sum(1 for v in self.verification_history if v['goal_met'])
        return {
            'total': total,
            'goals_met': goals_met,
            'goal_rate': goals_met / total if total > 0 else 0.0,
            'status_distribution': {
                s: sum(1 for v in self.verification_history if v['verif_status'] == s)
                for s in set(v['verif_status'] for v in self.verification_history)
            }
        }
