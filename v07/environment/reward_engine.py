"""BrowserClaw V0.7 — Reward Engine

Thin, logging wrapper over the existing RealBrowserReward function.
It computes the reward for one step and records WHY the value was produced,
so every decision log line is auditable.

The reward values themselves are defined in v07/learning/reward.py and are
NOT redefined here (separation of concerns: learning owns the reward).
"""

from ..browser.adapter import ActionResult, ExecutionResult, VerificationResult
from ..learning.reward import RealBrowserReward
from .transition import Transition


class RewardEngine:
    def __init__(self):
        self._core = RealBrowserReward()
        self.total_reward = 0.0

    def reset(self):
        self.total_reward = 0.0

    def compute(self, transition: Transition,
                verification: VerificationResult,
                is_terminal: bool, task_success: bool,
                step_number: int, max_steps: int) -> Transition:
        """Fill a Transition with reward + breakdown. Returns same object."""
        exec_result = self._normalize_exec(transition)
        reward = self._core.compute(
            execution_result=exec_result,
            verification_result=verification,
            is_terminal=is_terminal,
            task_success=task_success,
            step_number=step_number,
            max_steps=max_steps,
        )

        breakdown = self._core.breakdown(
            execution_result=exec_result,
            verification_result=verification,
            is_terminal=is_terminal,
            task_success=task_success,
            step_number=step_number,
            max_steps=max_steps,
        )
        # Auditable reward: the logged components must add up to the reward.
        total = float(sum(breakdown.values()))
        if abs(total - reward) > 1e-9:
            raise AssertionError(
                f"reward breakdown {breakdown} sums to {total} != reward {reward}")
        transition.reward = reward
        transition.reward_breakdown = breakdown
        self.total_reward += reward
        return transition

    def _normalize_exec(self, transition: Transition) -> ExecutionResult:
        """Reconstruct an ExecutionResult from stored evidence when raw result
        was not persisted on the transition."""
        status = ActionResult.SUCCESS
        ev = transition.evidence or {}
        if ev.get("execution_status"):
            try:
                status = ActionResult[ev["execution_status"]]
            except KeyError:
                status = ActionResult.SUCCESS
        return ExecutionResult(action=0, status=status,
                               error_message=ev.get("execution_message", ""))