"""BrowserClaw V0.7 — Real Browser Reward Function

Reward logic is SEPARATE from the neural brain.
The brain learns from rewards but does not compute them.

Reward Design:
  successful task completion   → +1.0
  action achieves goal         → +0.5
  action makes progress        → +0.2
  unnecessary action           → -0.1
  failed action                → -0.2
  timeout                      → -0.3
  step penalty (per action)    → -0.05
  max steps reached (failure)  → -0.5
  episode abort (error)        → -0.5

The reward is designed to be sparse-positive, dense-negative.
The brain should learn to achieve goals quickly and efficiently.
"""

from typing import Dict

from ..browser.adapter import ExecutionResult, VerificationResult, ActionResult, VerificationStatus

WAIT = 0
SEARCH_TEXT = 1
SEARCH_ARIA = 2
SCROLL = 3
REFIND_ELEMENT = 4

# Reward values
REWARD_TASK_COMPLETE = 1.0
REWARD_GOAL_ACHIEVED = 0.5
REWARD_PARTIAL_PROGRESS = 0.2
PENALTY_UNNECESSARY = -0.1
PENALTY_FAILED = -0.2
PENALTY_TIMEOUT = -0.3
STEP_PENALTY = -0.05
PENALTY_MAX_STEPS = -0.5
PENALTY_ABORT = -0.5
PENALTY_ERROR = -0.3


class RealBrowserReward:
    """Computes reward for real browser actions.

    Reward depends on:
      1. Execution result (did the API call work?)
      2. Verification result (did the action achieve its goal?)
      3. Episode outcome (was the task completed?)
      4. Efficiency (how many steps were taken?)
    """

    def __init__(self,
                 step_penalty: float = STEP_PENALTY,
                 task_complete_reward: float = REWARD_TASK_COMPLETE,
                 goal_achieved_reward: float = REWARD_GOAL_ACHIEVED,
                 progress_reward: float = REWARD_PARTIAL_PROGRESS):
        self.step_penalty = step_penalty
        self.task_complete_reward = task_complete_reward
        self.goal_achieved_reward = goal_achieved_reward
        self.progress_reward = progress_reward

    def compute(self,
                execution_result: ExecutionResult,
                verification_result: VerificationResult,
                is_terminal: bool = False,
                task_success: bool = False,
                step_number: int = 0,
                max_steps: int = 20) -> float:
        """Compute reward for a single step.

        Args:
            execution_result: From adapter.execute_action()
            verification_result: From verifier.verify()
            is_terminal: Is this the last step of the episode?
            task_success: Was the overall task completed?
            step_number: Current step index
            max_steps: Maximum steps allowed

        Returns:
            float reward value
        """
        reward = self.step_penalty  # Small penalty for every step

        if task_success and is_terminal:
            # Task completed successfully!
            reward += self.task_complete_reward
            return reward

        # Check verification result
        if verification_result.goal_met:
            reward += self.goal_achieved_reward
        elif verification_result.status == VerificationStatus.PARTIAL_PROGRESS:
            reward += self.progress_reward

        # Check execution result
        if execution_result.status == ActionResult.SUCCESS:
            if not verification_result.goal_met:
                # Action succeeded but didn't achieve goal
                # This could be an unnecessary action
                if step_number > 3:
                    reward += PENALTY_UNNECESSARY
        elif execution_result.status == ActionResult.FAILURE:
            reward += PENALTY_FAILED
        elif execution_result.status == ActionResult.TIMEOUT:
            reward += PENALTY_TIMEOUT
        elif execution_result.status == ActionResult.ERROR:
            reward += PENALTY_ERROR

        # Terminal penalties
        if is_terminal and not task_success:
            if step_number >= max_steps:
                reward += PENALTY_MAX_STEPS
            else:
                reward += PENALTY_ABORT

        return reward

    def breakdown(self,
                  execution_result: ExecutionResult,
                  verification_result: VerificationResult,
                  is_terminal: bool = False,
                  task_success: bool = False,
                  step_number: int = 0,
                  max_steps: int = 20) -> Dict[str, float]:
        """Per-component explanation of compute().

        The returned parts ALWAYS sum to the value compute() returns, so the
        decision log's reward_breakdown field is auditable against the actual
        reward (this was previously broken: task success reported +1.0 with a
        zeroed step penalty while the real reward was +0.95).
        """
        parts: Dict[str, float] = {"step_penalty": self.step_penalty}

        if task_success and is_terminal:
            parts["task_complete"] = self.task_complete_reward
            return parts

        if verification_result.goal_met:
            parts["goal_achieved"] = self.goal_achieved_reward
        elif verification_result.status == VerificationStatus.PARTIAL_PROGRESS:
            parts["progress"] = self.progress_reward

        if execution_result.status == ActionResult.SUCCESS:
            if not verification_result.goal_met:
                if step_number > 3:
                    parts["unnecessary"] = PENALTY_UNNECESSARY
        elif execution_result.status == ActionResult.FAILURE:
            parts["failed"] = PENALTY_FAILED
        elif execution_result.status == ActionResult.TIMEOUT:
            parts["timeout"] = PENALTY_TIMEOUT
        elif execution_result.status == ActionResult.ERROR:
            parts["error"] = PENALTY_ERROR

        if is_terminal and not task_success:
            if step_number >= max_steps:
                parts["max_steps"] = PENALTY_MAX_STEPS
            else:
                parts["abort"] = PENALTY_ABORT

        return parts

    def compute_episode_summary(self, step_rewards: list, task_success: bool,
                                total_steps: int, max_steps: int) -> dict:
        """Compute episode-level reward statistics."""
        import numpy as np
        rewards = np.array(step_rewards)
        return {
            'total_reward': float(np.sum(rewards)),
            'mean_reward': float(np.mean(rewards)) if len(rewards) > 0 else 0.0,
            'min_reward': float(np.min(rewards)) if len(rewards) > 0 else 0.0,
            'max_reward': float(np.max(rewards)) if len(rewards) > 0 else 0.0,
            'task_success': task_success,
            'total_steps': total_steps,
            'max_steps': max_steps,
            'efficiency': total_steps / max_steps if max_steps > 0 else 1.0,
        }
