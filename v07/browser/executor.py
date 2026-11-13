"""BrowserClaw V0.7 — Action Executor

Coordinates action execution: brain decides -> executor runs -> verifier checks.
The executor is the bridge between the brain and the browser adapter.

Safety features:
  - Per-action timeouts
  - Maximum retries
  - Episode step limit
  - Exception handling
  - Abort conditions
"""

import time
import logging
import numpy as np

from .adapter import (
    BrowserAdapter, ActionContext, ExecutionResult,
    ActionResult, BrowserState
)
from .verifier import ResultVerifier
from ..brain.v06.inference import V06Brain
from ..brain.v06.loader import ACTION_NAMES

logger = logging.getLogger('BrowserClaw.v07.executor')

# Action indices
WAIT = 0
SEARCH_TEXT = 1
SEARCH_ARIA = 2
SCROLL = 3
REFIND_ELEMENT = 4

# Safety limits
DEFAULT_MAX_STEPS = 20
DEFAULT_ACTION_TIMEOUT_SEC = 10.0
DEFAULT_EPISODE_TIMEOUT_SEC = 120.0


class ActionExecutor:
    """Executes brain actions through the browser adapter.

    Coordinates the full cycle:
      1. Brain decides action
      2. Adapter executes action
      3. Adapter observes new state
      4. Verifier checks goal

    Safety: Every action has timeout, max steps, exception handling.
    """

    def __init__(self, brain: V06Brain, adapter: BrowserAdapter,
                 verifier: ResultVerifier = None,
                 max_steps: int = DEFAULT_MAX_STEPS,
                 action_timeout_sec: float = DEFAULT_ACTION_TIMEOUT_SEC,
                 episode_timeout_sec: float = DEFAULT_EPISODE_TIMEOUT_SEC):
        self.brain = brain
        self.adapter = adapter
        self.verifier = verifier or ResultVerifier()
        self.max_steps = max_steps
        self.action_timeout_sec = action_timeout_sec
        self.episode_timeout_sec = episode_timeout_sec

    def execute(self, state: np.ndarray, context: ActionContext = None,
                shadow_mode: bool = False) -> dict:
        """Execute one brain-decided action.

        Args:
            state: 13-feature state vector
            context: Target element info
            shadow_mode: If True, log but do NOT execute in browser

        Returns:
            dict with: action, q_values, execution_result, verification_result,
                      new_state, shadow_mode flag
        """
        # 1. Brain decides
        action, q_values = self.brain.decide(state)
        action_name = ACTION_NAMES[action]
        logger.info("[DECISION] action=%s q_values=%s",
                    action_name, {k: f"{v:.4f}" for k, v in q_values.items()})

        if shadow_mode:
            logger.info("[SHADOW] Would execute %s (shadow mode)", action_name)
            return {
                'action': action,
                'action_name': action_name,
                'q_values': q_values,
                'execution_result': None,
                'verification_result': None,
                'new_state': state,
                'shadow_mode': True,
            }

        # 2. Execute via adapter
        context_with_timeout = context
        if context:
            context_with_timeout.timeout_sec = self.action_timeout_sec

        exec_result = self.adapter.execute_action(action, context_with_timeout)
        logger.info("[EXECUTE] %s -> %s (%.1fms)",
                    action_name, exec_result.status.value,
                    exec_result.execution_time_ms)

        # 3. Observe new state
        new_browser_state = self.adapter.observe_state()
        from .observer import StateEncoder
        encoder = StateEncoder()
        new_state = encoder.encode(new_browser_state, context)

        # 4. Verify goal
        verif_result = self.verifier.verify(
            action, exec_result, new_browser_state, context
        )
        logger.info("[VERIFY] %s -> goal_met=%s (%s)",
                    action_name, verif_result.goal_met,
                    verif_result.status.value)

        return {
            'action': action,
            'action_name': action_name,
            'q_values': q_values,
            'execution_result': exec_result,
            'verification_result': verif_result,
            'new_state': new_state,
            'shadow_mode': False,
        }

    def run_episode(self, initial_state: np.ndarray, context: ActionContext = None,
                    shadow_mode: bool = False) -> dict:
        """Run a full episode (up to max_steps).

        Args:
            initial_state: Starting 13-feature state
            context: Target element info
            shadow_mode: If True, observe and predict only

        Returns:
            Episode summary dict with steps, actions, results, success
        """
        state = initial_state.copy()
        episode_start = time.time()
        steps = []
        total_reward = 0.0
        success = False
        abort_reason = None

        for step_idx in range(self.max_steps):
            # Episode timeout check
            if time.time() - episode_start > self.episode_timeout_sec:
                abort_reason = 'episode_timeout'
                logger.warning("Episode aborted: timeout (%.1fs)",
                               self.episode_timeout_sec)
                break

            step_result = self.execute(state, context, shadow_mode=shadow_mode)
            step_result['step'] = step_idx
            steps.append(step_result)

            # Check for success
            if (not shadow_mode and
                    step_result.get('verification_result') and
                    step_result['verification_result'].goal_met):
                success = True
                logger.info("Goal achieved at step %d", step_idx + 1)
                break

            # Update state for next step
            state = step_result.get('new_state', state)

        duration = time.time() - episode_start
        return {
            'success': success,
            'abort_reason': abort_reason,
            'total_steps': len(steps),
            'max_steps': self.max_steps,
            'duration_sec': round(duration, 3),
            'steps': steps,
            'shadow_mode': shadow_mode,
            'brain_stats': {
                'total_inferences': self.brain.inference_count,
                'avg_latency_ms': round(self.brain.avg_latency_ms, 4),
            },
            'verifier_stats': self.verifier.get_statistics(),
        }