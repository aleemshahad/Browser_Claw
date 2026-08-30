"""
NEXUS V0.4 — Multi-Step RL Environment

Extends the automation environment for multi-step episodes.

State: 13 features (8 original + 5 new)
  - Original: text_similarity, aria_similarity, page_loaded, element_visible,
             element_count, stale_error, page_changed, not_clickable
  - New: scroll_position, retry_count, time_elapsed, consecutive_failures,
         element_type_match

Actions: 5 (same as V0.1)
  WAIT, SEARCH_TEXT, SEARCH_ARIA, SCROLL, REFIND_ELEMENT

Episode: up to 20 steps
Reward: +1.0 correct, -0.3 wrong, -0.1 per step penalty
Terminal: success (correct action found) or max steps
"""

import numpy as np
from typing import Tuple, List, Dict, Optional
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'v01'))

from environment_v01 import (
    ACTION_NAMES, NUM_ACTIONS, NUM_FEATURES,
    WAIT, SEARCH_TEXT, SEARCH_ARIA, SCROLL, REFIND_ELEMENT
)

NUM_EXTENDED_FEATURES = 13
MAX_STEPS = 20


class MultiStepEnvironmentV04:
    """
    Multi-step automation environment with 10 scenario types.
    Each scenario defines an initial state, a sequence of correct actions,
    and terminal conditions.
    """

    def __init__(self, seed: int = 42, noise_level: float = 0.1):
        self.rng = np.random.RandomState(seed)
        self.noise_level = noise_level
        self.current_step = 0
        self.current_state: Optional[np.ndarray] = None
        self.scenario_type: str = ""
        self.target_action_sequence: List[int] = []
        self.success_action: int = -1

    def _add_noise(self, state: np.ndarray) -> np.ndarray:
        if self.noise_level > 0:
            noise = self.rng.randn(len(state)) * self.noise_level
            state = np.clip(state + noise, 0.0, 1.0)
        return state

    def _make_extended_state(self, base: np.ndarray, extra: List[float]) -> np.ndarray:
        """Combine 8 base features with 5 extra features."""
        return np.array(base.tolist() + extra, dtype=np.float64)

    def reset(self, scenario: str = None) -> np.ndarray:
        """Reset to a new episode. Returns 13-feature state."""
        self.current_step = 0

        if scenario is None:
            scenario_idx = self.rng.randint(0, 10)
        else:
            scenario_idx = {'SIMPLE_WAIT': 0, 'TEXT_SEARCH_SUCCESS': 1,
                           'ARIA_SEARCH_SUCCESS': 2, 'SCROLL_THEN_SEARCH': 3,
                           'STALE_THEN_REFIND': 4, 'TEXT_FAIL_THEN_ARIA': 5,
                           'ARIA_FAIL_THEN_SCROLL': 6, 'MULTI_STEP_RECOVERY': 7,
                           'HARD_RECOVERY': 8, 'TERMINAL_FAILURE': 9}.get(scenario, 0)

        # Extra features: [scroll_pos, retry_count, time_elapsed, consec_fails, elem_type_match]
        extra = [0.0, 0.0, 0.0, 0.0, 0.5]  # defaults

        if scenario_idx == 0:
            # SIMPLE_WAIT: page not loaded, just wait
            base = np.array([0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            base = self._add_noise(base)
            self.scenario_type = "SIMPLE_WAIT"
            self.target_action_sequence = [WAIT]
            self.success_action = WAIT

        elif scenario_idx == 1:
            # TEXT_SEARCH_SUCCESS: good text match, search immediately
            base = np.array([0.85, 0.3, 1.0, 1.0, 0.2, 0.0, 0.0, 0.0])
            base = self._add_noise(base)
            self.scenario_type = "TEXT_SEARCH_SUCCESS"
            self.target_action_sequence = [SEARCH_TEXT]
            self.success_action = SEARCH_TEXT

        elif scenario_idx == 2:
            # ARIA_SEARCH_SUCCESS: good ARIA match
            base = np.array([0.3, 0.85, 1.0, 1.0, 0.2, 0.0, 0.0, 0.0])
            base = self._add_noise(base)
            self.scenario_type = "ARIA_SEARCH_SUCCESS"
            self.target_action_sequence = [SEARCH_ARIA]
            self.success_action = SEARCH_ARIA

        elif scenario_idx == 3:
            # SCROLL_THEN_SEARCH: element not visible, scroll first
            base = np.array([0.5, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            extra = [0.0, 0.0, 0.0, 0.0, 0.5]
            base = self._add_noise(base)
            self.scenario_type = "SCROLL_THEN_SEARCH"
            self.target_action_sequence = [SCROLL, SEARCH_TEXT]
            self.success_action = SEARCH_TEXT

        elif scenario_idx == 4:
            # STALE_THEN_REFIND: stale error, refind
            base = np.array([0.5, 0.5, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
            extra = [0.5, 0.1, 0.2, 1.0, 0.5]
            base = self._add_noise(base)
            self.scenario_type = "STALE_THEN_REFIND"
            self.target_action_sequence = [REFIND_ELEMENT]
            self.success_action = REFIND_ELEMENT

        elif scenario_idx == 5:
            # TEXT_FAIL_THEN_ARIA: text search fails, try ARIA
            base = np.array([0.2, 0.7, 1.0, 0.5, 0.1, 0.0, 0.0, 0.0])
            extra = [0.3, 1.0, 0.3, 1.0, 0.3]
            base = self._add_noise(base)
            self.scenario_type = "TEXT_FAIL_THEN_ARIA"
            self.target_action_sequence = [SEARCH_ARIA]
            self.success_action = SEARCH_ARIA

        elif scenario_idx == 6:
            # ARIA_FAIL_THEN_SCROLL: ARIA fails, scroll
            base = np.array([0.3, 0.2, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            extra = [0.5, 1.0, 0.4, 2.0, 0.2]
            base = self._add_noise(base)
            self.scenario_type = "ARIA_FAIL_THEN_SCROLL"
            self.target_action_sequence = [SCROLL, SEARCH_TEXT]
            self.success_action = SEARCH_TEXT

        elif scenario_idx == 7:
            # MULTI_STEP_RECOVERY: page changed, wait, then scroll, then search
            base = np.array([0.1, 0.1, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
            extra = [0.0, 0.0, 0.0, 0.0, 0.1]
            base = self._add_noise(base)
            self.scenario_type = "MULTI_STEP_RECOVERY"
            self.target_action_sequence = [WAIT, SCROLL, SEARCH_TEXT]
            self.success_action = SEARCH_TEXT

        elif scenario_idx == 8:
            # HARD_RECOVERY: stale, refind, then search
            base = np.array([0.4, 0.6, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
            extra = [0.5, 2.0, 0.5, 3.0, 0.4]
            base = self._add_noise(base)
            self.scenario_type = "HARD_RECOVERY"
            self.target_action_sequence = [REFIND_ELEMENT, SEARCH_TEXT]
            self.success_action = SEARCH_TEXT

        else:
            # TERMINAL_FAILURE: everything wrong, best to wait
            base = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
            extra = [1.0, 5.0, 0.9, 5.0, 0.0]
            base = self._add_noise(base)
            self.scenario_type = "TERMINAL_FAILURE"
            self.target_action_sequence = [WAIT]
            self.success_action = WAIT

        state = self._make_extended_state(base, extra)
        self.current_state = state
        return state

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Take an action. State transitions on both correct and wrong actions.
        """
        self.current_step += 1
        step_penalty = -0.05
        reward = step_penalty
        done = False

        expected = self._get_expected_action()

        if action == expected:
            if action == self.success_action:
                reward += 1.0
                done = True
                self._advance_state()
                info = {"result": "success", "steps": self.current_step}
            else:
                reward += 0.5
                self._advance_state()
                info = {"result": "progress", "steps": self.current_step}
        else:
            reward += -0.2
            self._apply_wrong_action(action)
            if self.current_step >= MAX_STEPS:
                done = True
                info = {"result": "max_steps", "steps": self.current_step}
            else:
                info = {"result": "wrong", "steps": self.current_step}

        if not done and self.current_step >= MAX_STEPS:
            done = True
            info = {"result": "timeout", "steps": self.current_step}

        info["scenario"] = self.scenario_type
        info["expected_action"] = expected

        return self.current_state.copy(), reward, done, info

    def _get_expected_action(self) -> int:
        """Get the expected action at the current step."""
        seq = self.target_action_sequence
        if self.current_step <= len(seq):
            return seq[min(self.current_step - 1, len(seq) - 1)]
        return WAIT  # default after sequence

    def _apply_wrong_action(self, action: int) -> None:
        """Apply state changes for wrong actions."""
        s = self.current_state.copy()
        s[9] = min(1.0, s[9] + 0.15)   # retry_count increases
        s[10] = min(1.0, s[10] + 0.05) # time_elapsed increases
        s[11] = min(1.0, s[11] + 0.2)   # consecutive_failures increases
        if action == SCROLL:
            s[8] = min(1.0, s[8] + 0.3)  # scroll position changes
        elif action == WAIT:
            s[10] = min(1.0, s[10] + 0.1) # time passes
            if s[2] < 0.5:  # page might load while waiting
                s[2] = min(1.0, s[2] + 0.3)
        elif action == REFIND_ELEMENT:
            s[5] = max(0.0, s[5] - 0.5)  # might clear stale error
        self.current_state = s

    def _advance_state(self) -> None:
        """Advance the state after a correct action."""
        s = self.current_state.copy()
        s[11] = max(0.0, s[11] - 0.5)  # reduce consecutive failures
        if SCROLL in self.target_action_sequence and self.current_step <= len(self.target_action_sequence):
            s[8] = min(1.0, s[8] + 0.5)
            s[3] = min(1.0, s[3] + 0.5)   # element becomes more visible
            s[0] = min(1.0, s[0] + 0.2)
            s[1] = min(1.0, s[1] + 0.1)
        if WAIT in self.target_action_sequence and self.current_step <= len(self.target_action_sequence):
            s[2] = 1.0
            s[6] = max(0.0, s[6] - 0.5)
            s[10] = min(1.0, s[10] + 0.1)
        if REFIND_ELEMENT in self.target_action_sequence and self.current_step <= len(self.target_action_sequence):
            s[5] = 0.0
            s[7] = 0.0
            s[3] = min(1.0, s[3] + 0.3)
            s[0] = min(1.0, s[0] + 0.3)
        if SEARCH_TEXT in self.target_action_sequence and self.current_step <= len(self.target_action_sequence):
            s[0] = min(1.0, s[0] + 0.2)
        if SEARCH_ARIA in self.target_action_sequence and self.current_step <= len(self.target_action_sequence):
            s[1] = min(1.0, s[1] + 0.2)
        self.current_state = s

    def get_all_scenarios(self) -> List[str]:
        return ["SIMPLE_WAIT", "TEXT_SEARCH_SUCCESS", "ARIA_SEARCH_SUCCESS",
                "SCROLL_THEN_SEARCH", "STALE_THEN_REFIND", "TEXT_FAIL_THEN_ARIA",
                "ARIA_FAIL_THEN_SCROLL", "MULTI_STEP_RECOVERY", "HARD_RECOVERY",
                "TERMINAL_FAILURE"]
