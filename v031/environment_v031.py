"""
NEXUS V0.3.1 — RL Environment with Balanced Rewards

Key change from V0.3:
  Correct action: +1.0
  Wrong action:   -0.5
"""

import numpy as np
from typing import Tuple, List, Dict, Optional

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'v01'))

from environment_v01 import (
    AutomationEnvironmentV01, ACTION_NAMES, NUM_ACTIONS, NUM_FEATURES
)


class RLEnvironmentV031(AutomationEnvironmentV01):
    """
    RL Environment with balanced reward signal.
    """

    REWARD_CORRECT = 1.0
    REWARD_WRONG = -0.5

    def __init__(self, seed: int = 42, noise_level: float = 0.15):
        super().__init__(seed=seed)
        self.noise_level = noise_level
        self.current_correct_action: Optional[int] = None

    def step(self, state: np.ndarray, action: int) -> Tuple[float, bool, int]:
        """Return balanced reward."""
        if self.current_correct_action is None:
            raise RuntimeError("Must call reset() before step()")
        reward = self.REWARD_CORRECT if action == self.current_correct_action else self.REWARD_WRONG
        return reward, True, self.current_correct_action

    def reset(self) -> Tuple[np.ndarray, str]:
        state, correct_action, name = self.generate_state()
        if self.noise_level > 0:
            noise = self.rng.randn(NUM_FEATURES) * self.noise_level
            state = np.clip(state + noise, 0.0, 1.0)
        self.current_correct_action = correct_action
        return state, name

    def generate_episode_batch(self, n_episodes: int) -> List[Tuple[np.ndarray, int, str]]:
        results = []
        for _ in range(n_episodes):
            state, name = self.reset()
            results.append((state.copy(), self.current_correct_action, name))
        return results
