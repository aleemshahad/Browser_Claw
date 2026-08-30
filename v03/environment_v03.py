"""
NEXUS V0.3 — RL Environment

Environment that provides rewards instead of labels.
The agent must discover good actions through reward signals.

Reward structure:
  Correct action: +1.0
  Wrong action:  0.0
"""

import numpy as np
from typing import Tuple, List, Dict, Optional

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'v01'))

from environment_v01 import (
    AutomationEnvironmentV01, AutomationState, ACTION_NAMES, NUM_ACTIONS, NUM_FEATURES,
    WAIT, SEARCH_TEXT, SEARCH_ARIA, SCROLL, REFIND_ELEMENT
)


class RLEnvironmentV03(AutomationEnvironmentV01):
    """
    RL Environment that returns rewards instead of correct action labels.

    The agent observes a state, takes an action, and receives a reward.
    Reward is +1.0 for correct action, 0.0 otherwise.
    """

    def __init__(self, seed: int = 42, noise_level: float = 0.15):
        super().__init__(seed=seed)
        self.noise_level = noise_level
        self.current_correct_action: Optional[int] = None

    def step(self, state: np.ndarray, action: int) -> Tuple[float, bool, int]:
        """
        Take an action in the current state.

        Args:
            state: Current state array
            action: Action taken by agent

        Returns:
            reward: +1.0 if correct, 0.0 otherwise
            done: Always True (single-step)
            correct_action: The correct action (for evaluation only, NOT for training)
        """
        if self.current_correct_action is None:
            raise RuntimeError("Must call reset() or generate_state() before step()")

        reward = 1.0 if action == self.current_correct_action else 0.0
        return reward, True, self.current_correct_action

    def reset(self) -> Tuple[np.ndarray, str]:
        """
        Generate a new state (with noise if configured).

        Returns:
            state: Noisy state array
            scenario_name: Name of the scenario
        """
        state, correct_action, name = self.generate_state()

        # Add noise
        if self.noise_level > 0:
            noise = self.rng.randn(NUM_FEATURES) * self.noise_level
            state = np.clip(state + noise, 0.0, 1.0)

        self.current_correct_action = correct_action
        return state, name

    def generate_episode_batch(self, n_episodes: int) -> List[Tuple[np.ndarray, int, str]]:
        """
        Generate a batch of (state, correct_action, name) tuples.
        Used only for evaluation, NOT for training.
        """
        results = []
        for _ in range(n_episodes):
            state, name = self.reset()
            results.append((state.copy(), self.current_correct_action, name))
        return results

    def get_reward_distribution(self, actions: np.ndarray, rewards: np.ndarray) -> Dict[str, float]:
        """Get average reward per action."""
        dist = {}
        for a in range(NUM_ACTIONS):
            mask = actions == a
            if np.sum(mask) > 0:
                dist[ACTION_NAMES[a]] = round(float(np.mean(rewards[mask])), 4)
            else:
                dist[ACTION_NAMES[a]] = 0.0
        return dist
