"""
NEXUS V0.2 — Environment for Neural Network Training

Extends V0.1 environment with synthetic overlapping data generation
for supervised learning. Features overlap intentionally to create
realistic classification challenges.
"""

import numpy as np
from typing import Tuple, List, Dict

from environment_v01 import (
    AutomationEnvironmentV01, AutomationState, ACTION_NAMES, NUM_ACTIONS, NUM_FEATURES,
    WAIT, SEARCH_TEXT, SEARCH_ARIA, SCROLL, REFIND_ELEMENT
)


class AutomationEnvironmentV02(AutomationEnvironmentV01):
    """
    V0.2 Environment extends V0.1 with noise injection for realistic data.

    Adds controlled noise to state features to create overlapping
    class distributions, making classification non-trivial.
    """

    def __init__(self, seed: int = 42, noise_level: float = 0.1):
        super().__init__(seed=seed)
        self.noise_level = noise_level

    def generate_noisy_state(self) -> Tuple[np.ndarray, int, str]:
        """
        Generate a state with added Gaussian noise.

        The noise creates feature overlap between action classes,
        making the classification problem realistic rather than
        trivially separable.
        """
        state, action, name = self.generate_state()
        # Add Gaussian noise and clip to [0, 1]
        noise = self.rng.randn(NUM_FEATURES) * self.noise_level
        noisy_state = np.clip(state + noise, 0.0, 1.0)
        return noisy_state, action, name

    def generate_dataset(self, n_samples: int, noise_level: float = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Generate a dataset with noise.

        Args:
            n_samples: Number of samples
            noise_level: Override noise level (uses self.noise_level if None)
        """
        if noise_level is not None:
            original = self.noise_level
            self.noise_level = noise_level

        states = np.zeros((n_samples, NUM_FEATURES))
        actions = np.zeros(n_samples, dtype=np.int32)
        names = []

        for i in range(n_samples):
            state, action, name = self.generate_noisy_state()
            states[i] = state
            actions[i] = action
            names.append(name)

        if noise_level is not None:
            self.noise_level = original

        return states, actions, names

    def generate_overlapping_dataset(self, n_samples: int) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Generate a dataset with higher noise for more overlap.

        This is used for the main V0.2 experiments where features
        should NOT be perfectly separable.
        """
        return self.generate_dataset(n_samples, noise_level=0.15)
