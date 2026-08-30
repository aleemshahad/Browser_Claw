"""
NEXUS V0.1 — Basic Decision Brain

A simple rule-based baseline decision system.
This establishes the baseline behavior before any learning is introduced.

The brain uses hand-crafted heuristic rules to select actions
based on the state features. This serves as the foundation for
comparing against learned policies in later versions.
"""

import numpy as np
from typing import Tuple, Dict
from environment_v01 import (
    AutomationState, ACTION_NAMES, NUM_ACTIONS, NUM_FEATURES,
    WAIT, SEARCH_TEXT, SEARCH_ARIA, SCROLL, REFIND_ELEMENT
)


class BaselineBrainV01:
    """
    Rule-based baseline decision system.

    Uses hand-crafted heuristic rules to select actions based on state features.
    No learning occurs — this is purely deterministic baseline behavior.
    """

    def __init__(self):
        self.name = "BaselineBrainV01"
        self.decision_log: list = []

    def decide(self, state: np.ndarray) -> int:
        """
        Select an action based on heuristic rules.

        Priority rules (highest to lowest):
        1. Stale error -> REFIND_ELEMENT
        2. Page not loaded -> WAIT
        3. Page changed -> WAIT
        4. Not clickable -> WAIT
        5. Element not visible -> SCROLL
        6. High text similarity -> SEARCH_TEXT
        7. High ARIA similarity -> SEARCH_ARIA
        8. Default -> WAIT
        """
        text_sim = state[0]
        aria_sim = state[1]
        page_loaded = state[2]
        element_visible = state[3]
        element_count = state[4]
        stale_error = state[5]
        page_changed = state[6]
        not_clickable = state[7]

        # Rule 1: Stale element -> refind
        if stale_error > 0.5:
            action = REFIND_ELEMENT
        # Rule 2: Page not loaded -> wait
        elif page_loaded < 0.5:
            action = WAIT
        # Rule 3: Page changed -> wait
        elif page_changed > 0.5:
            action = WAIT
        # Rule 4: Not clickable -> wait
        elif not_clickable > 0.5:
            action = WAIT
        # Rule 5: Element not visible -> scroll
        elif element_visible < 0.5:
            action = SCROLL
        # Rule 6: Good text match -> search by text
        elif text_sim > 0.6 and text_sim >= aria_sim:
            action = SEARCH_TEXT
        # Rule 7: Good ARIA match -> search by ARIA
        elif aria_sim > 0.6:
            action = SEARCH_ARIA
        # Default: wait
        else:
            action = WAIT

        self.decision_log.append((state.copy(), action))
        return action

    def decide_batch(self, states: np.ndarray) -> np.ndarray:
        """
        Decide actions for a batch of states.

        Returns:
            actions: array of action indices
        """
        actions = np.zeros(len(states), dtype=np.int32)
        for i, state in enumerate(states):
            actions[i] = self.decide(state)
        return actions

    def reset(self) -> None:
        """Clear decision log."""
        self.decision_log = []


class RandomBrainV01:
    """
    Random decision baseline.
    Selects actions uniformly at random.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)
        self.name = "RandomBrainV01"

    def decide(self, state: np.ndarray) -> int:
        """Select a random action."""
        return self.rng.randint(0, NUM_ACTIONS)

    def decide_batch(self, states: np.ndarray) -> np.ndarray:
        """Select random actions for a batch."""
        return self.rng.randint(0, NUM_ACTIONS, size=len(states))


def compute_accuracy(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute classification accuracy."""
    if len(predictions) != len(targets):
        raise ValueError("Predictions and targets must have same length")
    return float(np.mean(predictions == targets))


def compute_per_action_accuracy(
    predictions: np.ndarray,
    targets: np.ndarray,
    num_actions: int = NUM_ACTIONS
) -> Dict[str, float]:
    """Compute accuracy broken down by action class."""
    per_action = {}
    for a in range(num_actions):
        mask = targets == a
        if np.sum(mask) > 0:
            acc = float(np.mean(predictions[mask] == targets[mask]))
        else:
            acc = 0.0
        per_action[ACTION_NAMES[a]] = acc
    return per_action


def compute_action_distribution(predictions: np.ndarray) -> Dict[str, int]:
    """Compute the distribution of predicted actions."""
    distribution = {name: 0 for name in ACTION_NAMES}
    for a in predictions:
        distribution[ACTION_NAMES[int(a)]] += 1
    return distribution
