"""
NEXUS V0.4 — Tabular Q-Learning

Implements Q-learning from scratch with discretized state space.
NO external RL libraries.

State: 13 features x 5 bins each = theoretical 5^13 states
Actions: 5
Q-table: dict mapping (discretized_state, action) -> Q-value
"""

import numpy as np
from typing import Dict, Tuple, List, Optional
from collections import defaultdict

from environment_v04 import (
    MultiStepEnvironmentV04, ACTION_NAMES, NUM_ACTIONS,
    NUM_EXTENDED_FEATURES, MAX_STEPS,
    WAIT, SEARCH_TEXT, SEARCH_ARIA, SCROLL, REFIND_ELEMENT
)


class QLearningAgentV04:
    """
    Tabular Q-Learning agent with discretized state space.
    """

    def __init__(
        self,
        n_bins: int = 5,
        n_features: int = NUM_EXTENDED_FEATURES,
        n_actions: int = NUM_ACTIONS,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        learning_rate: float = 0.1,
        seed: int = 42
    ):
        self.n_bins = n_bins
        self.n_features = n_features
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.learning_rate = learning_rate
        self.rng = np.random.RandomState(seed)
        self.epsilon = epsilon_start

        # Q-table: (state_key, action) -> Q-value
        self.q_table: Dict[Tuple, float] = defaultdict(float)
        self.visited_states: set = set()

    def discretize(self, state: np.ndarray) -> Tuple[int, ...]:
        """Discretize continuous state into bin indices."""
        bins = tuple(int(np.clip(np.floor(s * self.n_bins), 0, self.n_bins - 1)) for s in state)
        return bins

    def get_q_values(self, state_key: Tuple) -> np.ndarray:
        """Get Q-values for all actions in a state."""
        return np.array([self.q_table[(state_key, a)] for a in range(self.n_actions)])

    def select_action(self, state: np.ndarray) -> int:
        """Epsilon-greedy action selection."""
        if self.rng.random() < self.epsilon:
            return self.rng.randint(0, self.n_actions)
        state_key = self.discretize(state)
        q_values = self.get_q_values(state_key)
        return int(np.argmax(q_values))

    def greedy_action(self, state: np.ndarray) -> int:
        """Greedy action (no exploration)."""
        state_key = self.discretize(state)
        q_values = self.get_q_values(state_key)
        return int(np.argmax(q_values))

    def update(self, state: np.ndarray, action: int, reward: float,
               next_state: np.ndarray, done: bool) -> float:
        """Q-learning update."""
        s_key = self.discretize(state)
        ns_key = self.discretize(next_state)

        current_q = self.q_table[(s_key, action)]

        if done:
            target = reward
        else:
            next_q_values = self.get_q_values(ns_key)
            target = reward + self.gamma * np.max(next_q_values)

        td_error = target - current_q
        self.q_table[(s_key, action)] += self.learning_rate * td_error

        self.visited_states.add(s_key)

        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return abs(td_error)

    def state_coverage(self) -> int:
        return len(self.visited_states)

    def table_size(self) -> int:
        return len(self.q_table)
