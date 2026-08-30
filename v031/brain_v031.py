"""
NEXUS V0.3.1 — Balanced Reward RL Brain

Improved version of V0.3 brain with:
- Negative reward for wrong actions (-0.5 instead of 0.0)
- Stronger gradient signal for incorrect behavior
- Same architecture: 8->24->5 neural network
- Epsilon-greedy exploration

The key insight: reward {correct: +1.0, wrong: -0.5} creates a 3x
reward gap that strongly pushes the network away from wrong actions.
This fixes the action imbalance seen in V0.3.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'v02'))

from neural_network_v02 import NeuralNetworkV02, relu_derivative


class RLBrainV031:
    """
    Balanced reward RL brain.

    Key difference from V0.3:
    - Reward +1.0 for correct action
    - Reward -0.5 for wrong action
    - This creates a 3x gap in reward signal
    - Stronger push away from wrong actions
    """

    def __init__(
        self,
        input_size: int = 8,
        hidden_size: int = 24,
        output_size: int = 5,
        seed: int = 42,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        learning_rate: float = 0.01
    ):
        self.rng = np.random.RandomState(seed)
        self.nn = NeuralNetworkV02(input_size, hidden_size, output_size, seed=seed)
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.learning_rate = learning_rate
        self.epsilon = epsilon_start

    def select_action(self, state: np.ndarray) -> int:
        """Select action using epsilon-greedy policy."""
        if self.rng.random() < self.epsilon:
            return self.rng.randint(0, self.nn.output_size)
        else:
            q_values = self.nn.forward(state.reshape(1, -1)).flatten()
            return int(np.argmax(q_values))

    def update(self, state: np.ndarray, action: int, reward: float) -> float:
        """
        Update with balanced reward signal.

        Correct: +1.0 -> target concentrates on taken action
        Wrong:   -0.5 -> target pushes away from taken action
        """
        # Normalize reward to [0, 1] range
        normalized_reward = (reward + 0.5) / 1.5  # -0.5->0.0, +1.0->1.0

        # Forward pass
        probs = self.nn.forward(state.reshape(1, -1)).flatten()

        # Target distribution based on normalized reward
        n_actions = self.nn.output_size
        if normalized_reward > 0.5:
            # Correct action: concentrate target on taken action
            target = np.full(n_actions, (1.0 - normalized_reward) / (n_actions - 1))
            target[action] = normalized_reward
        else:
            # Wrong action: distribute reward away from taken action
            # Give the taken action a low target probability
            low_prob = 0.02  # small but non-zero
            remaining = (1.0 - low_prob) / (n_actions - 1)
            target = np.full(n_actions, remaining)
            target[action] = low_prob

        target = np.clip(target, 1e-8, 1.0)
        target = target / np.sum(target)

        # Loss
        clipped = np.clip(probs, 1e-12, 1.0 - 1e-12)
        loss = -np.sum(target * np.log(clipped))

        # Manual backward
        A1 = self.nn.cache['A1']
        Z1 = self.nn.cache['Z1']
        X = self.nn.cache['X']

        dZ2 = (probs - target).reshape(1, -1)
        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0)
        dA1 = dZ2 @ self.nn.W2.T
        dZ1 = dA1 * relu_derivative(Z1)
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0)

        self.nn.update({'W1': dW1, 'b1': db1, 'W2': dW2, 'b2': db2}, self.learning_rate)
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return float(loss)

    def predict(self, state: np.ndarray) -> int:
        """Predict best action (no exploration)."""
        q_values = self.nn.forward(state.reshape(1, -1)).flatten()
        return int(np.argmax(q_values))

    def predict_batch(self, states: np.ndarray) -> np.ndarray:
        """Predict actions for a batch of states."""
        probs = self.nn.forward(states)
        return np.argmax(probs, axis=1)

    def get_epsilon(self) -> float:
        return self.epsilon

    def count_parameters(self) -> int:
        return self.nn.count_parameters()
