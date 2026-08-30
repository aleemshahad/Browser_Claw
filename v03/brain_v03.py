"""
NEXUS V0.3 — Contextual Bandit RL Brain

Replaces supervised learning with reward-based learning.
The agent uses epsilon-greedy exploration to discover good actions.

Architecture: Same 8→24→5 neural network from V0.2
Training: Reward-weighted cross-entropy (simplified policy gradient)

NO correct action labels are used during training.
The agent only sees: state → action → reward.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'v02'))

from neural_network_v02 import NeuralNetworkV02, cross_entropy_loss, relu_derivative


class RLBrainV03:
    """
    Reinforcement learning brain using contextual bandit approach.

    Uses a neural network to approximate Q-values (expected reward)
    for each action given a state. Trained with reward-weighted
    cross-entropy loss (a simplified REINFORCE approach).

    Epsilon-greedy exploration:
        - Start: epsilon = 1.0 (fully random)
        - End: epsilon = 0.05 (mostly greedy)
        - Decay: configurable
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
        self.training_history: List[dict] = []

    def select_action(self, state: np.ndarray) -> int:
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Current state array (8,)

        Returns:
            Selected action index
        """
        if self.rng.random() < self.epsilon:
            # Explore: random action
            return self.rng.randint(0, self.nn.output_size)
        else:
            # Exploit: best action from network
            q_values = self.nn.forward(state.reshape(1, -1)).flatten()
            return int(np.argmax(q_values))

    def update(self, state: np.ndarray, action: int, reward: float) -> float:
        """
        Update the network using reward-weighted cross-entropy.

        The idea: treat the network output as action probabilities.
        If the action got high reward, push its probability up.
        If low reward, push it down.

        This is a simplified policy gradient approach.

        Args:
            state: State array
            action: Action taken
            reward: Reward received

        Returns:
            Loss value
        """
        # Forward pass
        probs = self.nn.forward(state.reshape(1, -1))  # (1, 5)
        probs = probs.flatten()  # (5,)

        # Create target distribution: boost the taken action proportionally to reward
        # target = uniform baseline + reward boost for taken action
        n_actions = self.nn.output_size
        baseline = (1.0 - reward) / (n_actions - 1) if reward < 1.0 else 0.0
        target = np.full(n_actions, baseline)
        target[action] = reward
        target = np.clip(target, 1e-8, 1.0)
        target = target / np.sum(target)  # normalize

        # Compute loss: cross-entropy between target and predicted
        clipped = np.clip(probs, 1e-12, 1.0 - 1e-12)
        loss = -np.sum(target * np.log(clipped))

        # Backward pass using the target distribution
        # dL/dZ2 = probs - target (similar to standard cross-entropy gradient)
        batch_size = 1
        A1 = self.nn.cache['A1']
        Z1 = self.nn.cache['Z1']
        X = self.nn.cache['X']

        dZ2 = (probs - target).reshape(1, -1) / batch_size
        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0)
        dA1 = dZ2 @ self.nn.W2.T
        dZ1 = dA1 * relu_derivative(Z1)
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0)

        # Update
        self.nn.update({'W1': dW1, 'b1': db1, 'W2': dW2, 'b2': db2}, self.learning_rate)

        # Decay epsilon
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
        """Current exploration rate."""
        return self.epsilon

    def count_parameters(self) -> int:
        """Total network parameters."""
        return self.nn.count_parameters()