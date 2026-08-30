"""NEXUS V0.5 Replay Buffer

Stores and samples (state, action, reward, next_state, done) tuples.
Fixed capacity with random mini-batch sampling.
Deterministic seeded behavior."""

import numpy as np
from collections import deque

class ReplayBuffer:
    def __init__(self, capacity=10000, seed=42):
        self.buffer = deque(maxlen=capacity)
        self.rng = np.random.RandomState(seed)
        self.capacity = capacity

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state.copy(), action, reward, next_state.copy(), done))

    def sample(self, batch_size):
        indices = self.rng.choice(len(self.buffer), min(batch_size, len(self.buffer)), replace=False)
        batch = [self.buffer[i] for i in indices]
        states = np.array([b[0] for b in batch])
        actions = np.array([b[1] for b in batch])
        rewards = np.array([b[2] for b in batch])
        next_states = np.array([b[3] for b in batch])
        dones = np.array([b[4] for b in batch])
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)
