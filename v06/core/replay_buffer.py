"""BrowserClaw V0.6 - Replay Buffers

Standard uniform replay and Prioritized Experience Replay (PER) with sum-tree.
Scratch-built. No external ML frameworks.
"""

import numpy as np
from collections import deque


class ReplayBuffer:
    """Standard experience replay with FIFO eviction and uniform random sampling."""

    def __init__(self, capacity=10000, seed=42):
        self.buffer = deque(maxlen=capacity)
        self.rng = np.random.RandomState(seed)
        self.capacity = capacity

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state.copy(), action, reward, next_state.copy(), done))

    def sample(self, batch_size):
        n = min(batch_size, len(self.buffer))
        idx = self.rng.choice(len(self.buffer), n, replace=False)
        batch = [self.buffer[i] for i in idx]
        s = np.array([b[0] for b in batch])
        a = np.array([b[1] for b in batch])
        r = np.array([b[2] for b in batch])
        ns = np.array([b[3] for b in batch])
        d = np.array([b[4] for b in batch])
        return s, a, r, ns, d

    def __len__(self):
        return len(self.buffer)


class SumTree:
    """Sum-tree for O(log n) priority sampling."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = [None] * capacity
        self.size = 0
        self.ptr = 0

    def _propagate(self, idx, change):
        while idx > 0:
            idx = (idx - 1) // 2
            self.tree[idx] += change

    def update(self, data_idx, priority):
        tree_idx = data_idx + self.capacity - 1
        change = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        self._propagate(tree_idx, change)

    def add(self, priority, data):
        self.data[self.ptr] = data
        self.update(self.ptr, priority)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def get_leaf(self, value):
        idx = 0
        while idx < self.capacity - 1:
            left = 2 * idx + 1
            right = left + 1
            if value <= self.tree[left]:
                idx = left
            else:
                value -= self.tree[left]
                idx = right
        data_idx = idx - self.capacity + 1
        return data_idx, self.tree[idx], self.data[data_idx]

    @property
    def total(self):
        return self.tree[0]


class PrioritizedReplayBuffer:
    """Prioritized Experience Replay with proportional prioritization."""

    def __init__(self, capacity=10000, alpha=0.6, beta_start=0.4,
                 beta_frames=100000, eps=1e-6, seed=42):
        self.tree = SumTree(capacity)
        self.alpha = alpha
        self.beta = beta_start
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.eps = eps
        self.rng = np.random.RandomState(seed)
        self.frame = 0
        self.capacity = capacity

    def push(self, state, action, reward, next_state, done, td_error=None):
        if td_error is None:
            td_error = 1.0
        priority = (abs(td_error) + self.eps) ** self.alpha
        self.tree.add(priority, (state.copy(), action, reward, next_state.copy(), done))

    def sample(self, batch_size):
        self.beta = min(1.0, self.beta_start + self.frame *
                         (1.0 - self.beta_start) / self.beta_frames)
        indices, priorities, batch = [], [], []
        total = self.tree.total
        segment = total / batch_size
        for i in range(batch_size):
            lo = segment * i
            hi = segment * (i + 1)
            val = self.rng.uniform(lo, hi)
            didx, pri, data = self.tree.get_leaf(val)
            indices.append(didx)
            priorities.append(pri)
            batch.append(data)
        n = self.tree.size
        probs = np.array(priorities) / total
        weights = (n * probs) ** (-self.beta)
        weights /= weights.max()
        s = np.array([b[0] for b in batch])
        a = np.array([b[1] for b in batch])
        r = np.array([b[2] for b in batch])
        ns = np.array([b[3] for b in batch])
        d = np.array([b[4] for b in batch])
        return s, a, r, ns, d, indices, weights

    def update_priorities(self, indices, td_errors):
        for idx, te in zip(indices, td_errors):
            pri = (abs(te) + self.eps) ** self.alpha
            self.tree.update(idx, pri)

    def __len__(self):
        return self.tree.size
