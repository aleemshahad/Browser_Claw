"""BrowserClaw V0.7 — Replay Memory

Fixed-capacity circular buffer of transitions, ready for future offline
learning (the frozen V0.6 brain is NOT trained here; the buffer only stores
episodes so they can be replayed/analyzed later).

NumPy-only, no ML framework.
"""

from typing import List, Optional

import numpy as np

from ..environment.transition import Transition


class ReplayMemory:
    def __init__(self, capacity: int = 1000):
        self.capacity = int(capacity)
        self._data: List[Transition] = []

    def push(self, t: Transition):
        self._data.append(t)
        if len(self._data) > self.capacity:
            self._data = self._data[-self.capacity:]

    def __len__(self):
        return len(self._data)

    def clear(self):
        self._data = []

    def sample(self, batch_size: int) -> List[Transition]:
        if batch_size <= 0 or len(self._data) == 0:
            return []
        n = min(batch_size, len(self._data))
        idx = np.random.choice(len(self._data), size=n, replace=False)
        return [self._data[i] for i in idx]

    def state_matrix(self) -> Optional[np.ndarray]:
        if not self._data:
            return None
        return np.asarray([np.asarray(t.state).ravel() for t in self._data])