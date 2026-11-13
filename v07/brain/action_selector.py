"""BrowserClaw V0.7 — Action Selector

Validates and inspects the brain's decision before it is executed.
Keeps the raw argmax decision untouched (the brain is frozen), but adds:
  - safety: reject out-of-range indices
  - top-k listing for logging
  - a human-readable decision record
"""

from typing import Dict, List, Tuple

import numpy as np

from .v06.loader import ACTION_NAMES, NUM_ACTIONS


class ActionSelector:
    """Wraps a brain decision with validation and explanation helpers."""

    def __init__(self):
        self.last_q: Dict[str, float] = {}
        self.last_action: int = -1

    def select(self, action_index: int, q_values: Dict[str, float]) -> int:
        if not (0 <= action_index < NUM_ACTIONS):
            raise ValueError(f"Action selector rejected invalid index {action_index}")
        self.last_action = action_index
        self.last_q = dict(q_values)
        return action_index

    def top_k(self, k: int = 3) -> List[Tuple[str, float, int]]:
        ranked = sorted(self.last_q.items(), key=lambda kv: kv[1], reverse=True)
        return [(name, value, ACTION_NAMES.index(name)) for name, value in ranked[:k]]

    def argmax_safe(self, q: np.ndarray) -> int:
        if q.size == 0:
            return 0
        return int(np.argmax(q))