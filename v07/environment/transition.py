"""BrowserClaw V0.7 — Transition

A single (state, action, reward, next_state) step record shared between the
environment, the memory, and the decision log. Plain data, no behaviour.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class Transition:
    step: int
    state: Any                       # np.ndarray (13,)
    action_index: int
    action_name: str
    q_values: Dict[str, float] = field(default_factory=dict)
    reward: float = 0.0
    next_state: Optional[Any] = None # np.ndarray (13,)
    terminal: bool = False
    success: bool = False
    latency_observe_ms: float = 0.0
    latency_encode_ms: float = 0.0
    latency_decide_ms: float = 0.0
    latency_execute_ms: float = 0.0
    evidence: Dict[str, Any] = field(default_factory=dict)

    # Reward accounting (dump of the reward engine decision)
    reward_breakdown: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "step": self.step,
            "action_index": self.action_index,
            "action_name": self.action_name,
            "q_values": {k: round(v, 4) for k, v in self.q_values.items()},
            "reward": round(self.reward, 4),
            "reward_breakdown": self.reward_breakdown,
            "terminal": self.terminal,
            "success": self.success,
            "latency_ms": {
                "observe": round(self.latency_observe_ms, 4),
                "encode": round(self.latency_encode_ms, 4),
                "decide": round(self.latency_decide_ms, 4),
                "execute": round(self.latency_execute_ms, 4),
            },
            "state": [round(float(v), 4) for v in np.asarray(self.state).ravel()],
            "evidence": self.evidence,
        }