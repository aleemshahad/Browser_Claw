"""BrowserClaw V0.7 — Experience Record

A normalized record of one completed step + its outcome, for audit files.
Distinct from Transition (loop-internal) in that experiences are the
persistent, JSON-serializable form used by reports/offline replay.
"""

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class Experience:
    task_id: str
    step: int
    state: Any                       # np.ndarray (13,)
    action_index: int
    action_name: str
    q_values: Dict[str, float] = field(default_factory=dict)
    reward: float = 0.0
    next_state: Any = None
    terminal: bool = False
    success: bool = False
    outcome: str = ""                # e.g. "goal_met", "failed", "stale", "progress"
    latencies_ms: Dict[str, float] = field(default_factory=dict)
    feature_breakdown: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        import numpy as np
        return {
            "task_id": self.task_id,
            "step": self.step,
            "state": [round(float(v), 4) for v in np.asarray(self.state).ravel()],
            "action_index": self.action_index,
            "action_name": self.action_name,
            "q_values": self.q_values,
            "reward": round(self.reward, 4),
            "terminal": self.terminal,
            "success": self.success,
            "outcome": self.outcome,
            "latencies_ms": self.latencies_ms,
            "feature_breakdown": self.feature_breakdown,
        }