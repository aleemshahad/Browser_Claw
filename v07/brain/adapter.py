"""BrowserClaw V0.7 — Brain Adapter

Wraps the frozen V0.6 brain (v07/brain/v06) behind the interface the rest of
V0.7 uses. The frozen model is NOT modified: this only adds latency tracking
and a stable decide() contract, leaving V0.6 weights/architecture untouched.

Interface:
    BrainAdapter.load(model_path)
    BrainAdapter.decide(state_vector) -> (action_index, q_values)
    BrainAdapter.action_name(index) -> str
"""

import time
from typing import Dict, Optional, Tuple

import numpy as np

from .v06.inference import V06Brain
from .v06.loader import get_default_model_path, NUM_FEATURES


class BrainAdapter:
    """Inference-only brain adapter over the frozen V0.6 Dueling DQN."""

    def __init__(self):
        self._brain = V06Brain()
        self.loaded = False

    def load(self, model_path: Optional[str] = None) -> "BrainAdapter":
        if model_path is None:
            model_path = get_default_model_path()
        self._brain.load(model_path)
        self.loaded = True
        return self

    def decide(self, state: "np.ndarray") -> Tuple[int, Dict[str, float]]:
        """Decide an action from a 13-feature state vector.

        Returns:
            (action_index, {action_name: q_value})
        """
        state = np.asarray(state, dtype=np.float64).reshape(-1)
        if state.shape[0] != NUM_FEATURES:
            raise ValueError(
                f"Brain expects {NUM_FEATURES} features, got {state.shape[0]}"
            )
        return self._brain.decide(state)

    @staticmethod
    def action_name(index: int) -> str:
        return V06Brain.action_name(index)

    @property
    def model_path(self):
        return self._brain.model_path

    @property
    def n_parameters(self) -> int:
        return self._brain.n_parameters

    @property
    def inference_count(self) -> int:
        return self._brain.inference_count

    @property
    def avg_latency_ms(self) -> float:
        return self._brain.avg_latency_ms

    def __repr__(self):
        s = "loaded" if self.loaded else "not loaded"
        return (f"BrainAdapter({s}, params={self.n_parameters}, "
                f"inferences={self.inference_count}, "
                f"avg_latency={self.avg_latency_ms:.4f}ms)")