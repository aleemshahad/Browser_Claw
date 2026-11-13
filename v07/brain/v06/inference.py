"""BrowserClaw V0.6 — Inference Wrapper for V0.7

Wraps the frozen V0.6 brain for clean inference in the V0.7 browser loop.
No learning. No training. Only decide(state) -> action.

Usage:
    brain = V06Brain()
    brain.load()
    action, q_values = brain.decide(state_vector)  # state_vector: np.array(13,)
"""

import time
import numpy as np
from .model import DuelingQNetwork
from .loader import (
    load_model, get_default_model_path, normalize_state,
    ACTION_NAMES, NUM_ACTIONS, FEATURE_NAMES, NUM_FEATURES
)


class V06Brain:
    """Frozen V0.6 Dueling Double DQN brain.

    Interface:
        load(model_path)  — load weights
        decide(state)     — (action_index, q_values_dict)
        decide_greedy(state) — action_index only
        action_name(idx)  — string name
    """

    def __init__(self):
        self.network: DuelingQNetwork = None
        self.loaded = False
        self.model_path = None
        self._inference_count = 0
        self._total_latency_ms = 0.0

    def load(self, model_path: str = None) -> 'V06Brain':
        """Load the frozen V0.6 model.

        Args:
            model_path: Path to browserclaw_brain_v06.json. Uses default if None.

        Returns:
            self (for chaining)
        """
        if model_path is None:
            model_path = get_default_model_path()
        self.model_path = model_path
        self.network = load_model(model_path)
        self.loaded = True
        self._inference_count = 0
        self._total_latency_ms = 0.0
        return self

    def decide(self, state: np.ndarray) -> tuple:
        """Decide an action given a 13-feature state vector.

        Args:
            state: np.ndarray of shape (13,) with values in [0, 1]

        Returns:
            (action_index: int, q_values: dict)
            q_values maps action names to Q-value floats.
        """
        if not self.loaded:
            raise RuntimeError("Brain not loaded. Call load() first.")

        # Normalize and reshape for batch inference
        normalized = normalize_state(state)
        input_arr = normalized.reshape(1, -1)

        t0 = time.perf_counter()
        q = self.network.forward(input_arr).flatten()
        latency = (time.perf_counter() - t0) * 1000.0

        self._inference_count += 1
        self._total_latency_ms += latency

        action = int(np.argmax(q))
        q_dict = {name: float(q[i]) for i, name in enumerate(ACTION_NAMES)}
        return action, q_dict

    def decide_greedy(self, state: np.ndarray) -> int:
        """Return action index only (fastest path)."""
        if not self.loaded:
            raise RuntimeError("Brain not loaded. Call load() first.")
        normalized = normalize_state(state)
        input_arr = normalized.reshape(1, -1)
        q = self.network.forward(input_arr).flatten()
        return int(np.argmax(q))

    @staticmethod
    def action_name(idx: int) -> str:
        """Convert action index to name."""
        if 0 <= idx < NUM_ACTIONS:
            return ACTION_NAMES[idx]
        return "UNKNOWN"

    @staticmethod
    def action_index(name: str) -> int:
        """Convert action name to index."""
        name = name.upper()
        if name in ACTION_NAMES:
            return ACTION_NAMES.index(name)
        raise ValueError(f"Unknown action: {name}")

    @property
    def inference_count(self) -> int:
        return self._inference_count

    @property
    def avg_latency_ms(self) -> float:
        if self._inference_count == 0:
            return 0.0
        return self._total_latency_ms / self._inference_count

    @property
    def n_parameters(self) -> int:
        if self.network:
            return self.network.count_parameters()
        return 0

    def __repr__(self):
        status = "loaded" if self.loaded else "not loaded"
        return (f"V06Brain({status}, params={self.n_parameters}, "
                f"inferences={self._inference_count}, "
                f"avg_latency={self.avg_latency_ms:.4f}ms)")
