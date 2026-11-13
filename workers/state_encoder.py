"""Encode real Selenium observations into the frozen V0.6 13-feature state.

The frozen brain (models/browserclaw_brain_v06.json) was trained on a fixed
13-feature vector. This encoder maps observations produced by the real
SeleniumWorker onto exactly that feature order, using the same saturation
constants as the original encoder. It is read-only integration wiring: the
frozen model and its inference code are never modified.
"""

import time
from typing import Any, Dict, Optional

import numpy as np

# Feature order must match v07/brain/v06/loader.py FEATURE_NAMES.
# Saturation points match v07/brain/state_encoder.py.
MAX_ELEMENT_COUNT = 20
MAX_RETRIES = 10
MAX_TIME_ELAPSED_SEC = 60.0
MAX_CONSECUTIVE_FAILURES = 8

FEATURE_ORDER = [
    "text_similarity",
    "aria_similarity",
    "page_loaded",
    "element_visible",
    "element_count",
    "stale_error",
    "page_changed",
    "not_clickable",
    "scroll_position",
    "retry_count",
    "time_elapsed",
    "consecutive_failures",
    "element_type_match",
]


class SeleniumStateEncoder:
    """Maps a SeleniumWorker observation dict to the frozen 13-feature vector."""

    def __init__(self):
        self._episode_start = time.time()

    def reset_episode(self) -> None:
        self._episode_start = time.time()

    def encode(self, observation: Optional[Dict[str, Any]],
               retry_count: int = 0, consecutive_failures: int = 0) -> np.ndarray:
        obs = observation or {}

        ready_state = str(obs.get("ready_state") or "")
        if ready_state == "complete":
            page_loaded = 1.0
        elif ready_state == "interactive":
            page_loaded = 0.5
        else:
            page_loaded = 0.0

        try:
            time_elapsed = float(time.time() - self._episode_start)
        except Exception:
            time_elapsed = 0.0

        features = [
            float(np.clip(obs.get("text_similarity", 0.0) or 0.0, 0.0, 1.0)),
            float(np.clip(obs.get("aria_similarity", 0.0) or 0.0, 0.0, 1.0)),
            float(page_loaded),
            float(1.0 if obs.get("element_visible") else 0.0),
            float(np.clip((obs.get("element_count", 0) or 0) /
                          MAX_ELEMENT_COUNT, 0.0, 1.0)),
            float(1.0 if obs.get("stale_error") else 0.0),
            float(1.0 if obs.get("page_changed") else 0.0),
            float(1.0 if obs.get("not_clickable") else 0.0),
            float(np.clip(obs.get("scroll_position", 0.0) or 0.0, 0.0, 1.0)),
            float(np.clip((retry_count or 0) / MAX_RETRIES, 0.0, 1.0)),
            float(np.clip(time_elapsed / MAX_TIME_ELAPSED_SEC, 0.0, 1.0)),
            float(np.clip((consecutive_failures or 0) / MAX_CONSECUTIVE_FAILURES, 0.0, 1.0)),
            float(np.clip(obs.get("element_type_match", 0.0) or 0.0, 0.0, 1.0)),
        ]

        arr = np.asarray(features, dtype=np.float64)
        if arr.shape[0] != 13:
            raise ValueError(f"encoder produced {arr.shape[0]} features, expected 13")
        return arr

    @staticmethod
    def describe(vector: np.ndarray) -> Dict[str, float]:
        return {name: float(value)
                for name, value in zip(FEATURE_ORDER, np.asarray(vector).flatten())}
