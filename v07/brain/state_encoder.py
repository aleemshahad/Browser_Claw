"""BrowserClaw V0.7 — State Encoder

Encodes (browser observation, element evidence, mission context) into the
exact 13-feature vector the frozen V0.6 brain was trained on.

Feature order MUST match v07/brain/v06/loader.py FEATURE_NAMES:
    text_similarity, aria_similarity, page_loaded, element_visible,
    element_count, stale_error, page_changed, not_clickable,
    scroll_position, retry_count, time_elapsed, consecutive_failures,
    element_type_match
"""

from typing import Any

import numpy as np

from ..browser.adapter import BrowserState, ActionContext
from ..browser.element_detector import ElementEvidence

# Saturation points used to normalize counts and episode bookkeeping
MAX_ELEMENT_COUNT = 20
MAX_RETRIES = 10
MAX_TIME_ELAPSED_SEC = 60.0
MAX_CONSECUTIVE_FAILURES = 8


class StateEncoder:
    """Maps observation + evidence + context to the frozen 13-feature state."""

    def encode(self, state: BrowserState, evidence: ElementEvidence,
               context: ActionContext) -> "np.ndarray":
        # Weighted text similarity: prefer actual fuzzy match of the real
        # best candidate text when available, otherwise fall back to a scan
        # of page title.
        text_sim = evidence.text_similarity
        if text_sim <= 0.0 and context and context.target_text:
            title = (state.title or "").strip()
            if title and context.target_text.lower() in title.lower():
                text_sim = 0.5

        aria_sim = evidence.aria_similarity

        features = [
            float(np.clip(text_sim, 0.0, 1.0)),
            float(np.clip(aria_sim, 0.0, 1.0)),
            float(1.0 if state.page_loaded else 0.0),
            float(1.0 if state.element_visible else 0.0),
            float(np.clip(evidence.candidate_count / MAX_ELEMENT_COUNT, 0.0, 1.0)),
            float(1.0 if state.stale_error_occurred else 0.0),
            float(1.0 if state.page_changed else 0.0),
            float(1.0 if state.not_clickable else 0.0),
            float(np.clip(state.scroll_position, 0.0, 1.0)),
            float(np.clip(state.retry_count / MAX_RETRIES, 0.0, 1.0)),
            float(np.clip(state.time_elapsed / MAX_TIME_ELAPSED_SEC, 0.0, 1.0)),
            float(np.clip(state.consecutive_failures / MAX_CONSECUTIVE_FAILURES, 0.0, 1.0)),
            float(evidence.element_type_match),
        ]
        arr = np.asarray(features, dtype=np.float64)
        if arr.shape[0] != 13:
            raise ValueError(f"Encoder produced {arr.shape[0]} features, expected 13")
        return arr

    @staticmethod
    def describe(vector: "np.ndarray") -> dict:
        names = [
            "text_similarity", "aria_similarity", "page_loaded", "element_visible",
            "element_count", "stale_error", "page_changed", "not_clickable",
            "scroll_position", "retry_count", "time_elapsed",
            "consecutive_failures", "element_type_match",
        ]
        return {n: round(float(v), 4) for n, v in zip(names, vector)}