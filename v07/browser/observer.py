"""BrowserClaw V0.7 — State Observer

Maps raw BrowserState from the adapter into the 13-feature state vector
that the V0.6 brain expects. This is the bridge between browser reality
and the brain's input space.

CRITICAL DESIGN RULE:
  Do NOT invent arbitrary new features.
  Map existing browser signals to the V0.6 feature set.
  Document every feature mapping.

Feature Mapping Table:
  Index | V0.6 Feature         | Browser Signal Source           | Normalization
  -------|----------------------|-------------------------------|--------------
  0      | text_similarity      | fuzzy match target_text vs    | 0-1 (ratio)
  1      | aria_similarity      | fuzzy match target_aria vs    | 0-1 (ratio)
  2      | page_loaded          | document.readyState           | 0.0 or 1.0
  3      | element_visible      | viewport intersection check   | 0.0 or 1.0
  4      | element_count        | matching elements / max(1,N)  | 0-1 (clamped)
  5      | stale_error          | stale exception flag         | 0.0 or 1.0
  6      | page_changed         | DOM mutation detection        | 0.0 or 1.0
  7      | not_clickable        | pointer-events/disabled       | 0.0 or 1.0
  8      | scroll_position      | scrollY / (docH - winH)      | 0-1 (clamped)
  9      | retry_count          | episode retries / max_retries | 0-1 (clamped)
  10     | time_elapsed         | elapsed / max_time            | 0-1 (clamped)
  11     | consecutive_failures | fails / max_fails             | 0-1 (clamped)
  12     | element_type_match   | tag name match                | 0.0 or 1.0
"""

import numpy as np
from difflib import SequenceMatcher
from .adapter import BrowserState
from ..brain.v06.loader import NUM_FEATURES, normalize_state

# Normalization constants
MAX_RETRIES = 10.0
MAX_TIME_ELAPSED = 60.0    # seconds
MAX_CONSECUTIVE_FAILURES = 5.0
MAX_ELEMENT_COUNT = 20.0


def _fuzzy_similarity(haystack: str, needle: str) -> float:
    """Compute fuzzy string similarity between 0 and 1."""
    if not needle or not haystack:
        return 0.0
    return SequenceMatcher(None, haystack.lower(), needle.lower()).ratio()


def _get_text_similarity(state: BrowserState, context) -> float:
    """Feature 0: text_similarity.

    How well the page text content matches the target text.
    Computed via fuzzy matching over the page's visible text.

    Range: 0.0 (no match) to 1.0 (exact match)
    """
    if not context or not context.target_text:
        return 0.0
    if not state.title and not state.url:
        return 0.0

    # Use page title as a proxy for text content (lightweight)
    best = _fuzzy_similarity(state.title, context.target_text)
    return min(1.0, best)


def _get_aria_similarity(state: BrowserState, context) -> float:
    """Feature 1: aria_similarity.

    How well the ARIA labels on the page match the target.
    In real browsers, this would query ARIA attributes.

    Range: 0.0 (no match) to 1.0 (exact match)
    """
    if not context or not context.target_aria_label:
        return 0.0
    # In real implementation, scan DOM ARIA labels
    # For now, use the last search result if available
    if state.text_search_result:
        found_text = state.text_search_result.get('text', '')
        return min(1.0, _fuzzy_similarity(found_text, context.target_aria_label))
    return 0.0


def _get_page_loaded(state: BrowserState) -> float:
    """Feature 2: page_loaded.

    Whether the page has finished loading.
    0.0 = still loading, 1.0 = complete.
    """
    return 1.0 if state.page_loaded else 0.0


def _get_element_visible(state: BrowserState) -> float:
    """Feature 3: element_visible.

    Whether the target element is visible in the viewport.
    0.0 = not visible, 1.0 = visible.
    """
    return 1.0 if state.element_visible else 0.0


def _get_element_count(state: BrowserState) -> float:
    """Feature 4: element_count.

    Number of matching elements, normalized.
    0.0 = none, higher = more elements found.
    Clamped to [0, 1].
    """
    return min(1.0, state.element_count / MAX_ELEMENT_COUNT)


def _get_stale_error(state: BrowserState) -> float:
    """Feature 5: stale_error.

    Whether a stale element reference error has occurred.
    0.0 = no error, 1.0 = stale error detected.
    """
    return 1.0 if state.stale_error_occurred else 0.0


def _get_page_changed(state: BrowserState) -> float:
    """Feature 6: page_changed.

    Whether the page DOM changed unexpectedly.
    0.0 = stable, 1.0 = changed.
    """
    return 1.0 if state.page_changed else 0.0


def _get_not_clickable(state: BrowserState) -> float:
    """Feature 7: not_clickable.

    Whether the element exists but cannot be clicked.
    0.0 = clickable, 1.0 = not clickable.
    """
    return 1.0 if state.not_clickable else 0.0


def _get_scroll_position(state: BrowserState) -> float:
    """Feature 8: scroll_position.

    Current scroll progress from top to bottom.
    0.0 = top, 1.0 = bottom.
    Already normalized by the adapter.
    """
    return min(1.0, max(0.0, state.scroll_position))


def _get_retry_count(state: BrowserState) -> float:
    """Feature 9: retry_count.

    Number of action attempts in this episode, normalized.
    0.0 = no retries, 1.0 = MAX_RETRIES reached.
    """
    return min(1.0, state.retry_count / MAX_RETRIES)


def _get_time_elapsed(state: BrowserState) -> float:
    """Feature 10: time_elapsed.

    Time since episode start, normalized.
    0.0 = just started, 1.0 = MAX_TIME_ELAPSED reached.
    """
    return min(1.0, state.time_elapsed / MAX_TIME_ELAPSED)


def _get_consecutive_failures(state: BrowserState) -> float:
    """Feature 11: consecutive_failures.

    Number of consecutive failed actions, normalized.
    0.0 = no failures, 1.0 = MAX_CONSECUTIVE_FAILURES reached.
    """
    return min(1.0, state.consecutive_failures / MAX_CONSECUTIVE_FAILURES)


def _get_element_type_match(state: BrowserState, context) -> float:
    """Feature 12: element_type_match.

    Whether the found element's tag matches the expected tag.
    0.0 = mismatch, 0.5 = no expectation, 1.0 = match.
    """
    if not context or not context.target_tag:
        return 0.5  # neutral when no expectation
    # In real implementation, check found element's tag
    if state.text_search_result:
        found_tag = state.text_search_result.get('tag', '')
        if found_tag.lower() == context.target_tag.lower():
            return 1.0
        return 0.0
    return 0.3  # no element found yet


class StateEncoder:
    """Encodes BrowserState into the V0.6 13-feature state vector.

    Usage:
        encoder = StateEncoder()
        state_vec = encoder.encode(browser_state, action_context)
    """

    def encode(self, state: BrowserState, context=None) -> 'np.ndarray':
        """Convert raw browser observation to 13-feature vector.

        Args:
            state: BrowserState from adapter.observe_state()
            context: ActionContext with target element info

        Returns:
            np.ndarray of shape (13,) with values in [0, 1]
        """
        import numpy as np

        features = [
            _get_text_similarity(state, context),        # 0
            _get_aria_similarity(state, context),         # 1
            _get_page_loaded(state),                      # 2
            _get_element_visible(state),                  # 3
            _get_element_count(state),                    # 4
            _get_stale_error(state),                      # 5
            _get_page_changed(state),                     # 6
            _get_not_clickable(state),                    # 7
            _get_scroll_position(state),                  # 8
            _get_retry_count(state),                      # 9
            _get_time_elapsed(state),                     # 10
            _get_consecutive_failures(state),             # 11
            _get_element_type_match(state, context),      # 12
        ]

        vec = np.array(features, dtype=np.float64)
        assert vec.shape == (NUM_FEATURES,), (
            f"Expected shape ({NUM_FEATURES},), got {vec.shape}"
        )
        return normalize_state(vec)

    def feature_descriptions(self) -> dict:
        """Return documentation of all features."""
        return {
            0: {"name": "text_similarity",
                "range": "0.0 - 1.0",
                "meaning": "Fuzzy match between page text and target text"},
            1: {"name": "aria_similarity",
                "range": "0.0 - 1.0",
                "meaning": "Fuzzy match between ARIA labels and target ARIA"},
            2: {"name": "page_loaded",
                "range": "0.0 or 1.0",
                "meaning": "document.readyState == 'complete'"},
            3: {"name": "element_visible",
                "range": "0.0 or 1.0",
                "meaning": "Target element is in viewport"},
            4: {"name": "element_count",
                "range": "0.0 - 1.0",
                "meaning": "Matching element count / 20 (clamped)"},
            5: {"name": "stale_error",
                "range": "0.0 or 1.0",
                "meaning": "Stale element reference error occurred"},
            6: {"name": "page_changed",
                "range": "0.0 or 1.0",
                "meaning": "Page DOM changed unexpectedly"},
            7: {"name": "not_clickable",
                "range": "0.0 or 1.0",
                "meaning": "Element exists but is not clickable"},
            8: {"name": "scroll_position",
                "range": "0.0 - 1.0",
                "meaning": "scrollY / (docHeight - winHeight), clamped"},
            9: {"name": "retry_count",
                "range": "0.0 - 1.0",
                "meaning": "Episode retries / 10, clamped"},
            10: {"name": "time_elapsed",
                 "range": "0.0 - 1.0",
                 "meaning": "Seconds since episode start / 60, clamped"},
            11: {"name": "consecutive_failures",
                 "range": "0.0 - 1.0",
                 "meaning": "Consecutive wrong actions / 5, clamped"},
            12: {"name": "element_type_match",
                 "range": "0.0 - 1.0",
                 "meaning": "Found element tag matches expected tag"},
        }
