"""
NEXUS V0.1 — Basic Decision Environment

Defines the automation environment with realistic state representation
and action space for browser/automation conditions.

State features (8, normalized 0-1):
  - text_similarity:   How well current text matches the target
  - aria_similarity:   How well ARIA labels match the target
  - page_loaded:       Whether the page has finished loading
  - element_visible:   Whether the target element is visible
  - element_count:     Number of matching elements (normalized)
  - stale_error:       Whether a stale element error occurred
  - page_changed:      Whether the page content changed unexpectedly
  - not_clickable:     Whether the element exists but is not clickable

Actions (5):
  - WAIT:              Wait and re-check
  - SEARCH_TEXT:       Search using text-based locator
  - SEARCH_ARIA:       Search using ARIA-based locator
  - SCROLL:            Scroll the page
  - REFIND_ELEMENT:    Re-find the element after staleness
"""

import numpy as np
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass, field


# Action indices
WAIT = 0
SEARCH_TEXT = 1
SEARCH_ARIA = 2
SCROLL = 3
REFIND_ELEMENT = 4

ACTION_NAMES: List[str] = ["WAIT", "SEARCH_TEXT", "SEARCH_ARIA", "SCROLL", "REFIND_ELEMENT"]
NUM_ACTIONS: int = 5
NUM_FEATURES: int = 8

FEATURE_NAMES: List[str] = [
    "text_similarity", "aria_similarity", "page_loaded", "element_visible",
    "element_count", "stale_error", "page_changed", "not_clickable"
]


@dataclass
class AutomationState:
    """Represents the current state of the automation environment."""
    text_similarity: float   # 0.0 to 1.0
    aria_similarity: float   # 0.0 to 1.0
    page_loaded: float       # 0.0 or 1.0
    element_visible: float   # 0.0 or 1.0
    element_count: float     # normalized 0.0 to 1.0
    stale_error: float       # 0.0 or 1.0
    page_changed: float      # 0.0 or 1.0
    not_clickable: float     # 0.0 or 1.0

    def to_array(self) -> np.ndarray:
        """Convert state to normalized numpy array."""
        return np.array([
            self.text_similarity,
            self.aria_similarity,
            self.page_loaded,
            self.element_visible,
            self.element_count,
            self.stale_error,
            self.page_changed,
            self.not_clickable
        ], dtype=np.float64)

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "AutomationState":
        """Create state from numpy array."""
        return cls(
            text_similarity=float(arr[0]),
            aria_similarity=float(arr[1]),
            page_loaded=float(arr[2]),
            element_visible=float(arr[3]),
            element_count=float(arr[4]),
            stale_error=float(arr[5]),
            page_changed=float(arr[6]),
            not_clickable=float(arr[7])
        )


class AutomationEnvironmentV01:
    """
    V0.1 Automation Environment.

    Generates realistic automation scenarios and determines
    the correct action for each state.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)
        self.current_state: Optional[AutomationState] = None
        self.correct_action: Optional[int] = None
        self.scenario_name: str = ""

    def _clamp(self, value: float, low: float = 0.0, high: float = 1.0) -> float:
        """Clamp value to [low, high]."""
        return max(low, min(high, value))

    def generate_state(self) -> Tuple[np.ndarray, int, str]:
        """
        Generate a random realistic automation state.

        Returns:
            state_array: numpy array of 8 normalized features
            correct_action: index of the correct action
            scenario_name: descriptive name of the scenario
        """
        scenario_idx = self.rng.randint(0, 10)

        if scenario_idx == 0:
            # Page not loaded yet -> WAIT
            state = AutomationState(
                text_similarity=self._clamp(self.rng.uniform(0.0, 0.3)),
                aria_similarity=self._clamp(self.rng.uniform(0.0, 0.3)),
                page_loaded=0.0,
                element_visible=0.0,
                element_count=0.0,
                stale_error=0.0,
                page_changed=0.0,
                not_clickable=0.0
            )
            action = WAIT
            name = "page_not_loaded"

        elif scenario_idx == 1:
            # Good text match, element visible, page loaded -> SEARCH_TEXT
            state = AutomationState(
                text_similarity=self._clamp(self.rng.uniform(0.7, 1.0)),
                aria_similarity=self._clamp(self.rng.uniform(0.2, 0.6)),
                page_loaded=1.0,
                element_visible=1.0,
                element_count=self._clamp(self.rng.uniform(0.1, 0.5)),
                stale_error=0.0,
                page_changed=0.0,
                not_clickable=0.0
            )
            action = SEARCH_TEXT
            name = "text_search_success"

        elif scenario_idx == 2:
            # Good ARIA match -> SEARCH_ARIA
            state = AutomationState(
                text_similarity=self._clamp(self.rng.uniform(0.1, 0.5)),
                aria_similarity=self._clamp(self.rng.uniform(0.7, 1.0)),
                page_loaded=1.0,
                element_visible=1.0,
                element_count=self._clamp(self.rng.uniform(0.1, 0.4)),
                stale_error=0.0,
                page_changed=0.0,
                not_clickable=0.0
            )
            action = SEARCH_ARIA
            name = "aria_search_success"

        elif scenario_idx == 3:
            # Element not visible, page loaded -> SCROLL
            state = AutomationState(
                text_similarity=self._clamp(self.rng.uniform(0.3, 0.7)),
                aria_similarity=self._clamp(self.rng.uniform(0.3, 0.7)),
                page_loaded=1.0,
                element_visible=0.0,
                element_count=self._clamp(self.rng.uniform(0.0, 0.3)),
                stale_error=0.0,
                page_changed=0.0,
                not_clickable=0.0
            )
            action = SCROLL
            name = "element_not_visible_scroll"

        elif scenario_idx == 4:
            # Stale element error -> REFIND_ELEMENT
            state = AutomationState(
                text_similarity=self._clamp(self.rng.uniform(0.4, 0.8)),
                aria_similarity=self._clamp(self.rng.uniform(0.4, 0.8)),
                page_loaded=1.0,
                element_visible=0.0,
                element_count=0.0,
                stale_error=1.0,
                page_changed=0.0,
                not_clickable=0.0
            )
            action = REFIND_ELEMENT
            name = "stale_element_refind"

        elif scenario_idx == 5:
            # Page changed unexpectedly -> WAIT
            state = AutomationState(
                text_similarity=self._clamp(self.rng.uniform(0.0, 0.4)),
                aria_similarity=self._clamp(self.rng.uniform(0.0, 0.4)),
                page_loaded=1.0,
                element_visible=0.0,
                element_count=0.0,
                stale_error=0.0,
                page_changed=1.0,
                not_clickable=0.0
            )
            action = WAIT
            name = "page_changed_wait"

        elif scenario_idx == 6:
            # Element exists but not clickable -> WAIT
            state = AutomationState(
                text_similarity=self._clamp(self.rng.uniform(0.5, 0.9)),
                aria_similarity=self._clamp(self.rng.uniform(0.5, 0.9)),
                page_loaded=1.0,
                element_visible=1.0,
                element_count=self._clamp(self.rng.uniform(0.1, 0.3)),
                stale_error=0.0,
                page_changed=0.0,
                not_clickable=1.0
            )
            action = WAIT
            name = "not_clickable_wait"

        elif scenario_idx == 7:
            # High element count, need text search
            state = AutomationState(
                text_similarity=self._clamp(self.rng.uniform(0.6, 0.9)),
                aria_similarity=self._clamp(self.rng.uniform(0.3, 0.6)),
                page_loaded=1.0,
                element_visible=1.0,
                element_count=self._clamp(self.rng.uniform(0.7, 1.0)),
                stale_error=0.0,
                page_changed=0.0,
                not_clickable=0.0
            )
            action = SEARCH_TEXT
            name = "many_elements_text_search"

        elif scenario_idx == 8:
            # Moderate text, high aria -> ARIA search
            state = AutomationState(
                text_similarity=self._clamp(self.rng.uniform(0.3, 0.5)),
                aria_similarity=self._clamp(self.rng.uniform(0.8, 1.0)),
                page_loaded=1.0,
                element_visible=1.0,
                element_count=self._clamp(self.rng.uniform(0.2, 0.6)),
                stale_error=0.0,
                page_changed=0.0,
                not_clickable=0.0
            )
            action = SEARCH_ARIA
            name = "strong_aria_search"

        else:
            # Ambiguous - both similarities low, page loaded -> SCROLL to find element
            state = AutomationState(
                text_similarity=self._clamp(self.rng.uniform(0.0, 0.3)),
                aria_similarity=self._clamp(self.rng.uniform(0.0, 0.3)),
                page_loaded=1.0,
                element_visible=0.0,
                element_count=0.0,
                stale_error=0.0,
                page_changed=0.0,
                not_clickable=0.0
            )
            action = SCROLL
            name = "no_match_scroll"

        self.current_state = state
        self.correct_action = action
        self.scenario_name = name

        return state.to_array(), action, name

    def generate_dataset(self, n_samples: int) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Generate a dataset of states and correct actions.

        Returns:
            states: (n_samples, 8) array
            actions: (n_samples,) array of action indices
            names: list of scenario names
        """
        states = np.zeros((n_samples, NUM_FEATURES))
        actions = np.zeros(n_samples, dtype=np.int32)
        names = []

        for i in range(n_samples):
            state, action, name = self.generate_state()
            states[i] = state
            actions[i] = action
            names.append(name)

        return states, actions, names

    def get_action_distribution(self, actions: np.ndarray) -> Dict[str, int]:
        """Get the distribution of actions in a dataset."""
        distribution = {name: 0 for name in ACTION_NAMES}
        for a in actions:
            distribution[ACTION_NAMES[a]] += 1
        return distribution
