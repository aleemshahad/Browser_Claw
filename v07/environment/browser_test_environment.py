'''BrowserClaw V0.7 — Browser Test Environment Manager

Manages the local HTML test environment.
Simulates browser behavior for each scenario WITHOUT requiring a real browser.
This allows testing the full closed loop in environments without Chromium.

The environment simulates:
  1. Element available normally
  2. Element below viewport (scroll needed)
  3. Text selector changed (text search fails, ARIA works)
  4. ARIA selector changed (ARIA fails, text works)
  5. Stale element (DOM replaced)
  6. Page still loading (need to wait)
  7. Multiple failures (multi-step recovery)

Each scenario:
  - Has a defined initial state (13 features)
  - Has a correct action sequence
  - Has defined state transitions
  - Returns realistic observations after each action

This is the SIMULATED browser environment.
DrissionPageAdapter handles the REAL browser.
Both produce the same BrowserState interface.
'''

import time
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple

from ..browser.adapter import (
    BrowserState, ActionContext, ExecutionResult,
    VerificationResult, ActionResult, VerificationStatus,
    BrowserAdapter
)
from ..brain.v06.loader import (
    ACTION_NAMES, WAIT, SEARCH_TEXT, SEARCH_ARIA, SCROLL, REFIND_ELEMENT
)


# Scenario definitions
SCENARIOS = {
    's1_element_available': {
        'description': 'Element is visible and clickable',
        'expected_first_action': SEARCH_TEXT,  # or SEARCH_ARIA
        'target_text': 'Submit Form',
        'target_aria': 'Submit Form',
        'target_tag': 'button',
        'initial_state': {
            'page_loaded': True,
            'element_visible': True,
            'element_exists': True,
            'element_clickable': True,
            'element_count': 1,
            'stale_error': False,
            'page_changed': False,
            'not_clickable': False,
            'scroll_position': 0.0,
        },
        'correct_sequence': [SEARCH_TEXT],
        'success_action': SEARCH_TEXT,
    },
    's2_element_below_viewport': {
        'description': 'Element exists but below viewport',
        'expected_first_action': SCROLL,
        'target_text': 'Load More',
        'target_aria': 'Load More',
        'target_tag': 'button',
        'initial_state': {
            'page_loaded': True,
            'element_visible': False,
            'element_exists': True,
            'element_clickable': True,
            'element_count': 1,
            'stale_error': False,
            'page_changed': False,
            'not_clickable': False,
            'scroll_position': 0.0,
        },
        'correct_sequence': [SCROLL, SEARCH_TEXT],
        'success_action': SEARCH_TEXT,
    },
    's3_text_selector_changed': {
        'description': 'Text changed but ARIA label is correct',
        'expected_first_action': SEARCH_ARIA,
        'target_text': 'WRONG_TEXT_THAT_NO_LONGER_EXISTS',
        'target_aria': 'Confirm Action',
        'target_tag': 'button',
        'initial_state': {
            'page_loaded': True,
            'element_visible': True,
            'element_exists': True,
            'element_clickable': True,
            'element_count': 1,
            'stale_error': False,
            'page_changed': False,
            'not_clickable': False,
            'scroll_position': 0.0,
        },
        'correct_sequence': [SEARCH_ARIA],
        'success_action': SEARCH_ARIA,
    },
    's4_aria_label_changed': {
        'description': 'ARIA label changed but text is correct',
        'expected_first_action': SEARCH_TEXT,
        'target_text': 'Delete Account',
        'target_aria': 'WRONG_ARIA_THAT_NO_LONGER_EXISTS',
        'target_tag': 'button',
        'initial_state': {
            'page_loaded': True,
            'element_visible': True,
            'element_exists': True,
            'element_clickable': True,
            'element_count': 1,
            'stale_error': False,
            'page_changed': False,
            'not_clickable': False,
            'scroll_position': 0.0,
        },
        'correct_sequence': [SEARCH_TEXT],
        'success_action': SEARCH_TEXT,
    },
    's5_stale_element': {
        'description': 'DOM was replaced, element is stale',
        'expected_first_action': REFIND_ELEMENT,
        'target_text': 'Save Changes',
        'target_aria': 'Save Changes',
        'target_tag': 'button',
        'initial_state': {
            'page_loaded': True,
            'element_visible': False,
            'element_exists': False,
            'element_clickable': False,
            'element_count': 0,
            'stale_error': True,
            'page_changed': True,
            'not_clickable': False,
            'scroll_position': 0.5,
        },
        'correct_sequence': [REFIND_ELEMENT, SEARCH_TEXT],
        'success_action': SEARCH_TEXT,
    },
    's6_page_loading': {
        'description': 'Page is still loading',
        'expected_first_action': WAIT,
        'target_text': 'Continue',
        'target_aria': 'Continue',
        'target_tag': 'button',
        'initial_state': {
            'page_loaded': False,
            'element_visible': False,
            'element_exists': True,
            'element_clickable': False,
            'element_count': 1,
            'stale_error': False,
            'page_changed': False,
            'not_clickable': True,
            'scroll_position': 0.0,
        },
        'correct_sequence': [WAIT, SEARCH_TEXT],
        'success_action': SEARCH_TEXT,
    },
    's7_multi_step_recovery': {
        'description': 'Loading then scroll then stale then search',
        'expected_first_action': WAIT,
        'target_text': 'Recover Session',
        'target_aria': 'Recover Session',
        'target_tag': 'button',
        'initial_state': {
            'page_loaded': False,
            'element_visible': False,
            'element_exists': False,
            'element_clickable': False,
            'element_count': 0,
            'stale_error': False,
            'page_changed': True,
            'not_clickable': False,
            'scroll_position': 0.0,
        },
        'correct_sequence': [WAIT, SCROLL, SEARCH_TEXT],
        'success_action': SEARCH_TEXT,
    },
}


class SimulatedBrowserAdapter(BrowserAdapter):
    """Simulated browser adapter that mimics browser behavior.

    This does NOT use DrissionPage. It simulates browser responses
    based on scenario definitions. This allows testing the full
    closed loop without a real browser.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)
        self._connected = False
        self._current_scenario = None
        self._scenario_def = None
        self._step = 0
        self._seq_position = 0
        self._sim_state = {}
        self._retry_count = 0
        self._consecutive_failures = 0
        self._start_time = 0.0
        self._page_changed_flag = False
        self._stale_error_flag = False
        self._last_action = -1

    def connect(self) -> bool:
        self._connected = True
        return True

    def navigate(self, url: str) -> bool:
        return self._connected

    def setup_scenario(self, scenario_name: str) -> ActionContext:
        """Initialize a test scenario.

        Args:
            scenario_name: Key from SCENARIOS dict

        Returns:
            ActionContext for this scenario
        """
        if scenario_name not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario_name}. "
                           f"Available: {list(SCENARIOS.keys())}")

        self._current_scenario = scenario_name
        self._scenario_def = SCENARIOS[scenario_name]
        self._step = 0
        self._seq_position = 0
        self._retry_count = 0
        self._consecutive_failures = 0
        self._start_time = time.time()
        self._page_changed_flag = self._scenario_def['initial_state']['page_changed']
        self._stale_error_flag = self._scenario_def['initial_state']['stale_error']

        # Initialize sim state from scenario definition
        self._sim_state = dict(self._scenario_def['initial_state'])

        return ActionContext(
            target_text=self._scenario_def['target_text'],
            target_aria_label=self._scenario_def['target_aria'],
            target_tag=self._scenario_def['target_tag'],
        )

    def observe_state(self) -> BrowserState:
        """Return current simulated browser state."""
        state = BrowserState(
            page_loaded=self._sim_state.get('page_loaded', False),
            element_visible=self._sim_state.get('element_visible', False),
            element_exists=self._sim_state.get('element_exists', False),
            element_clickable=self._sim_state.get('element_clickable', False),
            element_count=self._sim_state.get('element_count', 0),
            stale_error_occurred=self._stale_error_flag,
            page_changed=self._page_changed_flag,
            not_clickable=self._sim_state.get('not_clickable', False),
            scroll_position=self._sim_state.get('scroll_position', 0.0),
            retry_count=self._retry_count,
            time_elapsed=time.time() - self._start_time,
            consecutive_failures=self._consecutive_failures,
            title=f"Scenario: {self._current_scenario}",
            url=f"file:///test/{self._current_scenario}",
        )
        return state

    def execute_action(self, action: int,
                       context: ActionContext = None) -> ExecutionResult:
        """Execute action in the simulated environment."""
        self._step += 1
        self._retry_count += 1
        self._last_action = action
        t0 = time.perf_counter()

        seq = self._scenario_def['correct_sequence']
        expected = seq[min(self._seq_position, len(seq) - 1)]
        is_correct = (action == expected)

        if is_correct:
            result = self._apply_correct_action(action)
            self._seq_position = min(self._seq_position + 1, len(seq) - 1)
            self._consecutive_failures = 0
        else:
            result = self._apply_wrong_action(action)
            self._consecutive_failures += 1

        elapsed = (time.perf_counter() - t0) * 1000
        result.execution_time_ms = elapsed
        return result

    def verify_result(self, context: ActionContext = None) -> VerificationResult:
        """Verify if the goal was achieved."""
        if self._sim_state.get('element_visible') and self._sim_state.get('element_clickable'):
            return VerificationResult(
                status=VerificationStatus.GOAL_ACHIEVED,
                goal_met=True,
                details=self._sim_state.copy()
            )
        return VerificationResult(
            status=VerificationStatus.PARTIAL_PROGRESS,
            goal_met=False,
            details=self._sim_state.copy()
        )

    def close(self):
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    def _apply_correct_action(self, action: int) -> ExecutionResult:
        """Update sim state for a correct action."""
        s = self._sim_state

        if action == WAIT:
            s['page_loaded'] = True
            s['not_clickable'] = False
            self._page_changed_flag = False
            return ExecutionResult(
                action=WAIT, status=ActionResult.SUCCESS,
                details={'page_loaded': True}
            )

        elif action == SCROLL:
            s['scroll_position'] = min(1.0, s['scroll_position'] + 0.5)
            s['element_visible'] = True
            return ExecutionResult(
                action=SCROLL, status=ActionResult.SUCCESS,
                details={'scrolled_to': s['scroll_position'],
                         'element_now_visible': True}
            )

        elif action == SEARCH_TEXT:
            if self._scenario_def and action == self._scenario_def.get('success_action'):
                s['element_exists'] = True
                s['element_visible'] = True
                s['element_clickable'] = True
                s['element_count'] = 1
                return ExecutionResult(
                    action=SEARCH_TEXT, status=ActionResult.SUCCESS,
                    details={'found': True, 'element_interactable': True}
                )
            else:
                # Intermediate correct action (not final success)
                return ExecutionResult(
                    action=SEARCH_TEXT, status=ActionResult.PARTIAL,
                    details={'progress': True}
                )

        elif action == SEARCH_ARIA:
            if self._scenario_def and action == self._scenario_def.get('success_action'):
                s['element_exists'] = True
                s['element_visible'] = True
                s['element_clickable'] = True
                s['element_count'] = 1
                return ExecutionResult(
                    action=SEARCH_ARIA, status=ActionResult.SUCCESS,
                    details={'found': True}
                )
            else:
                return ExecutionResult(
                    action=SEARCH_ARIA, status=ActionResult.PARTIAL,
                    details={'progress': True}
                )

        elif action == REFIND_ELEMENT:
            self._stale_error_flag = False
            self._page_changed_flag = False
            s['stale_error'] = False
            s['page_changed'] = False
            s['element_exists'] = True
            s['element_count'] = 1
            return ExecutionResult(
                action=REFIND_ELEMENT, status=ActionResult.SUCCESS,
                details={'refound': True, 'stale_cleared': True}
            )

        return ExecutionResult(action=action, status=ActionResult.PARTIAL)

    def _apply_wrong_action(self, action: int) -> ExecutionResult:
        """Update sim state for a wrong action."""
        s = self._sim_state

        if action == SCROLL:
            s['scroll_position'] = min(1.0, s['scroll_position'] + 0.3)
        elif action == WAIT:
            # WAIT might help if page is loading
            if not s.get('page_loaded'):
                s['page_loaded'] = True
                return ExecutionResult(
                    action=WAIT, status=ActionResult.PARTIAL,
                    details={'page_now_loaded': True}
                )
        elif action == REFIND_ELEMENT:
            self._stale_error_flag = False

        return ExecutionResult(
            action=action, status=ActionResult.FAILURE,
            details={'expected': ACTION_NAMES[
                self._scenario_def['correct_sequence'][
                    min(self._seq_position, len(self._scenario_def['correct_sequence']) - 1)
                ]
            ]}
        )
