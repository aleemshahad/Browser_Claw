"""
NEXUS V04 Scenario Definitions
"""

from environment_v04 import (
    MultiStepEnvironmentV04, ACTION_NAMES,
    WAIT, SEARCH_TEXT, SEARCH_ARIA, SCROLL, REFIND_ELEMENT,
    NUM_EXTENDED_FEATURES, MAX_STEPS
)

SCENARIOS = {
    "SIMPLE_WAIT": {"expected_first": WAIT, "steps_to_success": 1, "difficulty": "easy"},
    "TEXT_SEARCH_SUCCESS": {"expected_first": SEARCH_TEXT, "steps_to_success": 1, "difficulty": "easy"},
    "ARIA_SEARCH_SUCCESS": {"expected_first": SEARCH_ARIA, "steps_to_success": 1, "difficulty": "easy"},
    "SCROLL_THEN_SEARCH": {"expected_first": SCROLL, "steps_to_success": 2, "difficulty": "medium"},
    "STALE_THEN_REFIND": {"expected_first": REFIND_ELEMENT, "steps_to_success": 1, "difficulty": "medium"},
    "TEXT_FAIL_THEN_ARIA": {"expected_first": SEARCH_ARIA, "steps_to_success": 1, "difficulty": "medium"},
    "ARIA_FAIL_THEN_SCROLL": {"expected_first": SCROLL, "steps_to_success": 2, "difficulty": "hard"},
    "MULTI_STEP_RECOVERY": {"expected_first": WAIT, "steps_to_success": 3, "difficulty": "hard"},
    "HARD_RECOVERY": {"expected_first": REFIND_ELEMENT, "steps_to_success": 2, "difficulty": "hard"},
    "TERMINAL_FAILURE": {"expected_first": WAIT, "steps_to_success": 1, "difficulty": "easy"},
}

def get_scenario_list():
    return list(SCENARIOS.keys())

def get_expected_first_action(scenario_name):
    if scenario_name in SCENARIOS:
        return SCENARIOS[scenario_name]["expected_first"]
    return WAIT
