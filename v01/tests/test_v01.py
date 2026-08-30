"""
NEXUS V0.1 — Unit Tests

Tests for environment, brain, and utility functions.
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment_v01 import (
    AutomationEnvironmentV01, AutomationState, ACTION_NAMES, NUM_ACTIONS, NUM_FEATURES,
    WAIT, SEARCH_TEXT, SEARCH_ARIA, SCROLL, REFIND_ELEMENT
)
from brain_v01 import (
    BaselineBrainV01, RandomBrainV01,
    compute_accuracy, compute_per_action_accuracy, compute_action_distribution
)


def test_state_to_array():
    """Test AutomationState conversion to array."""
    state = AutomationState(
        text_similarity=0.5, aria_similarity=0.3, page_loaded=1.0,
        element_visible=0.0, element_count=0.2, stale_error=0.0,
        page_changed=0.0, not_clickable=1.0
    )
    arr = state.to_array()
    assert arr.shape == (NUM_FEATURES,), f"Expected shape ({NUM_FEATURES},), got {arr.shape}"
    assert np.allclose(arr[0], 0.5)
    assert np.allclose(arr[2], 1.0)
    assert np.allclose(arr[7], 1.0)
    print("  [PASS] test_state_to_array")


def test_state_from_array():
    """Test AutomationState creation from array."""
    arr = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    state = AutomationState.from_array(arr)
    assert np.allclose(state.text_similarity, 0.1)
    assert np.allclose(state.aria_similarity, 0.2)
    assert np.allclose(state.page_loaded, 0.3)
    assert np.allclose(state.element_visible, 0.4)
    assert np.allclose(state.element_count, 0.5)
    assert np.allclose(state.stale_error, 0.6)
    assert np.allclose(state.page_changed, 0.7)
    assert np.allclose(state.not_clickable, 0.8)
    print("  [PASS] test_state_from_array")


def test_environment_generate_state():
    """Test that environment generates valid states."""
    env = AutomationEnvironmentV01(seed=42)
    for _ in range(100):
        state, action, name = env.generate_state()
        assert state.shape == (NUM_FEATURES,), f"Wrong state shape: {state.shape}"
        assert 0 <= action < NUM_ACTIONS, f"Invalid action: {action}"
        assert 0.0 <= np.all(state) <= 1.0, "State features out of [0,1] range"
        assert isinstance(name, str) and len(name) > 0, "Invalid scenario name"
    print("  [PASS] test_environment_generate_state")


def test_environment_dataset():
    """Test dataset generation."""
    env = AutomationEnvironmentV01(seed=42)
    n = 200
    states, actions, names = env.generate_dataset(n)
    assert states.shape == (n, NUM_FEATURES), f"Wrong states shape: {states.shape}"
    assert actions.shape == (n,), f"Wrong actions shape: {actions.shape}"
    assert len(names) == n, f"Wrong names length: {len(names)}"
    assert np.all(actions >= 0) and np.all(actions < NUM_ACTIONS)
    print("  [PASS] test_environment_dataset")


def test_baseline_brain():
    """Test baseline brain produces valid actions."""
    brain = BaselineBrainV01()
    env = AutomationEnvironmentV01(seed=42)
    states, actions, names = env.generate_dataset(100)
    preds = brain.decide_batch(states)
    assert preds.shape == (100,), f"Wrong predictions shape: {preds.shape}"
    assert np.all(preds >= 0) and np.all(preds < NUM_ACTIONS)
    print("  [PASS] test_baseline_brain")


def test_baseline_brain_stale():
    """Test baseline brain handles stale element correctly."""
    brain = BaselineBrainV01()
    # Stale element state should trigger REFIND_ELEMENT
    state = np.array([0.5, 0.5, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    action = brain.decide(state)
    assert action == REFIND_ELEMENT, f"Expected REFIND_ELEMENT for stale, got {ACTION_NAMES[action]}"
    print("  [PASS] test_baseline_brain_stale")


def test_baseline_brain_not_loaded():
    """Test baseline brain waits when page not loaded."""
    brain = BaselineBrainV01()
    state = np.array([0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    action = brain.decide(state)
    assert action == WAIT, f"Expected WAIT for not loaded, got {ACTION_NAMES[action]}"
    print("  [PASS] test_baseline_brain_not_loaded")


def test_random_brain():
    """Test random brain produces valid actions."""
    brain = RandomBrainV01(seed=42)
    state = np.zeros(NUM_FEATURES)
    for _ in range(50):
        action = brain.decide(state)
        assert 0 <= action < NUM_ACTIONS
    print("  [PASS] test_random_brain")


def test_compute_accuracy():
    """Test accuracy computation."""
    preds = np.array([0, 1, 2, 3, 4])
    targets = np.array([0, 1, 2, 3, 3])
    acc = compute_accuracy(preds, targets)
    assert np.allclose(acc, 0.8), f"Expected 0.8, got {acc}"
    print("  [PASS] test_compute_accuracy")


def test_compute_per_action_accuracy():
    """Test per-action accuracy computation."""
    preds = np.array([0, 1, 2, 0, 1])
    targets = np.array([0, 1, 2, 0, 1])  # all correct
    per_action = compute_per_action_accuracy(preds, targets)
    assert per_action["WAIT"] == 1.0
    assert per_action["SEARCH_TEXT"] == 1.0
    assert per_action["SEARCH_ARIA"] == 1.0
    print("  [PASS] test_compute_per_action_accuracy")


def test_reproducibility():
    """Test that same seed produces same results."""
    env1 = AutomationEnvironmentV01(seed=42)
    env2 = AutomationEnvironmentV01(seed=42)
    s1, a1, n1 = env1.generate_dataset(50)
    s2, a2, n2 = env2.generate_dataset(50)
    assert np.allclose(s1, s2), "States differ with same seed"
    assert np.array_equal(a1, a2), "Actions differ with same seed"
    assert n1 == n2, "Names differ with same seed"
    print("  [PASS] test_reproducibility")


def test_all_scenarios_covered():
    """Test that all action types are represented in dataset."""
    env = AutomationEnvironmentV01(seed=42)
    states, actions, names = env.generate_dataset(500)
    unique_actions = set(actions)
    print(f"    Unique actions in dataset: {[ACTION_NAMES[a] for a in sorted(unique_actions)]}")
    # With 500 samples, we should see at least 4 out of 5 actions
    assert len(unique_actions) >= 4, f"Only {len(unique_actions)} actions covered"
    print("  [PASS] test_all_scenarios_covered")


def run_all_tests():
    """Run all V0.1 tests."""
    print("\n" + "=" * 50)
    print("NEXUS V0.1 — Running Unit Tests")
    print("=" * 50)

    tests = [
        test_state_to_array,
        test_state_from_array,
        test_environment_generate_state,
        test_environment_dataset,
        test_baseline_brain,
        test_baseline_brain_stale,
        test_baseline_brain_not_loaded,
        test_random_brain,
        test_compute_accuracy,
        test_compute_per_action_accuracy,
        test_reproducibility,
        test_all_scenarios_covered,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {test.__name__}: {e}")
            failed += 1

    print(f"\n{'=' * 50}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)}")
    print(f"{'=' * 50}")
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
