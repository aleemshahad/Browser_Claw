"""
NEXUS V0.3 Unit Tests
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'v01'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'v02'))

from environment_v03 import RLEnvironmentV03
from brain_v03 import RLBrainV03
from environment_v01 import ACTION_NAMES, NUM_ACTIONS, NUM_FEATURES


def test_rl_env_reset():
    """Test RL environment reset produces valid state."""
    env = RLEnvironmentV03(seed=42, noise_level=0.15)
    state, name = env.reset()
    assert state.shape == (NUM_FEATURES,)
    assert np.all(state >= 0) and np.all(state <= 1)
    assert env.current_correct_action is not None
    print("  [PASS] test_rl_env_reset")


def test_rl_env_step():
    """Test RL environment step returns valid reward."""
    env = RLEnvironmentV03(seed=42, noise_level=0.15)
    state, _ = env.reset()
    correct = env.current_correct_action
    reward_ok, done_ok, _ = env.step(state, correct)
    reward_bad, done_bad, _ = env.step(state, (correct + 1) % NUM_ACTIONS)
    assert reward_ok == 1.0
    assert reward_bad == 0.0
    assert done_ok is True
    assert done_bad is True
    print("  [PASS] test_rl_env_step")


def test_brain_select_action():
    """Test brain action selection."""
    brain = RLBrainV03(seed=42)
    state = np.random.rand(NUM_FEATURES)
    action = brain.select_action(state)
    assert 0 <= action < NUM_ACTIONS
    print("  [PASS] test_brain_select_action")


def test_brain_update_changes_params():
    """Test that update actually changes parameters."""
    brain = RLBrainV03(seed=42)
    params_before = brain.nn.get_parameters()
    state = np.random.rand(NUM_FEATURES)
    brain.update(state, 0, 1.0)
    params_after = brain.nn.get_parameters()
    changed = False
    for k in params_before:
        if not np.allclose(params_before[k], params_after[k]):
            changed = True
            break
    assert changed, "Parameters did not change after update"
    print("  [PASS] test_brain_update_changes_params")


def test_epsilon_decay():
    """Test epsilon decays correctly."""
    brain = RLBrainV03(seed=42, epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.99)
    assert brain.get_epsilon() == 1.0
    for _ in range(100):
        state = np.random.rand(NUM_FEATURES)
        brain.select_action(state)
        brain.update(state, 0, 0.5)
    assert brain.get_epsilon() < 1.0
    assert brain.get_epsilon() >= 0.05
    print("  [PASS] test_epsilon_decay")


def test_no_label_in_update():
    """Verify update() does not accept label parameter."""
    import inspect
    sig = inspect.signature(RLBrainV03.update)
    params = list(sig.parameters.keys())
    assert 'correct_action' not in params
    assert 'target' not in params
    assert 'label' not in params
    print("  [PASS] test_no_label_in_update")


def run_all_tests():
    print("\n" + "=" * 50)
    print("NEXUS V0.3 — Running Unit Tests")
    print("=" * 50)
    tests = [
        test_rl_env_reset,
        test_rl_env_step,
        test_brain_select_action,
        test_brain_update_changes_params,
        test_epsilon_decay,
        test_no_label_in_update,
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
