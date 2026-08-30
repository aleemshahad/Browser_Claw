"""
NEXUS V0.3 — Label Leakage Check

Check whether the agent has access to correct action labels during training.
This verifies that V0.3 genuinely learns from rewards only.
"""


import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'v01'))

from environment_v03 import RLEnvironmentV03
from brain_v03 import RLBrainV03
from environment_v01 import ACTION_NAMES, NUM_ACTIONS


def check_leakage():
    """Verify no label leakage in V0.3."""
    print("=" * 60)
    print("NEXUS V0.3 — Label Leakage Check")
    print("=" * 60)

    # Inspect the training loop flow
    print("\n1. Checking brain.update() signature...")
    import inspect
    sig = inspect.signature(RLBrainV03.update)
    params = list(sig.parameters.keys())
    print(f"   update() parameters: {params}")
    has_label = 'correct_action' in params or 'target' in params or 'label' in params
    print(f"   Has label parameter: {has_label}")

    print("\n2. Checking environment.step() signature...")
    sig2 = inspect.signature(RLEnvironmentV03.step)
    params2 = list(sig2.parameters.keys())
    print(f"   step() parameters: {params2}")
    print(f"   Returns: (reward, done, correct_action)")
    print(f"   NOTE: correct_action is returned but should NOT be used in training.")

    print("\n3. Checking training script...")
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train_v03.py'), 'r') as f:
        train_code = f.read()

    # Check if correct_action is used in the update call
    lines = train_code.split('\n')
    for i, line in enumerate(lines):
        if 'update(' in line and 'correct' in line.lower():
            print(f"   WARNING: Line {i+1} may use correct action: {line.strip()}")
        if 'correct' in line.lower() and 'update' not in line.lower() and 'eval' not in line.lower():
            if 'correct_action' in line and 'env.step' not in line:
                pass  # correct_action from step is fine if not used in update

    # The key check: does the training loop pass correct_action to update?
    leakage_found = False
    for i, line in enumerate(lines):
        if 'brain.update' in line or 'brain.nn.' in line:
            if 'correct' in line:
                print(f"   LEAKAGE FOUND at line {i+1}: {line.strip()}")
                leakage_found = True

    if not leakage_found:
        print("   No label leakage detected in training loop.")

    print(f"\n{'=' * 60}")
    print(f"Leakage check: {'FAIL' if leakage_found else 'PASS'}")
    print(f"{'=' * 60}")

    return {"leakage_found": leakage_found, "status": "FAIL" if leakage_found else "PASS"}


if __name__ == "__main__":
    check_leakage()
