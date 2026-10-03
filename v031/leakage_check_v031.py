"""NEXUS V031 Leakage Check

Checks that the RLBrainV031 policy does not read its own answer, by comparing
the signature of its update method against the features it is handed.
"""

import sys, os, inspect
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'v01'))

from brain_v031 import RLBrainV031

def check():
    print("NEXUS V031 Leakage Check")
    sig = inspect.signature(RLBrainV031.update)
    params = list(sig.parameters.keys())
    print(f"  update() params: {params}")
    has_label = any(x in params for x in ['correct_action', 'target', 'label'])
    print(f"  Label leakage: {'FAIL' if has_label else 'PASS'}")
    return not has_label

if __name__ == '__main__':
    check()