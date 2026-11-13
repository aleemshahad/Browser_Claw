"""BrowserClaw V0.7 — Test Runner

Runs every V0.7 test module in one command:
    python v07/tests/run_tests.py

Each module is executed as its own script so its __main__ harness runs and
its tests actually execute. Browser-touching modules skip automatically when
no Chrome/Edge is present.

Exit code: 0 if every module ran with zero failures, 1 otherwise.
"""

import os
import subprocess
import sys
import time

import _common
from _common import summary

MODULES = [
    "state_encoder_test",
    "reward_test",
    "goal_detection_test",
    "exit_code_test",
    "encoding_equivalence_test",
    "action_executor_test",
    "observer_test",
    "browser_smoke_test",
    "integration_test",
]


def main():
    t0 = time.perf_counter()
    here = os.path.dirname(os.path.abspath(__file__))
    print("BrowserClaw V0.7 test suite")
    print(f"browser available: {_common.browser_available()}")
    print("=" * 60)

    failed = []
    for name in MODULES:
        script = os.path.join(here, name + ".py")
        t_mod = time.perf_counter()
        proc = subprocess.run([sys.executable, script],
                              capture_output=True, text=True)
        out = proc.stdout
        if out:
            print(out, end="")
        else:
            print(proc.stderr, end="")
        dt = time.perf_counter() - t_mod
        module_failed = (proc.returncode != 0) or ("[FAIL]" in out)
        print(f"  [{name}] {'OK' if not module_failed else 'FAILED'} ({dt:.1f}s)")
        if module_failed:
            failed.append(name)

    print("=" * 60)
    if failed:
        print(f"FAILED modules: {failed}")
        return 1
    print(f"all {len(MODULES)} modules passed in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())