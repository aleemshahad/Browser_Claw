"""BrowserClaw V0.7 — Exit-Code Test (P2)

`python main.py` must return 0 only when EVERY requested mission solved.
A single unsolved mission (or an all-error run) -> exit code 1.
"""

import os
import sys

from _common import run, summary

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")))


def _exit_code():
    import main
    return main._exit_code


def test_all_solved_zero():
    assert _exit_code()({"solved": 3, "total": 3}) == 0
    return "3/3 solved -> 0"


def test_partial_is_one():
    assert _exit_code()({"solved": 2, "total": 3}) == 1
    assert _exit_code()({"solved": 0, "total": 3}) == 1
    return "2/3 and 0/3 solved -> 1"


def test_empty_run_is_one():
    # Nothing to solve is NOT a success state.
    assert _exit_code()({"solved": 0, "total": 0}) == 1
    return "0/0 solved -> 1"


def test_error_only_run_is_one():
    summary = {"rows": ["[s1] ERROR (Error)"], "solved": 0, "total": 1}
    assert _exit_code()(summary) == 1
    return "all-error run -> 1"


if __name__ == "__main__":
    print("== exit_code_test ==")
    run("all solved -> 0", test_all_solved_zero)
    run("partial solved -> 1", test_partial_is_one)
    run("empty run -> 1", test_empty_run_is_one)
    run("error-only run -> 1", test_error_only_run_is_one)
    summary("EXIT_CODE_TEST")