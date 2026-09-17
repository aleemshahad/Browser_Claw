"""NEXUS V0.7 — test helpers

Tiny standalone test harness (no pytest dependency, matching the project's
`python vNN/tests/test_vNN.py` convention).

Exposes:
    run(name, fn, fatal=False)  -> runs a check, records pass/fail/skip
    summary()                   -> prints totals, returns (pass, fail, skip)
    browser_available()         -> True if DrissionPage + a real browser exist
"""

import os
import sys
import time

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"


class _Harness:
    def __init__(self):
        self.results = []

    def run(self, name, fn):
        t0 = time.perf_counter()
        try:
            msg = fn()
            ok = True
        except _Skip as e:
            self.results.append((name, SKIP, str(e)))
            return
        except Exception as e:
            ok = False
            msg = str(e)
        dt = (time.perf_counter() - t0) * 1000.0
        status = PASS if ok else FAIL
        self.results.append((name, status, f"{msg} [{dt:.0f}ms]"))
        if status == PASS:
            print(f"  [PASS] {name}")
        else:
            print(f"  [FAIL] {name}: {msg}")
        return ok

    def summary(self, label):
        p = sum(1 for r in self.results if r[1] == PASS)
        f = sum(1 for r in self.results if r[1] == FAIL)
        s = sum(1 for r in self.results if r[1] == SKIP)
        print(f"\n{label}: {p} passed, {f} failed, {s} skipped")
        return p, f, s


class _Skip(Exception):
    pass


def skip(reason):
    raise _Skip(reason)


def browser_available():
    """Best-effort check: import DrissionPage, find a browser exe."""
    try:
        import DrissionPage  # noqa: F401
    except Exception:
        return False
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]
    return any(os.path.exists(p) for p in candidates)


_HARNESS = _Harness()


def run(name, fn):
    return _HARNESS.run(name, fn)


def summary(label="TESTS"):
    return _HARNESS.summary(label)


def test_page_url():
    from pathlib import Path
    p = Path(BASE) / "v07" / "environment" / "html" / "test_page.html"
    return p.as_uri()