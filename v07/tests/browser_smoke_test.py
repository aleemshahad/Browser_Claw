"""BrowserClaw V0.7 — Browser Smoke Test

Verifies the real browser layer end-to-end:
  - DrissionPage can launch Chromium (headless)
  - the local test page loads
  - the element detector scans candidates correctly

Skips cleanly when no browser / DrissionPage is installed.
Run:  python v07/tests/browser_smoke_test.py
"""

import time

from _common import browser_available, run, skip, summary, test_page_url


def _browser():
    if not browser_available():
        skip("DrissionPage or a browser executable not available")
    from v07.browser.browser_manager import BrowserManager
    m = BrowserManager(headless=True, timeout_sec=8.0)
    m.launch()
    ok = m.navigate(test_page_url())
    if not ok:
        m.close()
        raise AssertionError("navigation failed")
    return m


def test_launch_and_navigate():
    m = _browser()
    try:
        assert m.adapter is not None
        assert m.startup_time_ms is not None and m.startup_time_ms > 0
        title = m.adapter.page.title
        assert "BrowserClaw" in title, f"unexpected title: {title!r}"
        return f"title={title!r} startup={m.startup_time_ms:.0f}ms"
    finally:
        m.close()


def test_detector_scan():
    m = _browser()
    try:
        from v07.browser.element_detector import ElementDetector
        det = ElementDetector(m.adapter.page)
        ev = det.scan(target_text="Submit Form", target_aria="Submit Form",
                      target_tag="button")
        assert ev.candidate_count >= 1, "no candidates for Submit Form"
        assert ev.element_exists
        assert ev.text_similarity >= 0.9, f"text_similarity={ev.text_similarity}"
        assert ev.element_visible, "Submit Form should be visible at top"
        assert ev.element_clickable
        assert ev.page_loaded
        zero = det.scan(target_text="Definitely-Not-On-Page-12345")
        assert zero.candidate_count == 0, "phantom candidate found"
        return (f"candidates={ev.candidate_count} "
                f"text_sim={ev.text_similarity:.2f} visible={ev.element_visible}")
    finally:
        m.close()


def test_adapter_uses_generic_candidate_selector():
    """Regression for P6: adapter must NOT depend on [data-BrowserClaw-target];
    its coarse element checks use the same generic candidate set as the
    ElementDetector scan."""
    import inspect
    import v07.browser.drissionpage_adapter as DPA
    src = inspect.getsource(DPA)
    assert "data-BrowserClaw-target" not in src, \
        "adapter still queries *[data-BrowserClaw-target]"

    m = _browser()
    try:
        adapter = m.adapter
        count = adapter._count_matching_elements()
        assert count >= 1, f"no generic interactive candidates found (count={count})"
        assert adapter._check_element_visibility(), "candidate must be visible"
        assert adapter._check_clickable(), "candidate must be clickable"
        return f"generic candidates={count}, visible+clickable"
    finally:
        m.close()


if __name__ == "__main__":
    print("== browser_smoke_test ==")
    run("launch + navigate", test_launch_and_navigate)
    run("detector scan", test_detector_scan)
    run("adapter generic candidates", test_adapter_uses_generic_candidate_selector)
    summary("BROWSER_SMOKE_TEST")