"""BrowserClaw V0.7 — Observer Test

Checks that BrowserObserver produces a corrected BrowserState + evidence for
the real page: text similarity, aria similarity, visibility, clickability and
page-changed/stale wiring. These are the fields the old adapter got wrong,
so this test is the regression guard for the V0.7 fixes.

Run:  python v07/tests/observer_test.py
"""

from _common import browser_available, run, skip, summary, test_page_url


def _setup():
    if not browser_available():
        skip("DrissionPage or a browser executable not available")
    from v07.browser.browser_manager import BrowserManager
    from v07.browser.browser_observer import BrowserObserver
    from v07.browser.element_detector import ElementDetector
    m = BrowserManager(headless=True, timeout_sec=8.0)
    m.launch()
    if not m.navigate(test_page_url()):
        m.close()
        raise AssertionError("navigation failed")
    adapter = m.adapter
    det = ElementDetector(adapter.page)
    obs = BrowserObserver(adapter, det)
    return m, obs


def test_observe_target_text():
    m, obs = _setup()
    try:
        from v07.browser.adapter import ActionContext
        context = ActionContext(target_text="Submit Form",
                                target_aria_label="Submit Form",
                                target_tag="button")
        o = obs.observe(context)
        assert o.state.element_exists, "element should exist"
        assert o.state.element_visible, "s1 button is on-screen"
        assert o.evidence.text_similarity >= 0.9, \
            f"text similarity {o.evidence.text_similarity}"
        assert o.evidence.aria_similarity >= 0.9, \
            f"aria similarity {o.evidence.aria_similarity}"
        assert o.state.page_loaded
        assert o.state.element_clickable
        return (f"text_sim={o.evidence.text_similarity:.2f} "
                f"aria_sim={o.evidence.aria_similarity:.2f} "
                f"candidates={o.state.element_count}")
    finally:
        m.close()


def test_observe_aria_only():
    """s3: stale text, valid aria -> text_sim low, aria_sim high."""
    m, obs = _setup()
    try:
        from v07.browser.adapter import ActionContext
        context = ActionContext(target_text="Next Step",
                                target_aria_label="Confirm Action")
        o = obs.observe(context)
        assert o.evidence.candidate_count >= 1, "aria candidate must be found"
        assert o.evidence.aria_similarity >= 0.9
        assert o.evidence.text_similarity < 0.8, \
            "stale text must NOT score as a strong text match"
        return (f"text_sim={o.evidence.text_similarity:.2f} "
                f"aria_sim={o.evidence.aria_similarity:.2f} "
                f"candidates={o.evidence.candidate_count}")
    finally:
        m.close()


def test_observe_stale_flag():
    """s5: DOM replacement sets __nexus_stale -> observer reports it."""
    from v07.mission.task_manager import get_mission
    m, obs = _setup()
    try:
        mission = get_mission("s5")
        m.adapter.page.run_js(mission.setup_js)
        m.adapter.page.run_js("window.__nexus_stale=true;")
        from v07.browser.adapter import ActionContext
        from v07.mission.planner import Planner
        context = Planner().plan(mission)
        o = obs.observe(context)
        assert o.state.stale_error_occurred, "stale flag must be observed"
        assert o.evidence.stale_error
        return "stale flag propagated into state"
    finally:
        m.close()


if __name__ == "__main__":
    print("== observer_test ==")
    run("observe target text/aria", test_observe_target_text)
    run("observe aria-only (s3)", test_observe_aria_only)
    run("observe stale flag (s5)", test_observe_stale_flag)
    summary("OBSERVER_TEST")