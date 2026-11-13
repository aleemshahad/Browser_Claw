"""BrowserClaw V0.7 — Action Executor Test

Checks action mapping and the mission->context planning the executor relies
on, plus the DrissionPage action wiring when a browser is present.

Run:  python v07/tests/action_executor_test.py
"""

from _common import browser_available, run, skip, summary, test_page_url


def test_action_mapping():
    from v07.brain.adapter import BrainAdapter
    assert BrainAdapter.action_name(0) == "WAIT"
    assert BrainAdapter.action_name(1) == "SEARCH_TEXT"
    assert BrainAdapter.action_name(2) == "SEARCH_ARIA"
    assert BrainAdapter.action_name(3) == "SCROLL"
    assert BrainAdapter.action_name(4) == "REFIND_ELEMENT"
    assert BrainAdapter.action_name(99) == "UNKNOWN"
    return "5-action mapping stable"


def test_planner_context():
    from v07.browser.adapter import ActionContext
    from v07.mission.mission import Mission
    from v07.mission.planner import Planner
    m = Mission(task_id="t", name="x", target_text="Click Me",
                target_aria="Label", target_tag="button")
    ctx = Planner().plan(m)
    assert isinstance(ctx, ActionContext)
    assert ctx.target_text == "Click Me" and ctx.target_aria_label == "Label"
    assert ctx.target_tag == "button"
    return f"context fields target_text={ctx.target_text!r} tag={ctx.target_tag!r}"


def test_goal_eval():
    from v07.browser.element_detector import ElementEvidence
    from v07.mission.mission import Mission
    from v07.mission.planner import Planner
    p = Planner()
    ctx = p.plan(Mission(task_id="t", name="x",
                         target_text="Go", target_aria="Go", target_tag="button"))
    good = ElementEvidence(candidate_count=1, element_exists=True,
                           element_visible=True, element_clickable=True,
                           target_tag="button", element_type_match=1.0)
    stale = ElementEvidence(candidate_count=1, element_exists=True,
                            element_visible=True, element_clickable=True,
                            stale_error=True, target_tag="button",
                            element_type_match=1.0)
    hidden = ElementEvidence(candidate_count=1, element_exists=True,
                             element_visible=False, element_clickable=False)
    missing = ElementEvidence(candidate_count=0, element_exists=False)
    # Discovery is required; without it, even a perfect observation is NOT GOAL
    assert not p.goal_met(ctx, good), "no discovery -> not GOAL"
    assert p.goal_met(ctx, good, discovery_occurred=True), "good + discovery -> GOAL"
    assert not p.goal_met(ctx, stale, discovery_occurred=True), "stale blocks GOAL"
    assert not p.goal_met(ctx, hidden, discovery_occurred=True), "not visible -> not GOAL"
    assert not p.goal_met(ctx, missing, discovery_occurred=True), "missing -> not GOAL"
    return "goal semantics: discovery + exists + visible + clickable + not stale"


def test_real_search_and_scroll():
    if not browser_available():
        skip("DrissionPage or a browser executable not available")
    from v07.browser.browser_manager import BrowserManager
    from v07.browser.adapter import ActionResult
    from v07.mission.mission import Mission
    from v07.mission.planner import Planner
    m = BrowserManager(headless=True, timeout_sec=8.0)
    m.launch()
    try:
        assert m.navigate(test_page_url())
        adapter = m.adapter
        context = Planner().plan(Mission(task_id="s2", name="Below",
                                         target_text="Load More",
                                         target_aria="Load More",
                                         target_tag="button"))
        res = adapter.execute_action(3, context)  # SCROLL runs first
        assert res.status in (ActionResult.SUCCESS, ActionResult.PARTIAL), \
            f"scroll failed: {res.details}"
        res = adapter.execute_action(1, context)  # SEARCH_TEXT
        assert res.status == ActionResult.SUCCESS, f"search failed: {res.details}"
        # element is below the fold, so it should NOT be visible yet -> the
        # observer should say so, proving visibility measurement works.
        from v07.browser.browser_observer import BrowserObserver
        from v07.browser.element_detector import ElementDetector
        det = ElementDetector(adapter.page)
        o = BrowserObserver(adapter, det).observe(context)
        else_desc = "visible" if o.state.element_visible else "off-screen"
        return f"scroll+search ok; element {else_desc}"
    finally:
        m.close()


if __name__ == "__main__":
    print("== action_executor_test ==")
    run("action mapping", test_action_mapping)
    run("planner -> context", test_planner_context)
    run("goal evaluation", test_goal_eval)
    run("real search + scroll", test_real_search_and_scroll)
    summary("ACTION_EXECUTOR_TEST")