"""BrowserClaw V0.7 -- Goal Detection Regression (P1)

Proves the five requirement cases directly at the Planner level, then
verifies the production environment loop wires the discovery flag correctly.

Cases (all six from the corrective pass spec):
  1. WAIT-only run -- no search this episode -> NOT GOAL
  2. SEARCH_TEXT success -> discovery_occurred=True -> GOAL (element ready)
  3. SEARCH_ARIA success -> discovery_occurred=True -> GOAL (element ready)
  4. SEARCH_TEXT FAILURE -> discovery stays False -> NOT GOAL
  5. stale_error=True -> blocked even with discovery -> NOT GOAL
  6. recovery: stale cleared + refind success -> GOAL
"""

from _common import run, summary


def test_wait_only_not_goal():
    """WAIT never sets discovery -> planner must reject even with ready evidence."""
    from v07.browser.element_detector import ElementEvidence
    from v07.browser.adapter import ActionContext
    from v07.mission.planner import Planner
    p = Planner()
    ctx = ActionContext(target_text="Submit Form", target_aria_label="Submit Form",
                        target_tag="button")
    ev = ElementEvidence(
        candidate_count=1, element_exists=True,
        element_visible=True, element_clickable=True,
        element_type_match=1.0, text_similarity=0.0, aria_similarity=0.0)
    assert not p.goal_met(ctx, ev), \
        "WAIT-only: must NOT be GOAL without any search this run"
    return "WAIT -> NOT GOAL"


def test_search_text_success_is_goal():
    from v07.browser.element_detector import ElementEvidence
    from v07.browser.adapter import ActionContext
    from v07.mission.planner import Planner
    p = Planner()
    ctx = ActionContext(target_text="Submit Form", target_aria_label="Submit Form",
                        target_tag="button")
    ev = ElementEvidence(
        candidate_count=1, element_exists=True,
        element_visible=True, element_clickable=True,
        element_type_match=1.0)
    assert p.goal_met(ctx, ev, discovery_occurred=True), \
        "SEARCH_TEXT success + good evidence -> GOAL"
    return "SEARCH_TEXT -> GOAL"


def test_search_aria_success_is_goal():
    from v07.browser.element_detector import ElementEvidence
    from v07.browser.adapter import ActionContext
    from v07.mission.planner import Planner
    p = Planner()
    ctx = ActionContext(target_text="Next Step", target_aria_label="Confirm Action",
                        target_tag="button")
    ev = ElementEvidence(
        candidate_count=1, element_exists=True,
        element_visible=True, element_clickable=True,
        element_type_match=1.0)
    assert p.goal_met(ctx, ev, discovery_occurred=True), \
        "SEARCH_ARIA success + good evidence -> GOAL"
    return "SEARCH_ARIA -> GOAL"


def test_failed_search_blocks_goal():
    from v07.browser.element_detector import ElementEvidence
    from v07.browser.adapter import ActionContext
    from v07.mission.planner import Planner
    p = Planner()
    ctx = ActionContext(target_text="Submit Form", target_aria_label="Submit Form",
                        target_tag="button")
    ev = ElementEvidence(
        candidate_count=1, element_exists=True,
        element_visible=True, element_clickable=True,
        element_type_match=1.0)
    assert not p.goal_met(ctx, ev, discovery_occurred=False), \
        "SEARCH_TEXT failed: discovery never succeeded -> NOT GOAL"
    return "failed search -> NOT GOAL"


def test_stale_blocks_goal():
    from v07.browser.element_detector import ElementEvidence
    from v07.browser.adapter import ActionContext
    from v07.mission.planner import Planner
    p = Planner()
    ctx = ActionContext(target_text="Save Changes", target_aria_label="Save Changes",
                        target_tag="button")
    ev = ElementEvidence(
        candidate_count=1, element_exists=True,
        element_visible=True, element_clickable=True,
        stale_error=True, element_type_match=1.0)
    assert not p.goal_met(ctx, ev, discovery_occurred=True), \
        "stale_error=True must block GOAL even with discovery"
    return "stale -> NOT GOAL"


def test_recovery_after_refind_is_goal():
    from v07.browser.element_detector import ElementEvidence
    from v07.browser.adapter import ActionContext
    from v07.mission.planner import Planner
    p = Planner()
    ctx = ActionContext(target_text="Save Changes", target_aria_label="Save Changes",
                        target_tag="button")
    ev = ElementEvidence(
        candidate_count=1, element_exists=True,
        element_visible=True, element_clickable=True,
        stale_error=False, element_type_match=1.0)
    assert p.goal_met(ctx, ev, discovery_occurred=True), \
        "REFIND cleared stale + element found -> GOAL"
    return "recovery -> GOAL"


def test_env_wait_only_does_not_gain_goal():
    """Real env loop: WAIT-only brain never achieves GOAL across any steps."""
    from v07.tests._env_stub import make_env, _ScriptedObserver, FakeBrain
    from v07.browser.browser_observer import Observation
    from v07.browser.adapter import BrowserState
    from v07.browser.element_detector import ElementEvidence
    from v07.mission.task_manager import get_mission

    obs = _ScriptedObserver()
    env = make_env(
        actions=[0, 0],          # WAIT, WAIT
        exec_statuses=None,      # default SUCCESS
        max_steps=2, max_retries=3,
        observer=obs,
    )
    result = env.run(get_mission("s1"))
    assert not result.success, \
        f"WAIT-only brain must NOT solve s1; got {result.outcome}"
    assert all(not t.success for t in result.transitions), \
        "no transition should have success=True"
    return f"steps={result.total_steps} outcome={result.outcome}"


def test_env_search_text_is_goal():
    """Real env loop: SEARCH_TEXT brain achieves GOAL when evidence is ready."""
    from v07.tests._env_stub import make_env, _ScriptedObserver
    from v07.mission.task_manager import get_mission

    obs = _ScriptedObserver()
    env = make_env(
        actions=[1, 1],          # SEARCH_TEXT, SEARCH_TEXT
        max_steps=2, max_retries=3,
        observer=obs,
    )
    result = env.run(get_mission("s1"))
    assert result.success, \
        f"SEARCH_TEXT brain must solve s1; got {result.outcome} kind={result.failure_kind}"
    assert any(t.success for t in result.transitions), \
        "at least one transition must show success"
    return f"steps={result.total_steps} reward={result.total_reward:+.3f}"


def test_env_search_aria_is_goal():
    from v07.tests._env_stub import make_env, _ScriptedObserver
    from v07.mission.task_manager import get_mission

    obs = _ScriptedObserver()
    env = make_env(
        actions=[2, 2],          # SEARCH_ARIA
        max_steps=2, max_retries=3,
        observer=obs,
    )
    result = env.run(get_mission("s3"))
    assert result.success, \
        f"SEARCH_ARIA brain must solve s3; got {result.outcome}"
    return f"steps={result.total_steps} reward={result.total_reward:+.3f}"


def test_env_stale_blocks_goal_until_recovery():
    """s5: SEARCH_TEXT with stale evidence -> NOT GOAL; REFIND clears stale -> GOAL."""
    from v07.tests._env_stub import make_env, _ScriptedObserver
    from v07.browser.element_detector import ElementEvidence
    from v07.browser.adapter import BrowserState
    from v07.mission.task_manager import get_mission

    stale_ev = ElementEvidence(
        candidate_count=1, element_exists=True,
        element_visible=True, element_clickable=True,
        stale_error=True, element_type_match=1.0)
    stale_state = BrowserState(
        page_loaded=True, element_visible=True, element_exists=True,
        element_clickable=True, element_count=1, stale_error_occurred=True)

    good_ev = ElementEvidence(
        candidate_count=1, element_exists=True,
        element_visible=True, element_clickable=True,
        stale_error=False, element_type_match=1.0)
    good_state = BrowserState(
        page_loaded=True, element_visible=True, element_exists=True,
        element_clickable=True, element_count=1, stale_error_occurred=False)

    obs = _ScriptedObserver(state=stale_state, evidence=stale_ev)
    env = make_env(
        actions=[1, 4],          # SEARCH_TEXT (stale -> no goal), REFIND (clears -> goal)
        max_steps=2, max_retries=3,
        observer=obs,
    )
    orig_observe = obs.observe

    def patched_observe(context, counters=None):
        if env._refind_succeeded:
            obs.state, obs.evidence = good_state, good_ev
        else:
            obs.state, obs.evidence = stale_state, stale_ev
        return orig_observe(context, counters)

    obs.observe = patched_observe
    result = env.run(get_mission("s5"))
    assert result.success, \
        f"REFIND recovery path must solve s5; got {result.outcome} kind={result.failure_kind}"
    actions = [t.action_name for t in result.transitions]
    assert actions == ["SEARCH_TEXT", "REFIND_ELEMENT"], \
        f"expected [SEARCH_TEXT, REFIND_ELEMENT], got {actions}"
    assert not result.transitions[0].success, \
        "SEARCH_TEXT while evidence stale must NOT be a GOAL"
    assert result.transitions[1].success, \
        "REFIND that clears stale must achieve GOAL"
    return f"steps={result.total_steps} actions={'->'.join(actions)}"


if __name__ == "__main__":
    print("== goal_detection_test ==")
    run("WAIT-only -> NOT GOAL", test_wait_only_not_goal)
    run("SEARCH_TEXT success -> GOAL", test_search_text_success_is_goal)
    run("SEARCH_ARIA success -> GOAL", test_search_aria_success_is_goal)
    run("failed search -> NOT GOAL", test_failed_search_blocks_goal)
    run("stale -> NOT GOAL", test_stale_blocks_goal)
    run("recovery/refind -> GOAL", test_recovery_after_refind_is_goal)
    run("env: WAIT-only brain does NOT solve s1", test_env_wait_only_does_not_gain_goal)
    run("env: SEARCH_TEXT brain solves s1", test_env_search_text_is_goal)
    run("env: SEARCH_ARIA brain solves s3", test_env_search_aria_is_goal)
    run("env: s5 stale blocks, REFIND recovers", test_env_stale_blocks_goal_until_recovery)
    summary("GOAL_DETECTION_TEST")
