"""BrowserClaw V0.7 — Integration Test

Runs the FULL real-browser loop (observe -> encode -> decide -> execute ->
reward) against the real Chromium + test page with honest goal detection:
  - s1 solved when the brain actually SEARCHES (fixed-action brain)
  - s1 must NOT solve with a WAIT-only brain (regression for the false positive)
  - frozen-brain run reports its honest outcome (never a WAIT-only "GOAL")
  - s5 REFIND clears the page stale flag so recovery is possible
Requires a real browser; skips cleanly otherwise.

Run:  python v07/tests/integration_test.py
"""

import time

from _common import browser_available, run, skip, summary, test_page_url


def _make_env(max_steps=12, brain=None):
    if not browser_available():
        skip("DrissionPage or a browser executable not available")
    from pathlib import Path
    from v07.brain.action_selector import ActionSelector
    from v07.brain.state_encoder import StateEncoder
    from v07.browser.browser_manager import BrowserManager
    from v07.browser.browser_observer import BrowserObserver
    from v07.browser.element_detector import ElementDetector
    from v07.environment.real_browser_environment import RealBrowserEnvironment
    from v07.memory.decision_log import DecisionLog
    from v07.memory.replay_memory import ReplayMemory
    from v07.mission.planner import Planner
    from v07.recovery.recovery_manager import RecoveryManager
    from v07.recovery.retry_manager import RetryManager

    base = Path(__file__).resolve().parent.parent.parent
    manager = BrowserManager(headless=True, timeout_sec=8.0)
    manager.launch()
    if not manager.navigate(test_page_url()):
        manager.close()
        raise AssertionError("navigation failed")
    time.sleep(0.5)
    if brain is None:
        from v07.brain.adapter import BrainAdapter
        brain = BrainAdapter().load()
    detector = ElementDetector(manager.adapter.page)
    observer = BrowserObserver(manager.adapter, detector)
    env = RealBrowserEnvironment(
        adapter=manager.adapter,
        detector=detector,
        observer=observer,
        brain=brain,
        encoder=StateEncoder(),
        planner=Planner(),
        selector=ActionSelector(),
        memory=ReplayMemory(capacity=500),
        decision_log=DecisionLog(str(base / "results" / "decisions" /
                                     "integration_test.jsonl")),
        recovery=RecoveryManager(),
        retry=RetryManager(),
        max_steps=max_steps,
    )
    return env, manager


def test_s1_search_text_solves():
    """Real browser + honest gate: SEARCH_TEXT achieves GOAL on s1."""
    from v07.tests._env_stub import FakeBrain
    from v07.mission.task_manager import get_mission
    env, manager = _make_env(brain=FakeBrain(actions_sequence=[1, 1]))
    try:
        result = env.run(get_mission("s1"))
        assert result.success, \
            f"s1 failed for SEARCH_TEXT brain: {result.outcome} kind={result.failure_kind}"
        assert any(t.success for t in result.transitions)
        assert [t.action_name for t in result.transitions] == ["SEARCH_TEXT"], \
            f"unexpected first action: {[t.action_name for t in result.transitions]}"
        el = result.avg_latency_ms
        return (f"steps={result.total_steps} reward={result.total_reward:+.3f} "
                f"latency observe={el.get('observe', 0):.1f}ms "
                f"verify={el.get('verify', 0):.1f}ms "
                f"goal_check={el.get('goal_check', 0):.1f}ms")
    finally:
        manager.close()


def test_s1_wait_only_does_not_solve():
    """Regression for the WAIT->GOAL false positive, on a REAL browser."""
    from v07.tests._env_stub import FakeBrain
    from v07.mission.task_manager import get_mission
    env, manager = _make_env(max_steps=3, brain=FakeBrain(actions_sequence=[0, 0, 0]))
    try:
        result = env.run(get_mission("s1"))
        assert not result.success, \
            f"WAIT-only brain must NOT solve s1 in the real browser (got {result.outcome})"
        assert all(not t.success for t in result.transitions), \
            f"false-positive GOAL present: {[t.action_name for t in result.transitions]}"
        return f"outcome={result.outcome} steps={result.total_steps} (honest FAIL)"
    finally:
        manager.close()


def test_s1_frozen_brain_reports_honest_outcome():
    """Frozen brain on real s1: success requires an actual search action."""
    from v07.mission.task_manager import get_mission
    env, manager = _make_env(max_steps=6)
    try:
        result = env.run(get_mission("s1"))
        actions = [t.action_name for t in result.transitions]
        if result.success:
            assert any(a in ("SEARCH_TEXT", "SEARCH_ARIA", "REFIND_ELEMENT")
                       for a in actions), \
                f"GOAL without any search/recovery: {actions}"
        assert result.outcome in ("SUCCESS", "FAILURE"), result.outcome
        return (f"success={result.success} outcome={result.outcome} "
                f"actions={'->'.join(actions)}")
    finally:
        manager.close()


def test_rule_based_solves_real_browser():
    """Default driver: deterministic policy solves s1/s3/s5 on the REAL page."""
    from v07.policies.rule_based import RuleBasedAgent
    from v07.mission.task_manager import get_mission
    agent = RuleBasedAgent()
    for tid in ("s1", "s3", "s5"):
        env, manager = _make_env(max_steps=12, brain=agent)
        try:
            result = env.run(get_mission(tid))
            assert result.success, f"rule-based {tid}: {result.outcome} {result.failure_kind}"
            assert any(t.success for t in result.transitions), f"{tid}: no GOAL transition"
            actions = [t.action_name for t in result.transitions]
            assert any(a in ("SEARCH_TEXT", "SEARCH_ARIA", "REFIND_ELEMENT")
                       for a in actions), f"{tid}: success without discovery: {actions}"
        finally:
            manager.close()
    return "s1/s3/s5 solved via rule-based (discovery present)"


def test_s5_refind_clears_stale_flag():
    """REFIND_ELEMENT must reset window.__nexus_stale so recovery is possible."""
    from v07.mission.task_manager import get_mission
    from v07.mission.planner import Planner
    env, manager = _make_env()
    try:
        mission = get_mission("s5")
        manager.adapter.page.run_js(mission.setup_js)
        time.sleep(2.0)  # let the 1.5s DOM-replace timeout fire
        result = manager.adapter.execute_action(4, Planner().plan(mission))
        assert result.status.value in ("success", "partial"), result.details
        stale = manager.adapter.page.run_js("return !!window.__nexus_stale;")
        assert not stale, "REFIND_ELEMENT must clear window.__nexus_stale"
        return f"refind status={result.status.value}, stale cleared"
    finally:
        manager.close()


if __name__ == "__main__":
    print("== integration_test ==")
    run("s1 SEARCH_TEXT solves (real browser)", test_s1_search_text_solves)
    run("s1 WAIT-only does NOT solve (regression)", test_s1_wait_only_does_not_solve)
    run("s1 frozen brain honest outcome", test_s1_frozen_brain_reports_honest_outcome)
    run("rule-based solves real browser (s1/s3/s5)", test_rule_based_solves_real_browser)
    run("s5 REFIND clears stale flag", test_s5_refind_clears_stale_flag)
    summary("INTEGRATION_TEST")