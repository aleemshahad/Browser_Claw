"""BrowserClaw V0.7 — Reward Test

Verifies the reward function contract used by the real-browser reward engine:
sparse-positive on success, dense-negative otherwise, terminal bonuses.

Run:  python v07/tests/reward_test.py
"""

from _common import run, summary

from v07.browser.adapter import (
    ActionResult, ExecutionResult, VerificationResult, VerificationStatus,
)
from v07.learning.reward import RealBrowserReward, REWARD_TASK_COMPLETE


def _exec(status):
    return ExecutionResult(action=0, status=status)


def _verif(goal_met, status=None):
    return VerificationResult(
        status=status or (VerificationStatus.GOAL_ACHIEVED if goal_met
                          else VerificationStatus.GOAL_NOT_ACHIEVED),
        goal_met=goal_met,
    )


def test_success_positive():
    r = RealBrowserReward().compute(
        execution_result=_exec(ActionResult.SUCCESS),
        verification_result=_verif(True),
        is_terminal=True, task_success=True, step_number=2, max_steps=12)
    assert r > 0.5, r
    assert r == RealBrowserReward().step_penalty + REWARD_TASK_COMPLETE + 0.0
    return f"reward={r:.3f}"


def test_failure_negative():
    r = RealBrowserReward().compute(
        execution_result=_exec(ActionResult.SUCCESS),
        verification_result=_verif(False),
        is_terminal=True, task_success=False, step_number=12, max_steps=12)
    assert r < 0.0, r
    return f"reward={r:.3f}"


def test_timeout_penalty():
    r = RealBrowserReward().compute(
        execution_result=_exec(ActionResult.TIMEOUT),
        verification_result=_verif(False),
        is_terminal=False, task_success=False, step_number=2, max_steps=12)
    assert r < -0.3, r
    return f"reward={r:.3f}"


def test_engine_wraps_correctly():
    from v07.environment.reward_engine import RewardEngine
    from v07.environment.transition import Transition
    eng = RewardEngine()
    t = Transition(step=1, state=[1] * 13, action_index=0, action_name="WAIT",
                   evidence={"execution_status": "SUCCESS"})
    eng.compute(t, _verif(False), is_terminal=False, task_success=False,
                step_number=1, max_steps=12)
    assert t.reward == RealBrowserReward().step_penalty
    assert t.reward_breakdown.get("step_penalty") == RealBrowserReward().step_penalty
    assert abs(eng.total_reward - t.reward) < 1e-9
    return f"engine total_reward={eng.total_reward:.3f}"


def test_episode_summary():
    s = RealBrowserReward().compute_episode_summary(
        [0.7, -0.1, 0.05], task_success=True, total_steps=3, max_steps=12)
    assert s["task_success"] is True
    assert s["total_reward"] == 0.65
    return f"summary total={s['total_reward']}"


def test_success_breakdown_sums_to_reward():
    """Regression for P8: reported parts must add up to the reward value."""
    core = RealBrowserReward()
    e = _exec(ActionResult.SUCCESS)
    v = _verif(True, VerificationStatus.GOAL_ACHIEVED)
    r = core.compute(e, v, is_terminal=True, task_success=True,
                     step_number=2, max_steps=12)
    parts = core.breakdown(e, v, is_terminal=True, task_success=True,
                           step_number=2, max_steps=12)
    assert abs(sum(parts.values()) - r) < 1e-9, f"{parts} sums to {sum(parts.values())}"
    # the step penalty is NOT silently zeroed on success (old engine bug)
    assert parts["step_penalty"] == core.step_penalty
    assert parts["task_complete"] == REWARD_TASK_COMPLETE
    return f"reward={r:.3f} parts={parts}"


def test_engine_breakdown_consistent():
    """RewardEngine must assert breakdown == reward for every outcome."""
    from v07.environment.reward_engine import RewardEngine
    from v07.environment.transition import Transition
    cases = [
        {"execution_status": "SUCCESS", "goal": True, "term": True, "task": True},
        {"execution_status": "SUCCESS", "goal": False, "term": True, "task": False},
        {"execution_status": "TIMEOUT", "goal": False, "term": False, "task": False},
        {"execution_status": "ERROR", "goal": False, "term": True, "task": False},
    ]
    outcomes = []
    for c in cases:
        eng = RewardEngine()
        t = Transition(step=1, state=[1] * 13, action_index=0, action_name="WAIT",
                       evidence={"execution_status": c["execution_status"]})
        eng.compute(t, _verif(c["goal"]), is_terminal=c["term"],
                    task_success=c["task"], step_number=12, max_steps=12)
        assert abs(sum(t.reward_breakdown.values()) - t.reward) < 1e-9, \
            f"{c}: breakdown {t.reward_breakdown} != reward {t.reward}"
        outcomes.append(float(t.reward))
    return f"breakdown==reward for {len(cases)} outcomes: {outcomes}"


def test_recovery_progress_reward():
    """Progress on a successful-but-not-goal action is positive."""
    core = RealBrowserReward()
    r = core.compute(
        _exec(ActionResult.SUCCESS),
        _verif(False, VerificationStatus.PARTIAL_PROGRESS),
        is_terminal=False, task_success=False, step_number=1, max_steps=12)
    assert r == core.step_penalty + core.progress_reward, r
    return f"reward={r:.3f} ({core.step_penalty} step + {core.progress_reward} progress)"


if __name__ == "__main__":
    print("== reward_test ==")
    run("success is strongly positive", test_success_positive)
    run("terminal failure negative", test_failure_negative)
    run("timeout penalty", test_timeout_penalty)
    run("reward engine wraps core", test_engine_wraps_correctly)
    run("episode summary math", test_episode_summary)
    run("success breakdown sums to reward", test_success_breakdown_sums_to_reward)
    run("engine breakdown consistent", test_engine_breakdown_consistent)
    run("progress reward for recovery", test_recovery_progress_reward)
    summary("REWARD_TEST")