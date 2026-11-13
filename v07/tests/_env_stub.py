"""BrowserClaw V0.7 — Environment Stub helpers for env-level regression tests.

Builds a minimal RealBrowserEnvironment over scripted observations, so the
failure counter, retry-budget and latency bookkeeping can be exercised without
a real browser. Only the pieces run() touches at the tested points exist.
"""

from dataclasses import dataclass, field

from v07.browser.adapter import BrowserState, ExecutionResult, ActionResult
from v07.browser.element_detector import ElementEvidence
from v07.browser.browser_observer import Observation
from v07.environment.transition import Transition


class _FakePage:
    def run_js(self, *a, **k):
        return None
    def eles(self, *a, **k):
        return []


class _FakeAdapter:
    page = _FakePage()


class _NoopDetector:
    def clear_pin(self):
        pass


@dataclass
class FakeBrain:
    """Scripted brain returning (action, q_values) per decide() call."""
    actions_sequence: list = field(default_factory=lambda: [0])
    _q_names: list = field(default_factory=lambda: [
        "WAIT", "SEARCH_TEXT", "SEARCH_ARIA", "SCROLL", "REFIND_ELEMENT"])
    calls: int = 0

    def decide(self, state):
        action = self.actions_sequence[
            min(self.calls, len(self.actions_sequence) - 1)]
        self.calls += 1
        q = {n: (1.0 if i == action else 0.0)
             for i, n in enumerate(self._q_names)}
        return action, q

    def action_name(self, index):
        return self._q_names[index]


@dataclass
class _ScriptedObserver:
    """BrowserObserver stand-in that always returns the same Observation.

    The observation shape (BrowserState + ElementEvidence) is chosen so
    goal_met, encode, and reward all see consistent "element found, visible
    and clickable" data every step — a step only gains GOAL if the planner's
    new discovery gate is satisfied.
    """
    state: BrowserState = field(default_factory=lambda: BrowserState(
        page_loaded=True, element_visible=True, element_exists=True,
        element_clickable=True, element_count=1))
    evidence: ElementEvidence = field(default_factory=lambda: ElementEvidence(
        candidate_count=1, element_exists=True, element_visible=True,
        element_clickable=True, element_type_match=1.0))

    def observe(self, context, counters=None):
        return Observation(state=self.state, evidence=self.evidence,
                           latency_ms=0.0, raw_url="", raw_title="")

    def set(self, *, state=None, evidence=None):
        if state is not None:
            self.state = state
        if evidence is not None:
            self.evidence = evidence


def make_env(actions, exec_statuses=None, *, max_steps=12, max_retries=3,
             observer=None, brain=None, **kwargs):
    """Return env with a scripted observer + fake brain + stub reward.

    Parameters
    ----------
    actions : list[int]
        Action indices returned by FakeBrain.decide() in order.
    exec_statuses : list[ActionResult] | None
        Status returned by _FakeAdapter.execute_action() per step.
    observer : _ScriptedObserver | None
        If given, used as-is; else a fresh visible-clickable observer is built.
    """
    from v07.brain.action_selector import ActionSelector
    from v07.brain.state_encoder import StateEncoder
    from v07.environment.reward_engine import RewardEngine
    from v07.environment.real_browser_environment import RealBrowserEnvironment
    from v07.mission.planner import Planner
    from v07.recovery.recovery_manager import RecoveryManager
    from v07.recovery.retry_manager import RetryManager

    actions = list(actions)
    n = len(actions)
    exec_statuses = exec_statuses or [ActionResult.SUCCESS] * n
    if brain is None:
        brain = FakeBrain(actions_sequence=actions)
    adapter = _FakeAdapter()
    adapter._exec_status_list = list(exec_statuses)
    adapter._exec_i = [0]

    def _execute(action, context=None):
        idx = min(adapter._exec_i[0], len(adapter._exec_status_list) - 1)
        adapter._exec_i[0] += 1
        return ExecutionResult(
            action=action, status=adapter._exec_status_list[idx])

    adapter.execute_action = _execute
    observer = observer or _ScriptedObserver()

    env = RealBrowserEnvironment(
        adapter=adapter,
        detector=_NoopDetector(),
        observer=observer,
        brain=brain,
        encoder=StateEncoder(),
        planner=Planner(),
        selector=ActionSelector(),
        reward_engine=RewardEngine(),
        recovery=RecoveryManager(),
        retry=RetryManager(max_retries=max_retries),
        max_steps=max_steps,
    )
    return env