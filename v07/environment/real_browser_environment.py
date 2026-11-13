"""BrowserClaw V0.7 — Real Browser Environment

Runs one mission against the real browser via the frozen V0.6 brain:

    observe -> encode -> decide -> execute -> reward
    repeat until goal_met, terminal failure, or max steps

All timing is measured per stage so reports contain real numbers.
The frozen brain is never retrained here.
"""

import dataclasses
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..brain.adapter import BrainAdapter
from ..brain.action_selector import ActionSelector
from ..brain.state_encoder import StateEncoder
from ..browser.adapter import (
    ActionContext, ActionResult, ExecutionResult, VerificationResult,
    VerificationStatus,
)
from ..browser.browser_observer import BrowserObserver
from ..browser.element_detector import ElementEvidence
from ..memory.decision_log import DecisionLog
from ..mission.mission import Mission
from ..mission.planner import Planner
from ..recovery.failure_detector import FailureDetector, FailureKind
from ..recovery.recovery_manager import RecoveryManager
from ..recovery.retry_manager import RetryManager
from .reward_engine import RewardEngine
from .transition import Transition

logger = logging.getLogger("BrowserClaw.v07.env")

WAIT, SEARCH_TEXT, SEARCH_ARIA, SCROLL, REFIND_ELEMENT = 0, 1, 2, 3, 4


@dataclass
class EpisodeResult:
    task_id: str = ""
    mission_name: str = ""
    success: bool = False
    outcome: str = ""
    total_steps: int = 0
    total_reward: float = 0.0
    final_action: str = ""
    avg_latency_ms: Dict[str, float] = field(default_factory=dict)
    episode_latency_ms: float = 0.0
    transitions: List[Transition] = field(default_factory=list)
    decisions: List[dict] = field(default_factory=list)
    failure_kind: str = ""
    browser_startup_ms: float = 0.0

    def as_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "mission_name": self.mission_name,
            "success": self.success,
            "outcome": self.outcome,
            "total_steps": self.total_steps,
            "total_reward": round(self.total_reward, 4),
            "final_action": self.final_action,
            "failure_kind": self.failure_kind,
            "avg_latency_ms": {k: round(v, 4) for k, v in self.avg_latency_ms.items()},
            "episode_latency_ms": round(self.episode_latency_ms, 3),
            "browser_startup_ms": round(self.browser_startup_ms, 3),
            "action_sequence": [t.action_name for t in self.transitions],
        }


class RealBrowserEnvironment:
    """Full observe-encode-decide-execute-reward loop over a real browser."""

    def __init__(self,
                 adapter,
                 detector,
                 observer: BrowserObserver,
                 brain: BrainAdapter,
                 encoder: StateEncoder,
                 planner: Planner,
                 selector: Optional[ActionSelector] = None,
                 reward_engine: Optional[RewardEngine] = None,
                 memory=None,
                 decision_log: Optional[DecisionLog] = None,
                 recovery: Optional[RecoveryManager] = None,
                 retry: Optional[RetryManager] = None,
                 max_steps: int = 12,
                 timeout_sec: float = 30.0):
        self.adapter = adapter
        self.detector = detector
        self.observer = observer
        self.brain = brain
        self.encoder = encoder
        self.planner = planner
        self.selector = selector or ActionSelector()
        self.reward_engine = reward_engine or RewardEngine()
        self.memory = memory
        self.decision_log = decision_log
        self.recovery = recovery or RecoveryManager()
        self.retry = retry or RetryManager()
        self.failure_detector = FailureDetector()
        self.max_steps = max_steps
        self.timeout_sec = timeout_sec
        self._consecutive_failures = 0
        self._retry_count = 0
        self._ep_start = 0.0

    # ------------------------------------------------------------------
    def reset(self):
        self._consecutive_failures = 0
        self._retry_count = 0
        self._text_searched = False
        self._aria_searched = False
        self._search_succeeded = False
        self._refind_succeeded = False
        self._ep_start = time.time()
        self.reward_engine.reset()
        self.retry.reset()
        self.detector.clear_pin()
        if hasattr(self.brain, "on_episode_start"):
            self.brain.on_episode_start()
        try:
            self.adapter.page.run_js("window.__nexus_stale=false;"
                                     "window.__nexus_page_changed=false;")
        except Exception:
            pass

    def _arm(self, mission: Mission):
        """Run the mission setup script on the shared test page."""
        if not mission.setup_js:
            return
        try:
            self.adapter.page.run_js(mission.setup_js)
            # Setup itself mutates the DOM; clear the mutation flag before looking.
            self.adapter.page.run_js("window.__nexus_page_changed=false;"
                                     "window.__nexus_stale=false;")
        except Exception as e:
            logger.warning("Setup script failed for %s: %s", mission.task_id, e)

    def _counters(self) -> dict:
        return {
            "retry_count": self._retry_count,
            "consecutive_failures": self._consecutive_failures,
            "time_elapsed": time.time() - self._ep_start,
        }

    def _update_failure_count(self, goal_met: bool) -> int:
        """Track consecutive non-goal steps; a goal resets the counter."""
        if goal_met:
            self._consecutive_failures = 0
        else:
            self._consecutive_failures += 1
        return self._consecutive_failures

    def _encode(self, state, evidence: ElementEvidence,
                context: ActionContext) -> "np.ndarray":
        """Encode observation into the frozen 13-feature vector.

        Similarity features follow the frozen brain's training semantics:
        they describe the *last search result*, so a channel reads 0 until a
        SEARCH_TEXT / SEARCH_ARIA action has actually run this episode. The
        static DOM always contains the text/aria, but the brain only learned
        to interpret those channels after it queried them.
        """
        gated = dataclasses.replace(
            evidence,
            text_similarity=evidence.text_similarity if self._text_searched else 0.0,
            aria_similarity=evidence.aria_similarity if self._aria_searched else 0.0,
        )
        return self.encoder.encode(state, gated, context)

    # ------------------------------------------------------------------
    def run(self, mission: Mission, browser_startup_ms: float = 0.0) -> EpisodeResult:
        t_ep0 = time.perf_counter()
        self.reset()
        self._arm(mission)

        context = self.planner.plan(mission)
        result = EpisodeResult(task_id=mission.task_id,
                               mission_name=mission.name,
                               browser_startup_ms=browser_startup_ms)
        lat_observe, lat_encode, lat_decide, lat_exec = [], [], [], []
        lat_observe_post, lat_goal = [], []

        state_vec = None
        next_vec = None
        goal_met = False
        terminal = False
        outcome = "not_finished"
        failure_kind = ""
        failure_reason = ""

        for step in range(1, self.max_steps + 1):
            # ---- observe (pre-action) ----
            t0 = time.perf_counter()
            obs = self.observer.observe(context, counters=self._counters())
            lat_observe.append((time.perf_counter() - t0) * 1000.0)

            # ---- encode ----
            t0 = time.perf_counter()
            state_vec = self._encode(obs.state, obs.evidence, context)
            lat_encode.append((time.perf_counter() - t0) * 1000.0)

            # ---- decide ----
            t0 = time.perf_counter()
            action, q_values = self.brain.decide(state_vec)
            action = self.selector.select(action, q_values)
            lat_decide.append((time.perf_counter() - t0) * 1000.0)

            # ---- execute ----
            t0 = time.perf_counter()
            exec_result = self._execute(action, context, obs.evidence)
            lat_exec.append((time.perf_counter() - t0) * 1000.0)
            self._retry_count += 1
            if action == SEARCH_TEXT:
                self._text_searched = True
            elif action == SEARCH_ARIA:
                self._aria_searched = True
            if exec_result.status == ActionResult.SUCCESS and action in (SEARCH_TEXT, SEARCH_ARIA):
                self._search_succeeded = True
            elif exec_result.status == ActionResult.SUCCESS and action == REFIND_ELEMENT:
                self._refind_succeeded = True

            # ---- verify (post-action re-observe) ----
            t0 = time.perf_counter()
            post_obs = self.observer.observe(context, counters=self._counters())
            lat_observe_post.append((time.perf_counter() - t0) * 1000.0)
            discovery_occurred = self._search_succeeded or self._refind_succeeded

            t1 = time.perf_counter()
            goal_met = self.planner.goal_met(
                context, post_obs.evidence, discovery_occurred)
            lat_goal.append((time.perf_counter() - t1) * 1000.0)
            next_vec = self._encode(post_obs.state, post_obs.evidence, context)

            if goal_met:
                verification = VerificationResult(
                    status=VerificationStatus.GOAL_ACHIEVED,
                    goal_met=True,
                    details={"reason": self.planner.goal_reason(
                        context, post_obs.evidence, discovery_occurred)},
                )
            else:
                verification = VerificationResult(
                    status=VerificationStatus.PARTIAL_PROGRESS,
                    goal_met=False,
                    details={"reason": self.planner.goal_reason(
                        context, post_obs.evidence, discovery_occurred)},
                )

            # ---- reliability bookkeeping ----
            self._update_failure_count(goal_met)

            # ---- retry budget ----
            retry_blocked = False
            if (exec_result.status in (ActionResult.ERROR, ActionResult.FAILURE,
                                       ActionResult.TIMEOUT)) and not goal_met:
                self.retry.record_attempt(self.brain.action_name(action))
                if not self.retry.allow(self.brain.action_name(action)):
                    retry_blocked = True

            is_terminal = goal_met or retry_blocked or (step >= self.max_steps)
            if retry_blocked:
                failure_kind = "retry_exhausted"
                failure_reason = (f"retry budget exhausted for "
                                  f"{self.brain.action_name(action)} at step {step}")
            elif not is_terminal:
                report = self.failure_detector.detect(
                    transition=Transition(step=step, state=np.zeros(13),
                                          action_index=action,
                                          action_name=self.brain.action_name(action)),
                    evidence=post_obs.evidence,
                    consecutive_failures=self._consecutive_failures,
                    step=step,
                    max_steps=self.max_steps,
                )
                if report.terminal:
                    is_terminal = True
                    failure_kind = report.kind.value
                    failure_reason = report.reason

            # ---- reward ----
            transition = Transition(
                step=step,
                state=state_vec,
                action_index=action,
                action_name=self.brain.action_name(action),
                q_values=q_values,
                next_state=next_vec,
                terminal=is_terminal,
                success=goal_met,
                latency_observe_ms=lat_observe[-1],
                latency_encode_ms=lat_encode[-1],
                latency_decide_ms=lat_decide[-1],
                latency_execute_ms=lat_exec[-1],
                evidence={
                    "execution_status": exec_result.status.name,
                    "execution_message": exec_result.error_message or "",
                    "goal_reason": verification.details.get("reason", ""),
                    "candidates": post_obs.evidence.candidate_count,
                },
            )
            transition.evidence["feature_breakdown"] = self.encoder.describe(next_vec)
            self.reward_engine.compute(transition, verification, is_terminal,
                                       goal_met, step, self.max_steps)
            if self.memory is not None:
                self.memory.push(transition)
            result.transitions.append(transition)

            # outcome bookkeeping
            if goal_met:
                outcome = "SUCCESS"
                self.retry.record_success(self.brain.action_name(action))
                break
            if not failure_kind:
                failure_kind = self.failure_detector.detect(
                    transition=transition, evidence=post_obs.evidence,
                    consecutive_failures=self._consecutive_failures, step=step,
                    max_steps=self.max_steps).kind.value or "no_progress"
            if is_terminal:
                outcome = "FAILURE"
                failure_reason = failure_reason or f"step={step}/{self.max_steps} kind={failure_kind}"
                break

        # ---- summary ----
        result.success = goal_met
        result.outcome = outcome
        result.total_steps = len(result.transitions)
        result.total_reward = self.reward_engine.total_reward
        result.failure_kind = failure_kind
        result.episode_latency_ms = (time.perf_counter() - t_ep0) * 1000.0
        result.final_action = (result.transitions[-1].action_name
                               if result.transitions else "")

        result.avg_latency_ms = {
            "observe": float(np.mean(lat_observe)),
            "encode": float(np.mean(lat_encode)),
            "decide": float(np.mean(lat_decide)),
            "execute": float(np.mean(lat_exec)),
            "verify": float(np.mean(lat_observe_post)),
            "goal_check": float(np.mean(lat_goal)),
        }
        if self.decision_log is not None:
            self._write_decision_log(mission, result, failure_reason)
        return result

    # ------------------------------------------------------------------
    def _execute(self, action: int, context, evidence: ElementEvidence) -> ExecutionResult:
        """Execute one action. SCROLL gets targeted scrolling when possible."""
        if action == SCROLL:
            return self._execute_scroll(context or None)
        exec_result = self.adapter.execute_action(action, context)
        if exec_result.status == ActionResult.SUCCESS and action in (SEARCH_TEXT, SEARCH_ARIA):
            self._pin_found(context)
        return exec_result

    def _execute_scroll(self, context) -> ExecutionResult:
        try:
            page = self.adapter.page
            els = []
            if context and context.target_text or (context and context.target_aria_label):
                if context and context.target_text:
                    els = page.eles(f"text:{context.target_text}") or []
                if not els and context and context.target_aria_label:
                    els = page.eles(f"@aria-label={context.target_aria_label}") or []
                if not els and context and context.target_aria_label:
                    els = page.eles(f"text:{context.target_aria_label}") or []
            if not els:
                els = page.eles("button") or []
            if not els:
                page.scroll.down(300)
                return ExecutionResult(action=SCROLL, status=ActionResult.PARTIAL,
                                       details={"scrolled": True, "mode": "page+300"})
            els[0].scroll.to_see()
            time.sleep(0.2)
            return ExecutionResult(action=SCROLL, status=ActionResult.SUCCESS,
                                   details={"scrolled": True, "mode": "to_see"})
        except Exception as e:
            try:
                page = self.adapter.page
                page.scroll.down(300)
                return ExecutionResult(action=SCROLL, status=ActionResult.PARTIAL,
                                       details={"scrolled": True, "mode": "fallback"},
                                       error_message=str(e))
            except Exception:
                return ExecutionResult(action=SCROLL, status=ActionResult.ERROR,
                                       error_message=str(e))

    def _pin_found(self, context):
        """Hold the found element so staleness can be detected later."""
        try:
            page = self.adapter.page
            els = []
            if context and context.target_text:
                els = page.eles(f"text:{context.target_text}") or []
            if not els and context and context.target_aria_label:
                els = page.eles(f"@aria-label={context.target_aria_label}") or []
            if els:
                self.detector.pin_element(els[0])
        except Exception:
            pass

    # ------------------------------------------------------------------
    def _write_decision_log(self, mission: Mission, result: EpisodeResult,
                            failure_reason: str):
        from ..memory.experience import Experience
        if self.decision_log is None:
            return
        self.decision_log.start()
        try:
            for t in result.transitions:
                exp = Experience(
                    task_id=mission.task_id,
                    step=t.step,
                    state=t.state,
                    action_index=t.action_index,
                    action_name=t.action_name,
                    q_values=dict(t.q_values),
                    reward=t.reward,
                    next_state=t.next_state,
                    terminal=t.terminal,
                    success=t.success,
                    outcome=(t.success and "goal_met" or
                             ("recovery" if t.reward < 0 else "progress")),
                    latencies_ms={
                        "observe": round(t.latency_observe_ms, 4),
                        "encode": round(t.latency_encode_ms, 4),
                        "decide": round(t.latency_decide_ms, 4),
                        "execute": round(t.latency_execute_ms, 4),
                    },
                    feature_breakdown=(t.evidence or {}).get("feature_breakdown", {}),
                )
                self.decision_log.write(exp)
        finally:
            self.decision_log.finish()