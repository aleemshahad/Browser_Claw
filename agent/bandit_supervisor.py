"""Contextual Bandit Supervisor for BrowserClaw v09.

Wires the scratch-built Contextual Bandit to supervise CDP execution.
On atomic step failure, encodes a state vector, selects a recovery
action from discrete arms, executes it, and re-evaluates.

Arms: WAIT, ESC_MODAL, SCROLL_DOWN, TRY_FALLBACK_LOCATOR, RELOAD.
"""

import asyncio
import json
import logging
import random
from typing import Any, Dict, List, Optional

from core.browser import CDPEngine
from core import diagnostics
from core.sentinel import (
    composer_is_mounting,
    dismissal_protected,
    encode_context_state,
    ModalSentinel,
)
from core.knowledge.local_explorer import explore, explore_once, RESCUE_INTENTS
from core.xray import capture_xray
from schema.contracts import ActionContract, AtomicStep, RecoveryArm, BanditDecision

logger = logging.getLogger("BrowserClaw.bandit")

# Discrete action arms for recovery
ARMS = RecoveryArm.all()

# Reward weights for bandit learning
REWARD_POSITIVE = 1.0
REWARD_NEGATIVE = -1.0
REWARD_MODAL_DISMISS = 0.5

# Hard ceiling on attempts for one atomic step, independent of what any contract
# asks for. Three attempts is the whole budget: one original try plus two
# recoveries. Past that the same click has told us everything it can tell us, and
# the fourth attempt is where "retry" turns into the blind loop.
HARD_MAX_RETRIES = 2
# Total tries including the local rescue that follows the last retry.
HARD_MAX_ATTEMPTS = HARD_MAX_RETRIES + 2


class ContextualBandit:
    """Simple epsilon-greedy contextual bandit with linear weights."""

    def __init__(self, feature_dim: int = 12, n_arms: int = 5, alpha: float = 0.1):
        self.feature_dim = feature_dim
        self.n_arms = n_arms
        self.alpha = alpha
        # Weight matrix: n_arms x feature_dim
        self.weights: List[List[float]] = [
            [0.0] * feature_dim for _ in range(n_arms)
        ]
        self.arm_counts: List[int] = [0] * n_arms
        self.arm_rewards: List[float] = [0.0] * n_arms

    def _pad_state(self, state_vector: List[float]) -> List[float]:
        """Pad/truncate a state vector to the bandit's feature dimension."""
        if len(state_vector) >= self.feature_dim:
            return state_vector[: self.feature_dim]
        return state_vector + [0.0] * (self.feature_dim - len(state_vector))

    def choose_arm(self, state_vector: List[float],
                   excluded: Optional[List[int]] = None) -> int:
        """Select an arm using epsilon-greedy policy.

        `excluded` masks arms that are known to be actively harmful right now,
        so both the exploration roll and the greedy argmax skip them. The bandit
        then spends the step on WAIT (the composer is merely still assembling)
        instead of on ESC_MODAL, which would cancel the recovery in flight.
        """
        banned = set(excluded or ())
        candidates = [a for a in range(self.n_arms) if a not in banned]
        if not candidates:
            return 0
        epsilon = 0.15
        if random.random() < epsilon:
            return random.choice(candidates)

        sv = self._pad_state(state_vector)
        best_arm = candidates[0]
        best_value = float("-inf")
        for a in candidates:
            value = sum(w * s for w, s in zip(self.weights[a], sv))
            if value > best_value:
                best_value = value
                best_arm = a
        return best_arm

    def update(self, arm: int, state_vector: List[float], reward: float) -> None:
        """Update weights using linear reward-weighted update."""
        self.arm_counts[arm] += 1
        self.arm_rewards[arm] += reward
        sv = self._pad_state(state_vector)
        for i in range(self.feature_dim):
            pred = sum(w * s for w, s in zip(self.weights[arm], sv))
            error = reward - pred
            self.weights[arm][i] += self.alpha * error * sv[i]

    def get_arm_name(self, arm_index: int) -> str:
        """Map arm index to RecoveryArm string."""
        return ARMS[arm_index] if arm_index < len(ARMS) else "WAIT"


class BanditSupervisor:
    """Supervisor that intercepts failed steps and invokes the bandit."""

    def __init__(self, cdp: CDPEngine, contract: ActionContract,
                 policy: Any = None):
        self.cdp = cdp
        self.contract = contract
        # Policy is enforced here, at the only point every step passes through.
        #
        # When no policy is supplied the default `Policy()` is used, and that
        # default has `dry_run=True`. That is deliberate and it is not
        # leniency: with dry_run set, every action is permitted because none of
        # them can reach a third party. The moment a caller runs live
        # (`dry_run=False`) without passing a policy, consequential actions are
        # denied. So the failure mode of forgetting this argument is "publishing
        # stops", never "publishing happens unasked".
        if policy is None:
            from core.policy import Policy as _DefaultPolicy

            policy = _DefaultPolicy()
            logger.warning(
                "BanditSupervisor built without an explicit policy; using the "
                "default (dry_run=%s, live=%s). Consequential actions are "
                "permitted only because this run cannot publish.",
                policy.dry_run, policy.allow_live_actions,
            )
        self.policy = policy
        # One audit list per run, attached to the policy so a decision taken by
        # any caller lands in the same ordered record.
        self.policy_audit: List[Dict[str, Any]] = []
        if getattr(self.policy, "audit_sink", None) is None:
            self.policy.audit_sink = self.policy_audit
        self.bandit = ContextualBandit(feature_dim=12, n_arms=len(ARMS))
        self.step_rewards: Dict[int, float] = {}
        self.recovery_history: List[BanditDecision] = []
        self._failed_steps: List[int] = []
        self._composer_selector: str = ""
        self._last_post_url: str = ""
        # Why the most recent verification could not be evaluated, kept apart
        # from the result so the failure reason can distinguish a broken
        # verifier from a page that genuinely is not in the expected state.
        self._last_verifier_error: Optional[str] = None
        self._last_error: Optional[BaseException] = None
        # Track the current action so TRY_FALLBACK_LOCATOR knows the intent.
        self._current_action: str = ""

    def _gate(self, step: AtomicStep) -> Any:
        """Ask policy about one step, record the answer, spend its budget.

        Kept separate from `execute_step` so the gate cannot be skipped by a
        caller that wants a step's behaviour but not its authorisation.
        """
        from core.policy import PolicyViolation, action_fingerprint

        platform = getattr(self.contract, "target_platform", "") or ""
        fingerprint = action_fingerprint(step.payload)
        decision = self.policy.decide(
            step.action, step_id=step.step_id, detail=platform,
            content_hash=fingerprint,
        )
        if decision.needs_approval:
            logger.warning(
                "Approval required: browserclaw /approve %s --step %s "
                "--target %s --content-hash %s", step.action, step.step_id,
                platform, fingerprint,
            )
        self.policy.record(decision, platform=platform)
        if decision.allowed:
            self.policy.consume(decision)
        elif decision.denied:
            # A DENY is final. It is not a step failure, so it must not reach
            # the retry loop or a recovery arm: those exist to retry a page, and
            # a policy refusal is not a page that misbehaved.
            raise PolicyViolation(
                f"step {step.step_id} ({step.action}) denied by policy: "
                f"{decision.reason} {decision.detail}"
            )
        return decision

    async def execute_step(self, step: AtomicStep, step_idx: int) -> Dict[str, Any]:
        """Execute a single atomic step with bandit-guided recovery.

        If the step passes assertion -> positive reward update.
        If the step fails -> encode state, bandit picks recovery arm.
        """
        step_id = step.step_id
        action = step.action
        self._current_action = action
        locators = step.locators
        payload = dict(step.payload or {})
        assertion = step.assertion
        timeout = step.timeout_sec
        # A HARD ceiling, not a preference. The contract's max_retries is a
        # suggestion the compiler is free to set; this is the number the
        # architecture guarantees. A contract asking for more gets clamped, so
        # no flow can quietly reintroduce an unbounded trial loop.
        max_retries = HARD_MAX_RETRIES

        # A WAIT_UNTIL carries its target in a dedicated schema field rather
        # than the payload, so fold it in once here instead of threading a
        # fifth argument through every `_try_execute` branch.
        if action == "WAIT_UNTIL" and step.condition:
            payload["condition"] = step.condition

        # A state wait is not retried. If `POST_MOUNTED` did not become true
        # within its deadline, the page is in some other state, and waiting for
        # the same thing again for another 45s reports nothing new — it just
        # converts one clear diagnosis into three late ones. For a banner that
        # is the difference between a 3-minute cycle and a 9-minute one.
        if action == "WAIT_UNTIL":
            max_retries = 0

        # Cleared per step, never per run: a verifier that blew up on step 2
        # must not label step 3's perfectly ordinary page failure.
        self._last_verifier_error = None
        self._last_error = None

        for attempt in range(max_retries + 1):
            result = await self._try_execute(action, locators, payload, timeout)
            if assertion:
                passed = await self._check_assertion(result, assertion)
            else:
                # No assertion declared does NOT mean "assume success". Every
                # branch of `_try_execute` reports an honest `success`, and a
                # bare `else True` here made every step pass unconditionally --
                # which silently disabled the entire verification layer, the
                # retries that depend on it, and the honest COMPLETED/FAILED
                # states that the whole verification contract rests on. A
                # `WAIT_UNTIL POST_MOUNTED` that timed out was reported as
                # PASSED, which is precisely the "dismissed dialog looks like a
                # published post" case this architecture exists to prevent.
                passed = bool(result.get("success", False))

            if passed:
                reward = REWARD_POSITIVE
                # No bandit update here: the bandit learns from RECOVERY arm
                # outcomes (see the failure branch). Feeding it `step_idx` as
                # an arm index overflowed arm_counts on the 6th step.
                self.step_rewards[step_id] = reward
                logger.info("Step %d PASSED on attempt %d, reward=%.1f", step_id, attempt, reward)
                return {
                    "step_id": step_id,
                    "status": "PASSED",
                    "attempts": attempt + 1,
                    "reward": reward,
                    "result": result,
                }

            # Step failed
            logger.warning("Step %d FAILED on attempt %d", step_id, attempt)
            self._failed_steps.append(step_id)

            if attempt < max_retries:
                # Encode state and choose recovery arm
                state_vector = await encode_context_state(self.cdp, step_idx)
                # Never hand the bandit ESC_MODAL while the page is mid-transition:
                # at that moment a real composer or a confirming post genuinely
                # looks like a modal, and dismissing it destroys the very thing
                # this step is waiting for.
                excluded = (
                    [ARMS.index("ESC_MODAL")]
                    if dismissal_protected() else []
                )
                arm_idx = self.bandit.choose_arm(state_vector, excluded=excluded)
                arm_name = self.bandit.get_arm_name(arm_idx)

                # Execute recovery arm
                recovery_result = await self._execute_recovery(arm_name)
                reward = REWARD_NEGATIVE
                if arm_name == "ESC_MODAL" and recovery_result:
                    reward = REWARD_MODAL_DISMISS

                self.bandit.update(arm_idx, state_vector, reward)
                decision = BanditDecision(
                    contract_id=self.contract.contract_id,
                    step_id=step_id,
                    chosen_arm=arm_name,
                    state_vector=state_vector,
                    confidence=0.0,
                    reasoning=f"Step {step_id} failed, recovery arm {arm_name} chosen",
                )
                self.recovery_history.append(decision)
                logger.info("Recovery: arm=%s, reward=%.1f", arm_name, reward)
            else:
                # Out of attempts. The reason recorded here is the only
                # evidence a later cycle or a human gets about why this step
                # failed, so it is built explicitly instead of being a generic
                # string. A broken verifier is named as such, because "the
                # element was not there" would be a lie about the page.
                reason = self._failure_reason(result, assertion, action)
                logger.error(
                    "Step %d (%s) exhausted all %d attempts -- %s",
                    step_id, action, max_retries + 1, reason,
                )
                rescued = await self._doctor_rescue(action, reason)
                if rescued:
                    retry = await self._try_execute(action, locators, payload, timeout)
                    passed_after_rescue = (
                        await self._check_assertion(retry, assertion)
                        if assertion else retry.get("success", False)
                    )
                    if passed_after_rescue:
                        self.step_rewards[step_id] = REWARD_POSITIVE
                        logger.info("Step %d recovered by local explorer", step_id)
                        return {
                            "step_id": step_id,
                            "status": "PASSED",
                            "attempts": max_retries + 2,
                            "reward": REWARD_POSITIVE,
                            "result": retry,
                        }
                self.step_rewards[step_id] = REWARD_NEGATIVE
                return {
                    "step_id": step_id,
                    "status": "FAILED",
                    "action": action,
                    "attempts": max_retries + 1,
                    "reward": REWARD_NEGATIVE,
                    "reason": reason,
                    "detail": diagnostics.describe_error(
                        self._last_error, context=f"step {step_id} {action}",
                    ) if self._last_error else {},
                }

        # Should not reach here
        return {"step_id": step_id, "status": "ERROR"}

    async def _try_execute(self, action: str, locators: List[Dict],
                           payload: Dict, timeout: float) -> Dict[str, Any]:
        """Attempt to execute the action via CDP."""
        state_vector = await encode_context_state(self.cdp, 0)

        if action == "CLICK":
            selector = locators[0].get("value", "") if locators else ""
            success = await self.cdp.click(selector)
            return {
                "action": action,
                "success": success,
                "selector": json.dumps(selector),
                "state_vector": state_vector,
            }

        elif action == "TYPE":
            # ENSURE_COMPOSER already proved which selector exists on this
            # platform, so prefer it over the contract's generic guess (a
            # dialog-scoped selector is wrong on feeds without a dialog).
            selector = self._composer_selector or (
                locators[0].get("value", "") if locators else ""
            )
            if not selector:
                return {"action": action, "success": False, "state_vector": state_vector}
            text = payload.get("text", "")
            delay = payload.get("human_delay_ms", 50)
            # Wipe the editor first so a retried TYPE replaces the draft instead
            # of appending to it. LinkedIn's ProseMirror editor silently drops
            # characters on a long paste, so a retry without this produced a
            # doubled, garbled post that still read as "some text present".
            try:
                await self.cdp.clear_element(selector)
            except Exception:
                pass
            ok = await self.cdp.type_text(selector, text, delay)
            # Live read-back from the composer so VALUE_CONTAINS verifies the
            # caption really landed (no Enter -> no publish; safe).
            read_js = (
                "(() => { const root = document.querySelector("
                + json.dumps(selector)
                + "); if (!root) return ''; "
                "const cn = root.querySelector('.notranslate') || root; "
                "const parts = []; "
                "cn.childNodes.forEach(n => { if (n.nodeType === 3) parts.push(n.textContent); "
                "else parts.push(n.textContent || ''); }); "
                "return parts.join('').trim(); })()"
            )
            read_res = await self.cdp.eval_js(read_js)
            actual_text = read_res if isinstance(read_res, str) else ""

            # A rich-text editor can swallow characters on a long paste, so the
            # read-back has to be compared, not just checked for non-emptiness.
            # Retry internally a couple of times before letting the contract's
            # own retry logic see a failure.
            def _matches(found: str) -> bool:
                if not found:
                    return False
                if found.strip() == text.strip():
                    return True
                # A rich editor may add trailing whitespace or a stray newline.
                norm = " ".join(found.split())
                return norm == " ".join(text.split())

            for _ in range(2):
                if _matches(actual_text):
                    break
                logger.warning(
                    "TYPE read-back mismatch (%d vs %d chars), retyping",
                    len(actual_text), len(text),
                )
                try:
                    await self.cdp.clear_element(selector)
                except Exception:
                    pass
                ok = await self.cdp.type_text(selector, text, delay)
                read_res = await self.cdp.eval_js(read_js)
                actual_text = read_res if isinstance(read_res, str) else ""
            return {
                "action": action,
                "success": ok and _matches(actual_text),
                "text": actual_text,
                "expected": text,
                "state_vector": state_vector,
            }

        elif action == "SCROLL":
            import asyncio as _aio
            delta = payload.get("delta_y", -100)
            before = await self.cdp.eval_js("window.scrollY || 0")
            success = await self.cdp.scroll(delta)
            await _aio.sleep(0.3)
            after = await self.cdp.eval_js("window.scrollY || 0")
            moved = bool(after is not None and before is not None and after != before)
            return {
                "action": action,
                "success": success and moved,
                "delta": (after or 0) - (before or 0),
                "scrollY_before": before,
                "scrollY_after": after,
                "state_vector": state_vector,
            }

        elif action == "POST":
            platform = payload.get("platform", "facebook")
            ok = await self._click_post(platform, timeout)
            return {
                "action": action,
                "success": ok,
                "state_vector": state_vector,
            }

        elif action == "ATTACH_BANNER":
            platform = payload.get("platform", "facebook")
            ok = await self._attach_banner(platform, payload.get("path", ""), timeout)
            return {
                "action": action,
                "success": ok,
                "state_vector": state_vector,
            }

        elif action == "CAPTURE_POST_URL":
            url = await self._capture_post_url(
                payload.get("platform", "facebook"), payload.get("text", "")
            )
            return {
                "action": action,
                "success": bool(url),
                "url": url,
                "state_vector": state_vector,
            }

        elif action == "POST_COMMENT":
            platform = payload.get("platform", "facebook")
            ok = await self._click_post_comment(
                platform, payload.get("text", ""), timeout
            )
            return {
                "action": action,
                "success": ok,
                "state_vector": state_vector,
            }

        elif action == "ASSERT_MISSING":
            selector = locators[0].get("value", "") if locators else ""
            if not selector:
                return {"action": action, "success": True, "state_vector": state_vector}
            exists = await self.cdp.eval_js(
                f"!!document.querySelector({json.dumps(selector)})"
            )
            return {
                "action": action,
                "success": not bool(exists),
                "selector": json.dumps(selector),
                "state_vector": state_vector,
            }

        elif action == "NAVIGATE":
            url = payload.get("url", "")
            wait_sec = float(payload.get("wait_sec", 3.0))
            success = await self.cdp.navigate(url, wait_sec)
            return {
                "action": action,
                "success": success,
                "url": url,
                "state_vector": state_vector,
            }

        elif action == "ENSURE_COMPOSER":
            platform = payload.get("platform", "facebook")
            ok = await self._ensure_composer(
                timeout,
                clear=bool(payload.get("clear", False)),
                platform=platform,
            )
            return {
                "action": action,
                "success": ok,
                "selector": json.dumps(
                    getattr(self, "_composer_selector", "")
                ),
                "state_vector": state_vector,
            }

        elif action == "WAIT_UNTIL":
            return await self._wait_until(payload, timeout)

        elif action == "WAIT":
            # Retained for the bandit's own recovery arm, not for user flows.
            # A flow that wants to wait for something declares WAIT_UNTIL and a
            # condition; sleeping a fixed span is never a proof of anything.
            secs = payload.get("seconds", 1.0)
            import asyncio
            await asyncio.sleep(secs)
            return {"action": action, "success": True, "state_vector": state_vector}

        elif action == "HOTKEY":
            keys = payload.get("keys", []) or []
            if not isinstance(keys, (list, tuple)):
                return {"action": action, "success": False, "state_vector": state_vector}
            allowed_keys = {"Enter", "Escape", "Tab", "Backspace", "Delete",
                            "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"}
            dispatched = 0
            for item in keys:
                key = str(item)
                if key not in allowed_keys and not (len(key) == 1 and key.isprintable()):
                    logger.warning("Rejected unsafe HOTKEY value: %r", key[:32])
                    return {"action": action, "success": False,
                            "state_vector": state_vector}
                await self.cdp.eval_js(
                    "document.dispatchEvent(new KeyboardEvent('keydown', "
                    "{key: " + json.dumps(key) + "}))"
                )
                dispatched += 1
            return {"action": action, "success": bool(dispatched) or not keys,
                    "state_vector": state_vector}

        return {"action": action, "success": False, "state_vector": state_vector}

    async def _wait_until(self, payload: Dict[str, Any],
                          timeout: float) -> Dict[str, Any]:
        """Block on a named state condition, then diagnose if it never comes.

        This is the step type that makes the pipeline state-driven. It succeeds
        the instant the declared state is observed true, and its cost is
        whatever the page actually took, not a number someone guessed.

        On timeout the response is the part that matters. A bare "failed" is
        indistinguishable across a login wall, a validation error, a paywall, and
        a platform redesign — and those need four different fixes. So the timeout
        path captures an x-ray, asks Gemini to read the screen, and reports what
        it actually saw.
        """
        from core.conditions import get_condition
        from core.sentinel import clear_composer_mounting, note_post_submitting

        condition = str(payload.get("condition") or "").strip().upper()
        args = payload.get("args") if isinstance(payload.get("args"), dict) else {}
        cond = get_condition(condition)
        if cond is None:
            # A bad condition name is a config error. Say so plainly instead of
            # spending the budget discovering the same thing 120 times.
            return {
                "action": "WAIT_UNTIL",
                "success": False,
                "error": f"Unknown condition {condition!r}",
                "state_vector": await encode_context_state(self.cdp, 0),
            }

        # A wait on the composer disappearing must not let the Sentinel dismiss
        # the very dialog whose disappearance it is waiting for.
        if cond.transient:
            note_post_submitting(max(5.0, float(timeout) + 5.0))
        else:
            clear_composer_mounting()

        logger.info("WAIT_UNTIL %s (deadline %.1fs)", condition, timeout)
        result = await self.cdp.wait_until(
            condition, timeout_sec=timeout, args=args,
        )

        if result.get("satisfied"):
            return {
                "action": "WAIT_UNTIL",
                "success": True,
                "condition": condition,
                "elapsed_ms": result.get("elapsed_ms"),
                "polls": result.get("polls"),
                "state_vector": await encode_context_state(self.cdp, 0),
            }

        if cond.transient:
            clear_composer_mounting()

        diagnosis = await self._diagnose_timeout(condition, timeout)
        logger.error(
            "WAIT_UNTIL %s timed out after %.1fs (%d polls): %s",
            condition, timeout, int(result.get("polls") or 0),
            diagnosis.get("summary", "no diagnosis available"),
        )
        return {
            "action": "WAIT_UNTIL",
            "success": False,
            "condition": condition,
            "timed_out": True,
            "elapsed_ms": result.get("elapsed_ms"),
            "polls": result.get("polls"),
            "diagnosis": diagnosis,
            "state_vector": await encode_context_state(self.cdp, 0),
        }

    async def _diagnose_timeout(self, condition: str, timeout: float
                                ) -> Dict[str, Any]:
        """Capture an x-ray and interrogate the DOM locally for diagnosis.

        No LLM is consulted. Returns local signals: url, title, presence of
        composer/publish button/modal/login-wall indicators.
        """
        from core.knowledge.platform_signatures import (
            TEXTBOX_QUERY, PUBLISH_KEYWORDS, TRIGGER_KEYWORDS,
        )

        out: Dict[str, Any] = {"summary": "", "xray": "", "local": {}}

        # Capture x-ray for human evidence (local only, never sent to LLM).
        try:
            xray = await capture_xray(self.cdp)
        except Exception as exc:
            logger.warning("X-ray capture failed: %s", exc)
            xray = None
        if xray:
            out["xray"] = xray
            logger.info("X-ray saved to %s", xray)

        # Local DOM interrogation: single round-trip, bounded script.
        probe_js = (
            "(() => { "
            "const url = location.href; "
            "const title = document.title || ''; "
            "const hasComposer = !!document.querySelector(" + json.dumps(TEXTBOX_QUERY) + "); "
            "const hasPublish = !!document.querySelector(" + json.dumps("[role='button'], button") + "); "
            "const hasModal = !!document.querySelector('[role=\"dialog\"], [role=\"alertdialog\"]'); "
            "const hasLogin = !!document.querySelector('input[type=\"password\"]'); "
            "return {url, title, hasComposer, hasPublish, hasModal, hasLogin}; "
            "})()"
        )
        try:
            local = await self.cdp.eval_js(probe_js, timeout_sec=5.0)
            if isinstance(local, dict):
                out["local"] = local
        except Exception as exc:
            logger.warning("Local diagnosis probe failed: %s", exc)
            out["local"] = {"error": str(exc)}

        # Build a human-readable summary from local signals.
        local = out["local"]
        if local.get("hasLogin"):
            out["summary"] = f"WAIT_UNTIL {condition} timeout: login wall detected"
        elif local.get("hasModal"):
            out["summary"] = f"WAIT_UNTIL {condition} timeout: modal overlay present"
        elif local.get("hasComposer"):
            out["summary"] = f"WAIT_UNTIL {condition} timeout: composer present but condition unmet"
        elif local.get("hasPublish"):
            out["summary"] = f"WAIT_UNTIL {condition} timeout: publish button present but condition unmet"
        elif local.get("url"):
            out["summary"] = f"WAIT_UNTIL {condition} timeout: on {local['url']} (no composer/publish/modal)"
        else:
            out["summary"] = f"WAIT_UNTIL {condition} timeout: page did not answer"

        return out

    async def _ensure_composer(self, timeout: float, clear: bool = False,
                              platform: str = "facebook") -> bool:
        """Make sure the platform's composer exists and is open.

        On most feeds the composer is collapsed: the `contenteditable` textbox
        is only injected into the DOM after the compose trigger is clicked. We
        click with a REAL CDP mouse event (React ignores synthetic JS events)
        and poll until the textbox actually appears.

        With `clear=True` the box is emptied first so a re-run never appends
        onto a previous draft.
        """
        from core.semantic_finder import find_composer

        composer_sel = await find_composer(self.cdp, timeout=max(timeout, 10.0))
        if not composer_sel:
            logger.warning("[%s] could not open a composer", platform)
            return False

        if clear:
            await self._clear_composer(composer_sel)
        self._composer_selector = composer_sel
        return True

    async def _clear_composer(self, composer_sel: str) -> bool:
        """Empty the composer so each run starts from a clean draft."""
        ok = await self.cdp.clear_element(composer_sel)
        if ok:
            logger.info("Composer cleared before typing")
        else:
            logger.warning("Could not clear composer: %s", composer_sel)
        return ok

    async def _click_post(self, platform: str, timeout: float) -> bool:
        """Click the platform's real publish button.

        The button is only enabled once there is text, so we probe for a
        visible, non-disabled control. The following `ASSERT_MISSING` step is
        what actually verifies the publish landed.
        """
        from core.semantic_finder import find_publish_button

        clicked = await find_publish_button(self.cdp, timeout=max(timeout, 10.0))
        if not clicked:
            logger.warning("[%s] no semantic publish action found", platform)
            return False
        await asyncio.sleep(0.5)
        return True

    async def _attach_banner(self, platform: str, path: str,
                             timeout: float) -> bool:
        """Use the platform's hidden image input and CDP native file assignment."""
        from pathlib import Path
        from agent.platform_specs import get_spec

        # Each platform hides a different image input, so prefer the spec's
        # selector and keep the generic attribute match as a fallback.
        file_input = "input[type='file']"
        spec = get_spec(platform) or {}
        file_input = (
            (spec.get("media") or {}).get("file_input") or file_input
        )
        if not path or not Path(path).is_file():
            logger.error("[%s] banner file or image input selector is unavailable", platform)
            return False
        if not await self.cdp.wait_for_selector(file_input, timeout_sec=2.0):
            from core.semantic_finder import _click_matching
            await _click_matching(
                self.cdp, "[role='button'], button, label, div",
                ("photo", "image", "media", "attach"),
            )
            await self.cdp.wait_for_selector(file_input, timeout_sec=timeout)
        if not await self.cdp.wait_for_selector(file_input, timeout_sec=2.0):
            logger.error("[%s] image file input did not appear", platform)
            return False
        if not await self.cdp.set_file_input_files(
            file_input, [str(Path(path).resolve())]
        ):
            return False
        # CDP accepting the assignment is not the same as the image appearing.
        # Facebook re-renders its composer asynchronously, so the input can be
        # handed a valid file and still produce no thumbnail, and a post that
        # went out with no artwork is a published post that cannot be taken
        # back. Reporting the attach as done without looking made a Facebook
        # cycle pass with reward while the banner was silently absent.
        return await self._confirm_media_attached(platform, timeout)

    async def _confirm_media_attached(self, platform: str, timeout: float) -> bool:
        """Wait for the platform to actually render a preview of what we attached.

        The probe looks for an <img> that is not the platform's own chrome, or an
        explicitly marked preview, rather than any image at all: every one of
        these pages is full of avatars and icons, so counting images would pass
        on a page where our own upload silently failed.
        """
        # Platform-specific selectors (most reliable first)
        preview_selectors = (
            "div[aria-label='Photo/video preview'] img",
            "div[data-testid='swipeable-area-media-viewer'] img",
            "img[alt='Photo preview']",
            "div[aria-describedby*='local_image'] img",
            "div[data-testid='media'] img",
        )
        # Generic fallback: any img inside the composer dialog.
        # Facebook, X, and LinkedIn all render the preview inside the dialog.
        fallback_selectors = (
            "div[role='dialog'] img",
            "div[role='dialog'] [data-testid*='media'] img",
        )
        deadline = asyncio.get_running_loop().time() + min(timeout, 15.0)
        while True:
            # Try platform-specific selectors first
            for selector in preview_selectors:
                try:
                    if await self.cdp.eval_js(
                        "(() => { const el = document.querySelector("
                        + json.dumps(selector) + "); if (!el) return false; "
                        "const r = el.getBoundingClientRect(); "
                        "return r.width > 8 && r.height > 8; })()",
                        timeout_sec=3.0,
                    ):
                        logger.info("[%s] image preview rendered (%s)", platform, selector)
                        return True
                except Exception:
                    continue
            # Generic fallback: composer dialog images
            for selector in fallback_selectors:
                try:
                    if await self.cdp.eval_js(
                        "(() => { const el = document.querySelector("
                        + json.dumps(selector) + "); if (!el) return false; "
                        "const r = el.getBoundingClientRect(); "
                        "return r.width > 8 && r.height > 8; })()",
                        timeout_sec=3.0,
                    ):
                        logger.info("[%s] image preview rendered (fallback: %s)", platform, selector)
                        return True
                except Exception:
                    continue
            if asyncio.get_running_loop().time() >= deadline:
                logger.error(
                    "[%s] artwork was assigned to the file input but no preview "
                    "rendered; treating the attach as failed rather than "
                    "publishing a post with no image", platform,
                )
                return False
            await asyncio.sleep(0.25)

    async def _capture_post_url(self, platform: str, post_text: str = "") -> str:
        """Grab the permalink of the post we just published.

        Needed because the feed often re-renders right after publishing, which
        scrolls our own post out of view. With the permalink the comment step
        can navigate straight back to it.
        """
        from core.semantic_finder import find_post_permalink

        href = await find_post_permalink(self.cdp, post_text)
        if href:
            self._last_post_url = href.strip()
            logger.info("[%s] captured this cycle's post URL %s", platform, self._last_post_url)
            return self._last_post_url
        logger.warning("[%s] could not capture a post URL", platform)
        return ""

    async def _click_post_comment(self, platform: str, text: str,
                                  timeout: float = 20.0) -> bool:
        """Publish the first comment under our own just-posted content.

        The comment editor is only mounted after a Comment/Reply control is
        pressed, so this opens it, types the CTA, and submits. If the post has
        scrolled out of view we first navigate back to its captured permalink.
        Returns True only when the text is read back from the editor.
        """
        from core.semantic_finder import find_comment_box

        if self._last_post_url:
            logger.info("[%s] post out of view, returning to %s",
                        platform, self._last_post_url)
            if not await self.cdp.navigate(self._last_post_url, wait_sec=4.0):
                logger.warning("[%s] could not open this cycle's post permalink", platform)
                return False
        box_sel = await find_comment_box(self.cdp, timeout=timeout)
        if not box_sel:
            logger.warning("[%s] no comment box found", platform)
            return False

        if not await self.cdp.type_text(box_sel, text, 35):
            logger.warning("[%s] could not type the comment", platform)
            return False

        submitted = False
        if await self.cdp.click_text("Comment", tag="button, [role='button']", exact=False):
            logger.info("[%s] comment submitted semantically", platform)
            submitted = True
        if not submitted and await self.cdp.press_key("Enter"):
            logger.info("[%s] comment submitted via Enter", platform)
            submitted = True
        if not submitted:
            return False

        expected = " ".join(text.split())
        deadline = asyncio.get_running_loop().time() + max(timeout, 12.0)
        while asyncio.get_running_loop().time() < deadline:
            found = await self.cdp.eval_js(
                "(() => { const expected = " + json.dumps(expected) + "; "
                "return (document.body.innerText || '').replace(/\\s+/g, ' ').includes(expected); })()",
                timeout_sec=5.0,
            )
            if found:
                logger.info("[%s] first comment verified", platform)
                return True
            await asyncio.sleep(1.0)
        logger.error("[%s] submitted comment did not appear in the post", platform)
        return False

    async def _local_rescue(self, action: str, reason: str = "") -> bool:
        """Escalate semantic intent failures to deterministic local exploration.

        `reason` is the concise failure summary (logged for the operator).
        No LLM is consulted. Uses the offline locator table and local explorer.
        """
        intent = RESCUE_INTENTS.get(action)
        if not intent:
            return False
        platform = getattr(self.contract, "target_platform", "") or ""

        outcome = await explore(
            self.cdp, intent, platform,
            attempts=2, backoff_sec=15.0,
        )
        if outcome.ok:
            state = await encode_context_state(self.cdp, 0)
            self.bandit.update(0, state, REWARD_MODAL_DISMISS)
            logger.info("Step %s recovered by local explorer (%s -> %s)",
                        action, intent, outcome.selector)
            return True
        # explore() already logs [LOCAL_SKIP: Element not ready]
        return False

    # Deprecated alias for test compatibility. Tests patch this name.
    async def _doctor_rescue(self, action: str, reason: str = "") -> bool:
        """Deprecated: use _local_rescue. Kept for test patching compatibility."""
        return await self._local_rescue(action, reason)

    def _failure_reason(self, result: Dict, assertion: str, action: str) -> str:
        """Say why the step failed, distinguishing a page failure from a broken check.

        `VerifierError` means the assertion could not be evaluated at all. That
        is not the page's fault, and reporting it as "not found" sends recovery
        off to dismiss modals and scroll on a page that may have been perfect.
        """
        if self._last_verifier_error:
            return (
                f"verifier could not evaluate {assertion or 'the assertion'} for "
                f"{action}: {self._last_verifier_error}"
            )
        detail = ""
        if isinstance(result, dict):
            raw = result.get("error") or result.get("reason") or ""
            if raw:
                detail = diagnostics.capped(str(raw))
        return detail or f"{action} did not satisfy {assertion or 'its assertion'}"

    async def _check_assertion(self, result: Dict, assertion: str) -> bool:
        """Verify the step's assertion condition."""
        if not assertion:
            return True
        try:
            if assertion == "EXISTS":
                sel = result.get("selector", "")
                if sel:
                    exists = await self.cdp.eval_js(f"!!document.querySelector({sel})")
                    return bool(exists)
                return result.get("success", False)
            elif assertion == "DISAPPEARS":
                sel = result.get("selector", "")
                if not sel:
                    return result.get("success", False)
                # The composer animates closed after a publish, so poll for a
                # bounded window instead of sampling once and giving up.
                loop = asyncio.get_running_loop()
                deadline = loop.time() + 8.0
                while True:
                    exists = await self.cdp.eval_js(
                        f"!!document.querySelector({sel})", timeout_sec=5.0
                    )
                    if not exists:
                        return True
                    if loop.time() >= deadline:
                        return False
                    await asyncio.sleep(0.8)
            elif assertion == "VALUE_CONTAINS":
                actual = result.get("text", "") or ""
                expected = result.get("expected", "") or ""
                if expected:
                    return expected.strip() in actual.strip()
                return bool(actual.strip())
            elif assertion == "SCROLLED":
                return bool(result.get("delta", 0) > 0)
            elif assertion == "VERIFIED":
                return bool(result.get("success", False))
        except Exception as exc:
            # A check that could not run is not the same as a check that
            # returned false. Recording it means the step's failure reason can
            # say so, instead of charging a CDP timeout to the page and sending
            # recovery to fight a page that was already correct.
            self._last_error = exc
            self._last_verifier_error = diagnostics.as_verifier_error(
                exc, context=f"verifying {assertion}",
            )
            logger.warning(
                "Verifier for %s could not run: %s", assertion,
                self._last_verifier_error,
            )
            return False
        return result.get("success", False)

    async def _execute_recovery(self, arm: str) -> bool:
        """Execute a recovery action based on the chosen arm."""
        if arm == "WAIT":
            import asyncio
            await asyncio.sleep(2.0)
            return True
        elif arm == "ESC_MODAL":
            return await ModalSentinel.dismiss_modal(self.cdp)
        elif arm == "SCROLL_DOWN":
            return await self.cdp.scroll(-200)
        elif arm == "TRY_FALLBACK_LOCATOR":
            intent = RESCUE_INTENTS.get(self._current_action)
            if not intent:
                return False
            platform = getattr(self.contract, "target_platform", "") or ""
            outcome = await explore_once(self.cdp, intent, platform, use_anchor=False)
            return outcome.ok
        elif arm == "RELOAD":
            await self.cdp.eval_js("location.reload()")
            import asyncio
            await asyncio.sleep(2.0)
            return True
        return False

    async def supervise(self) -> Dict[str, Any]:
        """Run full contract supervision with bandit recovery.

        Returns a summary dict with pass/fail status and rewards.

        Two outcomes stop the contract before its steps run:

          * a step needs approval -> `PAUSED_FOR_HUMAN`. Not a failure and not a
            retry. The contract halts, already-completed steps stay recorded, and
            the run ends so a person can look at what is about to be published.
            Resuming is a separate, deliberate action.
          * a step is denied -> `PolicyViolation`, raised rather than returned.
            A refusal that is merely recorded is a refusal that can be ignored.
        """
        results = []
        # Never inherit a selector or a post URL from a different page.
        self._composer_selector = ""
        self._last_post_url = ""
        for step_idx, step in enumerate(self.contract.steps):
            decision = self._gate(step)
            if decision.needs_approval:
                logger.error(
                    "Contract %s PAUSED at step %d (%s): this action requires "
                    "human approval. Nothing further in this contract will run.",
                    self.contract.contract_id, step.step_id, step.action,
                )
                return {
                    "contract_id": self.contract.contract_id,
                    "all_passed": False,
                    "paused": True,
                    "status": "PAUSED_FOR_HUMAN",
                    "halt_reason": decision.reason,
                    "halt_detail": decision.detail,
                    "halt_step": step.step_id,
                    "halt_action": step.action,
                    "total_reward": sum(r.get("reward", 0) for r in results),
                    "steps_executed": len(results),
                    "steps_passed": sum(1 for r in results
                                        if r["status"] == "PASSED"),
                    "recovery_history": len(self.recovery_history),
                    "policy_audit": list(self.policy_audit),
                    "results": results,
                }
            result = await self.execute_step(step, step_idx)
            results.append(result)
            if result["status"] == "FAILED":
                logger.error("Contract %s FAILED at step %d", self.contract.contract_id, step.step_id)
                break

        total_reward = sum(r.get("reward", 0) for r in results)
        all_passed = all(r["status"] == "PASSED" for r in results)
        return {
            "contract_id": self.contract.contract_id,
            "all_passed": all_passed,
            "paused": False,
            "status": "COMPLETED" if all_passed else "FAILED",
            "total_reward": total_reward,
            "steps_executed": len(results),
            "steps_passed": sum(1 for r in results if r["status"] == "PASSED"),
            "recovery_history": len(self.recovery_history),
            "policy_audit": list(self.policy_audit),
            "results": results,
        }
