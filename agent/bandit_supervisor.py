"""Contextual Bandit Supervisor for NEXUS v09.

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

from browser.cdp_engine import CDPEngine
from core.sentinel import (
    composer_is_mounting,
    encode_context_state,
    ModalSentinel,
)
from schema.contracts import ActionContract, AtomicStep, RecoveryArm, BanditDecision

logger = logging.getLogger("nexus.bandit")

# Discrete action arms for recovery
ARMS = RecoveryArm.all()

# Reward weights for bandit learning
REWARD_POSITIVE = 1.0
REWARD_NEGATIVE = -1.0
REWARD_MODAL_DISMISS = 0.5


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

    def __init__(self, cdp: CDPEngine, contract: ActionContract):
        self.cdp = cdp
        self.contract = contract
        self.bandit = ContextualBandit(feature_dim=12, n_arms=len(ARMS))
        self.step_rewards: Dict[int, float] = {}
        self.recovery_history: List[BanditDecision] = []
        self._failed_steps: List[int] = []
        self._composer_selector: str = ""
        self._last_post_url: str = ""

    async def execute_step(self, step: AtomicStep, step_idx: int) -> Dict[str, Any]:
        """Execute a single atomic step with bandit-guided recovery.

        If the step passes assertion -> positive reward update.
        If the step fails -> encode state, bandit picks recovery arm.
        """
        step_id = step.step_id
        action = step.action
        locators = step.locators
        payload = step.payload or {}
        assertion = step.assertion
        timeout = step.timeout_sec
        max_retries = step.max_retries

        for attempt in range(max_retries + 1):
            result = await self._try_execute(action, locators, payload, timeout)
            passed = await self._check_assertion(result, assertion) if assertion else True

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
                # Never hand the bandit ESC_MODAL while a compose dialog is
                # still assembling: at that moment the dialog genuinely looks
                # like a modal, and dismissing it destroys the very composer
                # this step is waiting for.
                excluded = (
                    [ARMS.index("ESC_MODAL")] if composer_is_mounting() else []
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
                logger.error("Step %d exhausted all retries (%d)", step_id, max_retries)
                rescued = await self._doctor_rescue(action)
                if rescued:
                    retry = await self._try_execute(action, locators, payload, timeout)
                    passed_after_rescue = (
                        await self._check_assertion(retry, assertion)
                        if assertion else retry.get("success", False)
                    )
                    if passed_after_rescue:
                        self.step_rewards[step_id] = REWARD_POSITIVE
                        logger.info("Step %d recovered by Doctor", step_id)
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
                    "attempts": max_retries + 1,
                    "reward": REWARD_NEGATIVE,
                    "reason": f"Exhausted {max_retries + 1} attempts",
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

        elif action == "WAIT":
            secs = payload.get("seconds", 1.0)
            import asyncio
            await asyncio.sleep(secs)
            return {"action": action, "success": True, "state_vector": state_vector}

        elif action == "HOTKEY":
            keys = payload.get("keys", [])
            for k in keys:
                await self.cdp.eval_js(
                    f"document.dispatchEvent(new KeyboardEvent('keydown', {{key: '{k}'}}))"
                )
            return {"action": action, "success": True, "state_vector": state_vector}

        return {"action": action, "success": False, "state_vector": state_vector}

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
        return await self.cdp.set_file_input_files(
            file_input, [str(Path(path).resolve())]
        )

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

    async def _doctor_rescue(self, action: str) -> bool:
        """Escalate semantic intent failures to the screenshot-guided Doctor."""
        if action not in {"ENSURE_COMPOSER", "POST", "POST_COMMENT"}:
            return False
        from core import doctor

        image_path = await doctor.take_xray(self.cdp)
        if not image_path:
            return False
        remedy = await doctor.consult(self.cdp, image_path, action)
        if not remedy:
            return False
        recovered = await doctor.apply_remedy(self.cdp, remedy)
        if recovered:
            state = await encode_context_state(self.cdp, 0)
            self.bandit.update(0, state, REWARD_MODAL_DISMISS)
        return recovered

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
        except Exception:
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
            return True  # Placeholder for locator fallback logic
        elif arm == "RELOAD":
            await self.cdp.eval_js("location.reload()")
            import asyncio
            await asyncio.sleep(2.0)
            return True
        return False

    async def supervise(self) -> Dict[str, Any]:
        """Run full contract supervision with bandit recovery.

        Returns a summary dict with pass/fail status and rewards.
        """
        results = []
        # Never inherit a selector or a post URL from a different page.
        self._composer_selector = ""
        self._last_post_url = ""
        for step_idx, step in enumerate(self.contract.steps):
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
            "total_reward": total_reward,
            "steps_executed": len(results),
            "steps_passed": sum(1 for r in results if r["status"] == "PASSED"),
            "recovery_history": len(self.recovery_history),
            "results": results,
        }
