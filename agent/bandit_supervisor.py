"""Contextual Bandit Supervisor for NEXUS v09.

Wires the scratch-built Contextual Bandit to supervise CDP execution.
On atomic step failure, encodes a state vector, selects a recovery
action from discrete arms, executes it, and re-evaluates.

Arms: WAIT, ESC_MODAL, SCROLL_DOWN, TRY_FALLBACK_LOCATOR, RELOAD.
"""

import json
import logging
import random
from typing import Any, Dict, List, Optional

from browser.cdp_engine import CDPEngine
from core.sentinel import encode_context_state, ModalSentinel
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

    def choose_arm(self, state_vector: List[float]) -> int:
        """Select an arm using epsilon-greedy policy."""
        epsilon = 0.15
        if random.random() < epsilon:
            return random.randint(0, self.n_arms - 1)

        sv = self._pad_state(state_vector)
        best_arm = 0
        best_value = float("-inf")
        for a in range(self.n_arms):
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
                self.bandit.update(step_idx, result.get("state_vector", [0.0]*12), reward)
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
                arm_idx = self.bandit.choose_arm(state_vector)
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
            return {"action": action, "success": success, "state_vector": state_vector}

        elif action == "TYPE":
            selector = locators[0].get("value", "") if locators else ""
            text = payload.get("text", "")
            delay = payload.get("human_delay_ms", 50)
            ok = await self.cdp.type_text(selector, text, delay)
            # Live read-back from the composer so VALUE_CONTAINS verifies the
            # caption really landed (no Enter -> no publish; safe).
            read_js = (
                "(() => { const root = "
                "document.querySelector(\"div[role='textbox'][contenteditable='true']\"); "
                "if (!root) return ''; "
                "const cn = root.querySelector(\".notranslate\") || root; "
                "const parts = []; "
                "cn.childNodes.forEach(n => { if (n.nodeType === 3) parts.push(n.textContent); "
                "else parts.push(n.textContent || ''); }); "
                "return parts.join('').trim(); })()"
            )
            read_res = await self.cdp.eval_js(read_js)
            actual_text = read_res if isinstance(read_res, str) else ""
            print(f"[DEBUG READBACK] Expected: '{text[:30]}' | Actually Read: '{actual_text[:120]}'")
            return {
                "action": action,
                "success": ok and len(actual_text) > 0,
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
            ok = await self._ensure_composer(timeout)
            return {
                "action": action,
                "success": ok,
                "selector": json.dumps('div[role="textbox"][contenteditable="true"]'),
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

    async def _ensure_composer(self, timeout: float) -> bool:
        """Make sure the Facebook post composer exists and is open.

        On the feed the composer is collapsed: the `contenteditable` textbox is
        only injected into the DOM after the "Create a post" trigger is clicked.
        We click it with a REAL CDP mouse event (React/FB ignores synthetic
        JS MouseEvents) and then poll until the textbox is actually present.
        """
        composer_sel = 'div[role="textbox"][contenteditable="true"]'
        if await self.cdp.wait_for_selector(composer_sel, timeout_sec=2.0):
            return True

        trigger_sels = [
            'div[aria-label="Create a post"]',
            '[aria-label="Create a post"]',
            'div[role="button"][aria-label*="post" i]',
            'div[contenteditable="true"][role="button"]',
        ]
        for sel in trigger_sels:
            exists = await self.cdp.eval_js(
                f"!!document.querySelector({json.dumps(sel)})"
            )
            if not exists:
                continue
            clicked = await self.cdp.click(sel)
            logger.info("Composer trigger %s clicked=%s", sel, clicked)
            if clicked and await self.cdp.wait_for_selector(
                composer_sel, timeout_sec=max(timeout, 6.0)
            ):
                return True

        logger.warning("Could not open Facebook composer (no usable trigger)")
        return False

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
                if sel:
                    exists = await self.cdp.eval_js(f"!!document.querySelector({sel})")
                    return not bool(exists)
                return True
            elif assertion == "VALUE_CONTAINS":
                actual = result.get("text", "") or ""
                expected = result.get("expected", "") or ""
                if expected:
                    return expected.strip() in actual.strip()
                return bool(actual.strip())
            elif assertion == "SCROLLED":
                return bool(result.get("delta", 0) > 0)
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
