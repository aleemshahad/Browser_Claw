"""The step-level retry budget, which had no test coverage at all.

The audit that prompted this work found that the retry loop in
`agent/bandit_supervisor.py` was the most failure-prone path in the run and that
nothing asserted on it: no test checked the attempt count, the non-retry rule
for state waits, or what happened when the verifier itself threw. Those are the
three ways a "bounded" retry loop turns out to be unbounded.

Also pinned here: the contract's `max_retries` cannot raise the hard ceiling.
"""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.bandit_supervisor import (
    HARD_MAX_ATTEMPTS,
    HARD_MAX_RETRIES,
    BanditSupervisor,
)
from schema.contracts import ActionContract, AtomicStep


class CountingCDP:
    """A CDP double that records how many times an action was actually tried."""

    def __init__(self, eval_result=False, eval_raises=None,
                 action_succeeds=False):
        self.actions = []
        self.eval_calls = 0
        self.eval_result = eval_result
        self.eval_raises = eval_raises
        self.action_succeeds = action_succeeds
        self.session = self

    async def eval_js(self, script, timeout_sec=None, **kw):
        self.eval_calls += 1
        # Only a *verifier* probe raises. Action-level scripts must keep
        # working, otherwise the failure being reported would be an
        # AttributeError from the double rather than the condition under test.
        if self.eval_raises is not None and "querySelector" in script:
            raise self.eval_raises
        return self.eval_result

    async def click(self, selector):
        self.actions.append(("CLICK", selector))
        return self.action_succeeds

    async def click_text(self, text, tag=None, exact=False):
        self.actions.append(("CLICK_TEXT", text))
        return True

    async def type_text(self, selector, text, delay_ms=None):
        self.actions.append(("TYPE", text))
        return True

    async def clear_element(self, selector):
        self.actions.append(("CLEAR", selector))
        return True

    async def press_key(self, key):
        self.actions.append(("KEY", key))
        return True

    async def scroll(self, delta):
        self.actions.append(("SCROLL", delta))
        return True

    async def navigate(self, url):
        self.actions.append(("NAVIGATE", url))
        return True

    async def wait_for_selector(self, selector, timeout_sec=None):
        return self.eval_result

    async def wait_until(self, condition, timeout_sec=None, **kw):
        # The engine returns a dict, not a bool. A double that returns a bare
        # bool makes the *double* the thing that fails.
        return {"satisfied": self.eval_result, "condition": condition}

    async def screenshot(self, path):
        return str(path)

    async def set_file_input_files(self, selector, paths):
        return True

    async def bring_to_front(self):
        return True


@pytest.fixture(autouse=True)
def no_browser_side_effects(monkeypatch):
    """Keep every test in this file offline and instant.

    The recovery arms sleep for real and the Doctor reaches for a real CDP
    screenshot on timeout. Left alone, fifteen assertions took over eight
    minutes and logged a refused connection to :9222 -- i.e. the tests were
    partly testing that the machine has no browser, which is not what they are
    for. Both collaborators are stubbed; the budget assertions do not need them.
    """
    async def fake_recovery(self, arm_name):
        return False

    async def fake_rescue(self, action, reason=""):
        return False

    monkeypatch.setattr(BanditSupervisor, "_execute_recovery", fake_recovery)
    monkeypatch.setattr(BanditSupervisor, "_doctor_rescue", fake_rescue)

    # `_ensure_composer` floors the caller's timeout at 10s per attempt (a real
    # composer genuinely takes that long to mount), so three attempts of a step
    # the contract budgeted at 1s cost 30s of genuine polling. That floor is
    # deliberate and is left alone; stubbing the finder keeps the assertion on
    # the supervisor's failure plumbing instead of on wall-clock patience.
    async def no_composer(cdp, timeout=10.0, **_kw):
        return None

    monkeypatch.setattr("core.semantic_finder.find_composer", no_composer)
    return monkeypatch


def make_supervisor(cdp):
    # The contract schema requires at least one step; execute_step is called
    # directly with the step under test, so the contract body is only a shell.
    contract = ActionContract(
        contract_id="c1",
        target_platform="facebook",
        steps=[AtomicStep(step_id=1, action="CLICK", locators=[],
                          payload={}, assertion="VERIFIED", timeout_sec=1.0)],
    )
    return BanditSupervisor(cdp, contract)


def make_step(action="CLICK", **kw):
    payload = kw.pop("payload", {})
    return AtomicStep(
        step_id=kw.pop("step_id", 1),
        action=action,
        locators=[],
        payload=payload,
        assertion=kw.pop("assertion", "VERIFIED"),
        timeout_sec=kw.pop("timeout_sec", 1.0),
        max_retries=kw.pop("max_retries", 2),
        condition=kw.pop("condition", None),
    )


def run_step(sup, step):
    return asyncio.run(sup.execute_step(step, 0))


# ---------------------------------------------------------------------------
# The hard ceiling
# ---------------------------------------------------------------------------


def test_a_failing_step_is_attributed_exactly_three_tries():
    """Three attempts, then stop. This is the number that ends the blind loop."""
    cdp = CountingCDP(eval_result=False)
    sup = make_supervisor(cdp)

    with patch.object(BanditSupervisor, "_doctor_rescue",
                      new=AsyncMockFalse()):
        outcome = run_step(sup, make_step())

    assert outcome["status"] == "FAILED"
    assert outcome["attempts"] == HARD_MAX_RETRIES + 1 == 3


def test_the_contract_cannot_raise_the_ceiling():
    """A flow asking for more retries gets clamped, not obeyed."""
    cdp = CountingCDP(eval_result=False)
    sup = make_supervisor(cdp)

    greedy = make_step(max_retries=5)
    with patch.object(BanditSupervisor, "_doctor_rescue",
                      new=AsyncMockFalse()):
        outcome = run_step(sup, greedy)

    assert outcome["attempts"] == 3, "the contract asked for 100 tries"
    assert len(cdp.actions) <= HARD_MAX_ATTEMPTS, (
        f"{len(cdp.actions)} real actions is an unbounded loop"
    )


def test_the_contract_cannot_lower_it_either_for_a_click():
    """A contract asking for zero retries still gets one honest attempt."""
    cdp = CountingCDP(eval_result=True, action_succeeds=True)
    sup = make_supervisor(cdp)

    outcome = run_step(sup, make_step(max_retries=0))
    assert outcome["status"] == "PASSED"
    assert outcome["attempts"] == 1


def test_a_state_wait_is_still_never_retried():
    """Unchanged behaviour: a timeout is a diagnosis, not a hiccup."""
    cdp = CountingCDP(eval_result=False)
    sup = make_supervisor(cdp)
    step = make_step(action="WAIT_UNTIL", assertion=None,
                     condition="POST_MOUNTED", max_retries=5)

    with patch.object(BanditSupervisor, "_doctor_rescue",
                      new=AsyncMockFalse()):
        outcome = run_step(sup, step)

    assert outcome["status"] == "FAILED", (
        "a WAIT_UNTIL whose condition never became true must not pass"
    )
    assert outcome["attempts"] == 1, "a WAIT_UNTIL must not be retried"


def test_a_state_wait_that_holds_is_a_pass():
    cdp = CountingCDP(eval_result=True)
    sup = make_supervisor(cdp)
    step = make_step(action="WAIT_UNTIL", assertion=None,
                     condition="POST_MOUNTED")
    outcome = run_step(sup, step)
    assert outcome["status"] == "PASSED"
    assert outcome["attempts"] == 1


def test_a_declared_assertion_still_governs_the_outcome():
    """An assertion must be able to fail a step whose action reported success."""
    cdp = CountingCDP(eval_result=False, action_succeeds=True)
    sup = make_supervisor(cdp)
    step = make_step(action="CLICK", assertion="EXISTS")
    outcome = run_step(sup, step)

    assert outcome["status"] == "FAILED", (
        "a click that reported success but satisfied nothing must not pass"
    )


def test_a_step_with_no_assertion_still_has_to_actually_work():
    """Regression: `else True` made every step pass unconditionally.

    That quietly disabled the whole verification layer, and with it the retries
    that hang off a detected failure. A step that declared no assertion but
    whose action failed must therefore still be reported as failed.
    """
    cdp = CountingCDP(eval_result=False, action_succeeds=False)
    sup = make_supervisor(cdp)
    outcome = run_step(sup, make_step(assertion=None))

    assert outcome["status"] == "FAILED", (
        "an unasserted step passed despite its action reporting failure"
    )
    assert outcome["attempts"] == 3, (
        "and because it now fails, it gets the recovery budget too"
    )


def test_a_step_that_passes_first_time_is_tried_once():
    cdp = CountingCDP(eval_result=True, action_succeeds=True)
    sup = make_supervisor(cdp)
    outcome = run_step(sup, make_step())
    assert outcome["status"] == "PASSED"
    assert outcome["attempts"] == 1


# ---------------------------------------------------------------------------
# Failure reasons must be honest
# ---------------------------------------------------------------------------


def test_a_missing_element_is_reported_as_the_page_not_being_ready():
    cdp = CountingCDP(eval_result=False)
    sup = make_supervisor(cdp)
    step = make_step(action="CLICK", assertion="EXISTS")

    with patch.object(BanditSupervisor, "_doctor_rescue",
                      new=AsyncMockFalse()):
        outcome = run_step(sup, step)

    reason = outcome["reason"]
    assert "verifier" not in reason, (
        f"a page failure was misreported as a broken verifier: {reason}"
    )
    assert outcome["detail"] == {}, "no exception occurred, so none is recorded"


def test_a_broken_verifier_is_named_as_such():
    """The distinction that decides whether recovery is worth attempting at all."""
    cdp = CountingCDP(eval_result=False,
                      eval_raises=TimeoutError("CDP did not respond in 8s"))
    sup = make_supervisor(cdp)
    step = make_step(action="CLICK", assertion="EXISTS")

    with patch.object(BanditSupervisor, "_doctor_rescue",
                      new=AsyncMockFalse()):
        outcome = run_step(sup, step)

    reason = outcome["reason"]
    assert "verifier" in reason, f"the broken check was not identified: {reason}"
    assert "did not satisfy" not in reason, (
        "it must not be reported as the page failing"
    )
    assert outcome["detail"]["type"] == "TimeoutError"
    assert "Traceback" not in json_text(outcome["detail"])


def test_the_failure_reason_is_a_single_bounded_line():
    cdp = CountingCDP(eval_result=False,
                      eval_raises=RuntimeError("<html>" + "x" * 20_000))
    sup = make_supervisor(cdp)
    step = make_step(action="CLICK", assertion="EXISTS")

    with patch.object(BanditSupervisor, "_doctor_rescue",
                      new=AsyncMockFalse()):
        outcome = run_step(sup, step)

    assert "\n" not in outcome["reason"]
    assert len(outcome["detail"]["summary"]) <= 400


def test_a_verifier_error_on_one_step_does_not_label_the_next():
    """A stale reason is worse than none: it names the wrong thing to fix."""
    cdp = CountingCDP(eval_result=False,
                      eval_raises=TimeoutError("verifier exploded"))
    sup = make_supervisor(cdp)

    with patch.object(BanditSupervisor, "_doctor_rescue",
                      new=AsyncMockFalse()):
        first = run_step(sup, make_step(step_id=1, action="CLICK", assertion="EXISTS"))

    # Same page, verifier now working, page genuinely not ready.
    cdp.eval_raises = None
    cdp.eval_result = False
    with patch.object(BanditSupervisor, "_doctor_rescue",
                      new=AsyncMockFalse()):
        second = run_step(sup, make_step(step_id=2, action="CLICK",
                                         assertion="EXISTS"))

    assert "verifier" in first["reason"]
    assert "verifier" not in second["reason"], (
        f"step 2 inherited step 1's verifier error: {second['reason']}"
    )


def test_the_doctor_is_told_what_already_failed():
    """Otherwise it re-proposes the click that just failed three times."""
    seen = {}

    async def capture(self, action, reason=""):
        seen["action"] = action
        seen["reason"] = reason
        return False

    cdp = CountingCDP(eval_result=False)
    sup = make_supervisor(cdp)
    step = make_step(action="ENSURE_COMPOSER", assertion="EXISTS")

    with patch.object(BanditSupervisor, "_doctor_rescue", new=capture):
        run_step(sup, step)

    assert seen["action"] == "ENSURE_COMPOSER"
    assert seen["reason"], "the Doctor was given no history to avoid repeating"


def test_a_doctor_rescue_that_works_counts_as_a_pass():
    async def rescue(self, action, reason=""):
        return True

    cdp = CountingCDP(eval_result=False)
    sup = make_supervisor(cdp)

    with patch.object(BanditSupervisor, "_doctor_rescue", new=rescue), \
         patch.object(BanditSupervisor, "_try_execute",
                      new=_always_pass_after_rescue()):
        outcome = run_step(sup, make_step(action="ENSURE_COMPOSER",
                                          assertion="EXISTS"))
    assert outcome["status"] == "PASSED"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def json_text(value):
    import json
    return json.dumps(value)


def AsyncMockFalse():
    async def _f(self, action, reason=""):
        return False
    return _f


def _always_pass_after_rescue():
    calls = {"n": 0}

    async def _try(self, action, locators, payload, timeout):
        calls["n"] += 1
        # Fail the three budgeted attempts, then let the rescue retry succeed.
        if calls["n"] <= HARD_MAX_RETRIES + 1:
            return {"success": False}
        return {"success": True}

    return _try


@pytest.mark.parametrize("attempts", [0, 1, 3, 5])
def test_no_configuration_produces_more_than_the_ceiling(attempts):
    """Property check across the values a contract might plausibly carry."""
    cdp = CountingCDP(eval_result=False)
    sup = make_supervisor(cdp)

    with patch.object(BanditSupervisor, "_doctor_rescue", new=AsyncMockFalse()):
        outcome = run_step(sup, make_step(max_retries=attempts))

    assert outcome["attempts"] <= HARD_MAX_ATTEMPTS
