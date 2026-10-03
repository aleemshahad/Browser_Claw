"""Policy enforced at the only point every contract step passes through.

`core/policy.py` is tested on its own in `test_policy.py`. This file tests the
part that actually matters operationally: that `BanditSupervisor` asks policy
before each step, and that a step which policy refuses is never handed to the
browser at all.

The CDP object here is a recorder, not a simulator of platform behaviour. It does
not care what Facebook's composer looks like; it cares that it was never called.
That is the property under test, and asserting it is stronger than asserting a
return value, because a supervisor that returned "denied" *after* clicking would
still pass a weaker test.
"""

import asyncio

import pytest

from agent.bandit_supervisor import BanditSupervisor
from core.policy import (
    CONSEQUENTIAL,
    Policy,
    PolicyViolation,
    KillSwitch,
)
from schema.contracts import ActionContract, AtomicStep


class RecordingCDP:
    """Records every interaction so a test can prove none happened."""

    def __init__(self):
        self.calls = []

    async def eval_js(self, script, timeout_sec=None, **kw):
        self.calls.append(("eval_js",))
        return True

    async def wait_for_selector(self, selector, timeout_sec=None):
        self.calls.append(("wait_for_selector", selector))
        return True

    async def wait_until(self, condition, timeout_sec=None, **kw):
        self.calls.append(("wait_until", condition))
        return {"satisfied": True, "condition": condition}

    async def click_text(self, text, tag=None, exact=False):
        self.calls.append(("click_text", text))
        return True

    async def type_text(self, selector, text, delay=None):
        self.calls.append(("type_text", text))
        return True

    async def set_file_input_files(self, selector, paths):
        self.calls.append(("set_file_input_files", selector))
        return True

    async def navigate(self, url, wait_sec=0.0):
        self.calls.append(("navigate", url))
        return True

    async def screenshot(self, path):
        self.calls.append(("screenshot", str(path)))
        return str(path)

    async def press_key(self, key, modifiers=0):
        self.calls.append(("press_key", key))
        return True

    async def scroll(self, delta):
        self.calls.append(("scroll", delta))
        return True

    async def bring_to_front(self):
        return True


def contract(*steps):
    return ActionContract(
        contract_id="policy-test",
        target_platform="facebook",
        steps=list(steps),
    )


def post_step(step_id=1):
    return AtomicStep(step_id=step_id, action="POST", locators=[],
                      payload={"platform": "facebook"}, assertion="VERIFIED",
                      timeout_sec=1.0)


def wait_step(step_id=0):
    return AtomicStep(step_id=step_id, action="WAIT_UNTIL", locators=[],
                      payload={}, assertion="VERIFIED", timeout_sec=1.0,
                      condition="COMPOSER_READY")


def supervise(cdp, ctr, policy):
    sup = BanditSupervisor(cdp, ctr, policy=policy)
    # Recovery arms reach for the page; stub them out so a denied step cannot be
    # confused with a page interaction caused by the retry machinery.
    async def no_recovery(self, arm_name):
        return False

    async def no_rescue(self, action, reason=""):
        return False

    sup._execute_recovery = no_recovery.__get__(sup, BanditSupervisor)
    sup._doctor_rescue = no_rescue.__get__(sup, BanditSupervisor)
    return asyncio.run(sup.supervise())


# ---------------------------------------------------------------------------
# A step that needs approval halts the contract before the browser is touched
# ---------------------------------------------------------------------------

def test_publish_needing_approval_never_reaches_the_page():
    """The property that matters: no click, no navigation, nothing."""
    cdp = RecordingCDP()
    policy = Policy(dry_run=False, allow_live_actions=True, allow_publish=True)
    # require_approval_for defaults to CONSEQUENTIAL, so POST pauses.

    result = supervise(cdp, contract(post_step()), policy)

    assert result["status"] == "PAUSED_FOR_HUMAN"
    assert result["paused"] is True
    assert result["halt_action"] == "POST"
    assert result["all_passed"] is False
    assert cdp.calls == [], f"the page was touched before approval: {cdp.calls}"


def test_pause_stops_the_steps_after_it_too():
    """A later observation step must not run either.

    Otherwise "pause" means "pause the publish but keep driving the browser",
    which is not what an approval gate is for.
    """
    cdp = RecordingCDP()
    policy = Policy(dry_run=False, allow_live_actions=True, allow_publish=True)
    result = supervise(cdp, contract(post_step(1), wait_step(2)), policy)
    assert result["status"] == "PAUSED_FOR_HUMAN"
    assert cdp.calls == []


def test_pause_keeps_the_steps_that_already_ran():
    """Work already done stays recorded so a resume does not repeat it."""
    cdp = RecordingCDP()
    policy = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
                    require_approval_for=(CONSEQUENTIAL,))
    result = supervise(cdp, contract(wait_step(1), post_step(2)), policy)
    assert result["status"] == "PAUSED_FOR_HUMAN"
    assert result["steps_executed"] == 1, "the WAIT_UNTIL before POST should have run"
    assert result["halt_step"] == 2


def test_pause_is_not_a_failure_and_does_not_spend_the_allowance():
    cdp = RecordingCDP()
    policy = Policy(dry_run=False, allow_live_actions=True, allow_publish=True)
    supervise(cdp, contract(post_step()), policy)
    assert policy.consequential_done == 0


# ---------------------------------------------------------------------------
# A denial is fatal, not recorded
# ---------------------------------------------------------------------------

def test_deny_raises_rather_than_being_reported():
    """A refusal that is merely returned is a refusal that can be ignored."""
    cdp = RecordingCDP()
    policy = Policy(dry_run=False, allow_live_actions=False,
                    allow_publish=False)
    with pytest.raises(PolicyViolation) as exc:
        supervise(cdp, contract(post_step()), policy)
    assert "denied by policy" in str(exc.value)
    assert cdp.calls == []


def test_kill_switch_stops_the_contract_at_the_first_step():
    cdp = RecordingCDP()
    policy = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
                    kill_switch=KillSwitch.__new__(KillSwitch))
    # A real stop file rather than a stub, so the file-presence check is what is
    # under test.
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        stop = Path(tmp) / "KILL_SWITCH"
        stop.write_text("stop", encoding="utf-8")
        policy.kill_switch = KillSwitch(stop)
        with pytest.raises(PolicyViolation) as exc:
            supervise(cdp, contract(post_step()), policy)
    assert "kill_switch_engaged" in str(exc.value)
    assert cdp.calls == []


# ---------------------------------------------------------------------------
# The permitted paths
# ---------------------------------------------------------------------------

def test_approved_publish_runs_and_spends_the_allowance(tmp_path):
    cdp = RecordingCDP()
    policy = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
                    approvals_path=tmp_path / "approvals.json")
    policy.approve("POST", step_id=1, approver="hamza")

    async def fake_click_post(self, platform, timeout):
        self.cdp.calls.append(("click_post", platform))
        return True

    sup = BanditSupervisor(cdp, contract(post_step()), policy=policy)
    sup._click_post = fake_click_post.__get__(sup, BanditSupervisor)
    result = asyncio.run(sup.supervise())

    assert result["all_passed"] is True
    assert ("click_post", "facebook") in cdp.calls
    assert policy.consequential_done == 1


def test_dry_run_contract_still_executes_every_step():
    """dry_run is not a pause. Every step runs; none of them leaves the page."""
    cdp = RecordingCDP()
    policy = Policy(dry_run=True)

    async def fake_click_post(self, platform, timeout):
        self.cdp.calls.append(("click_post", platform))
        return True

    sup = BanditSupervisor(cdp, contract(post_step()), policy=policy)
    sup._click_post = fake_click_post.__get__(sup, BanditSupervisor)
    result = asyncio.run(sup.supervise())

    assert result["status"] == "COMPLETED"
    assert result["paused"] is False


# ---------------------------------------------------------------------------
# The allowance is shared across a cycle, not reset per contract
# ---------------------------------------------------------------------------

def test_the_allowance_is_consumed_across_contracts():
    """A cap enforced per contract is not a cap.

    Two platforms in one cycle are two contracts. If each got a fresh budget the
    configured maximum would be a per-platform number wearing a per-run label.
    """
    cdp = RecordingCDP()
    policy = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
                    require_approval_for=(), max_consequential_per_run=2)
    policy.approve("POST", step_id=1)

    async def ok_post(self, platform, timeout):
        return True

    for _ in range(2):
        sup = BanditSupervisor(cdp, contract(post_step()), policy=policy)
        sup._click_post = ok_post.__get__(sup, BanditSupervisor)
        result = asyncio.run(sup.supervise())
        assert result["all_passed"] is True

    assert policy.consequential_done == 2

    third = RecordingCDP()
    sup = BanditSupervisor(third, contract(post_step()), policy=policy)
    sup._click_post = ok_post.__get__(sup, BanditSupervisor)
    with pytest.raises(PolicyViolation) as exc:
        asyncio.run(sup.supervise())
    assert "consequential_limit_reached" in str(exc.value)


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------

def test_every_step_decision_is_in_the_run_audit():
    cdp = RecordingCDP()
    policy = Policy(dry_run=False, allow_live_actions=True, allow_publish=True)
    sup = BanditSupervisor(RecordingCDP(), contract(post_step()), policy=policy)
    asyncio.run(sup.supervise())

    audit = sup.policy_audit
    assert len(audit) == 1
    assert audit[0]["action"] == "POST"
    assert audit[0]["risk"] == CONSEQUENTIAL
    assert audit[0]["decision"] == "NEEDS_APPROVAL"
    assert audit[0]["step_id"] == 1
    assert audit[0]["platform"] == "facebook"


def test_audit_is_shared_with_a_policy_that_already_had_a_sink(tmp_path):
    """One run, one record, even when the caller supplied the sink."""
    sink = []
    policy = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
                    audit_sink=sink)
    sup = BanditSupervisor(RecordingCDP(), contract(post_step()), policy=policy)
    asyncio.run(sup.supervise())
    assert len(sink) == 1


# ---------------------------------------------------------------------------
# The default is the safe direction
# ---------------------------------------------------------------------------

def test_supervisor_without_a_policy_cannot_publish():
    """Forgetting to pass a policy must stop publishing, not permit it.

    The default policy is dry_run, so every action is permitted *because none of
    them can reach anybody*. This test pins that reasoning in place: if someone
    ever flips the default to live, this fails.
    """
    cdp = RecordingCDP()
    sup = BanditSupervisor(cdp, contract(post_step()))
    assert sup.policy.dry_run is True
    assert sup.policy.allow_live_actions is False
    assert sup.policy.allow_publish is False
