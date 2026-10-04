"""The workflow state machine: what may move where, and what a restart remembers.

Everything here is pure. No browser, no network, no config files -- the machine
is the thing under test and it is driven exactly the way a live run would drive
it, only with the pages and accounts removed.
"""

import pytest

from core.stages import (
    ActionOutcome,
    IllegalTransitionError,
    WorkflowStage,
    WorkflowState,
)


def test_happy_path_walks_to_completed():
    s = WorkflowState("w1")
    for stage in (WorkflowStage.READY, WorkflowStage.PLANNED,
                  WorkflowStage.DRAFTED, WorkflowStage.APPROVAL_PENDING,
                  WorkflowStage.EXECUTING, WorkflowStage.VERIFYING,
                  WorkflowStage.COMPLETED):
        s.transition(stage)
    assert s.stage is WorkflowStage.COMPLETED
    assert s.is_terminal()


def test_illegal_jump_is_rejected():
    s = WorkflowState("w1")
    with pytest.raises(IllegalTransitionError):
        s.transition(WorkflowStage.EXECUTING)   # not from SETUP


def test_terminal_state_cannot_advance():
    s = WorkflowState("w1", WorkflowStage.COMPLETED)
    with pytest.raises(IllegalTransitionError):
        s.transition(WorkflowStage.EXECUTING)
    # A completed publish must not be "resumed" into another execution.
    with pytest.raises(IllegalTransitionError):
        s.transition(WorkflowStage.VERIFYING)


def test_verifying_does_not_go_back_to_executing():
    """The core anti-duplicate rule: 'not verified yet' is not 'click again'."""
    s = WorkflowState("w1")
    for stage in (WorkflowStage.READY, WorkflowStage.PLANNED,
                  WorkflowStage.DRAFTED, WorkflowStage.APPROVAL_PENDING,
                  WorkflowStage.EXECUTING, WorkflowStage.VERIFYING):
        s.transition(stage)
    with pytest.raises(IllegalTransitionError):
        s.transition(WorkflowStage.EXECUTING)


def test_error_states_reachable_from_any_progress_stage():
    s = WorkflowState("w1")
    s.transition(WorkflowStage.READY)
    s.transition(WorkflowStage.PLANNED)
    s.transition(WorkflowStage.PAUSED_FOR_HUMAN)
    assert s.is_paused()


def test_idempotency_guard_distinguishes_outcomes():
    s = WorkflowState("w1")
    assert not s.needs_reverification("post:facebook:1")
    s.record_action("post:facebook:1", ActionOutcome.FAILED)
    assert not s.needs_reverification("post:facebook:1"), \
        "a known-failed action is safe to retry"
    s.record_action("post:facebook:2", ActionOutcome.ATTEMPTED)
    assert s.needs_reverification("post:facebook:2"), \
        "an attempt of unknown result must be re-verified, not re-fired"
    s.record_action("post:facebook:3", ActionOutcome.COMPLETED)
    assert s.needs_reverification("post:facebook:3")


def test_persistence_roundtrip_keeps_the_action_log():
    s = WorkflowState("w1")
    s.transition(WorkflowStage.READY)
    s.record_action("post:facebook:1", ActionOutcome.ATTEMPTED)
    s.evidence.append("screenshot-1.png")

    data = __import__("core.stages", fromlist=["state_to_dict"]).state_to_dict(s)
    restored = __import__("core.stages", fromlist=["state_from_dict"]).state_from_dict(data)

    assert restored.stage is WorkflowStage.READY
    assert restored.needs_reverification("post:facebook:1"), \
        "the idempotency record must survive a restart"
    assert restored.evidence == ["screenshot-1.png"]


def test_pause_and_resume_to_a_legal_target():
    s = WorkflowState("w1")
    for stage in (WorkflowStage.READY, WorkflowStage.PLANNED, WorkflowStage.DRAFTED):
        s.transition(stage)
    s.pause_for_human("waiting on an approver")
    assert s.is_paused()

    s.resume_to(WorkflowStage.APPROVAL_PENDING)
    assert s.stage is WorkflowStage.APPROVAL_PENDING
    assert not s.is_paused()


def test_resume_cannot_skip_the_approval_gate():
    """The pause must not become a backdoor around approval.

    Pausing at DRAFTED and then resuming straight to EXECUTING would be exactly
    the 'approval gate bypassed by a transition' the spec forbids. Only
    APPROVAL_PENDING is a legal destination from DRAFTED.
    """
    s = WorkflowState("w1")
    for stage in (WorkflowStage.READY, WorkflowStage.PLANNED, WorkflowStage.DRAFTED):
        s.transition(stage)
    s.pause_for_human("approval required")
    with pytest.raises(IllegalTransitionError):
        s.resume_to(WorkflowStage.EXECUTING)
    assert s.is_paused(), "an illegal resume must not move the task"


def test_resume_only_from_paused():
    s = WorkflowState("w1")
    s.transition(WorkflowStage.READY)
    with pytest.raises(IllegalTransitionError):
        s.resume_to(WorkflowStage.PLANNED)
