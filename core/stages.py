"""Explicit workflow state machine.

The execution layer used to be a flat list: a contract ran its steps in order
and there was no concept of *where in the process* a task was. That meant a
restart could not tell "I already published, now I must verify" from "I drafted
but never published", and it could re-run a non-idempotent step that may
already have had a real effect.

This module makes stage and transition explicit. A task is always in exactly one
stage. It may only move along the edges defined here. The machine is pure
(aside from persistence), so it can be driven by tests without a browser, and
the same object is what a live run reads to decide what it is allowed to do
next.

Stages are an enum, not strings scattered through the code, so an illegal
stage name is a type error rather than a silent new state. The error states
(BLOCKED, FAILED, PAUSED_FOR_HUMAN) are reachable from any forward-progress
stage, because "stop and ask a person" must always be available; the happy
path is a strict line from SETUP to COMPLETED.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional, Set


class WorkflowStage(str, Enum):
    SETUP = "SETUP"
    READY = "READY"
    PLANNED = "PLANNED"
    DRAFTED = "DRAFTED"
    APPROVAL_PENDING = "APPROVAL_PENDING"
    EXECUTING = "EXECUTING"
    VERIFYING = "VERIFYING"
    COMPLETED = "COMPLETED"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"
    NOT_VERIFIED = "NOT_VERIFIED"
    PAUSED_FOR_HUMAN = "PAUSED_FOR_HUMAN"


# The stages that mean "work is in progress and may be interrupted". Everything
# in this set can move to the next happy-path stage or to any error stage.
_FORWARD = {
    WorkflowStage.SETUP: {WorkflowStage.READY},
    WorkflowStage.READY: {WorkflowStage.PLANNED},
    WorkflowStage.PLANNED: {WorkflowStage.DRAFTED},
    WorkflowStage.DRAFTED: {WorkflowStage.APPROVAL_PENDING},
    WorkflowStage.APPROVAL_PENDING: {WorkflowStage.EXECUTING},
    WorkflowStage.EXECUTING: {WorkflowStage.VERIFYING},
}

# VERIFYING is where a result is either confirmed or not. It cannot go back to
# EXECUTING, because "try clicking again" is precisely the blind retry that
# duplicates a publish. If it is not verified, that is the honest terminal state.
_ERROR = {WorkflowStage.BLOCKED, WorkflowStage.FAILED, WorkflowStage.PAUSED_FOR_HUMAN}
_TERMINAL = {WorkflowStage.COMPLETED, WorkflowStage.NOT_VERIFIED, WorkflowStage.FAILED}


def allowed_transitions() -> Dict[WorkflowStage, Set[WorkflowStage]]:
    table: Dict[WorkflowStage, Set[WorkflowStage]] = {
        stage: set(targets) | _ERROR for stage, targets in _FORWARD.items()
    }
    # VERIFYING can confirm, be unconfirmable, or fail. Not all of them.
    table[WorkflowStage.VERIFYING] = {
        WorkflowStage.COMPLETED, WorkflowStage.NOT_VERIFIED, WorkflowStage.FAILED
    }
    # Terminal states go nowhere. A task that has published or genuinely stopped
    # must not be advanced by a later, unrelated transition.
    table[WorkflowStage.COMPLETED] = set()
    table[WorkflowStage.NOT_VERIFIED] = set()
    table[WorkflowStage.FAILED] = set()
    # A pause is where a human takes over. It is not a stage the machine walks
    # out of on its own; resuming is a separate, explicit act (see
    # WorkflowState.resume), not a plain transition.
    table[WorkflowStage.PAUSED_FOR_HUMAN] = set()
    table[WorkflowStage.BLOCKED] = set()
    return table


TRANSITIONS: Dict[WorkflowStage, FrozenSet[WorkflowStage]] = {
    stage: frozenset(targets) for stage, targets in allowed_transitions().items()
}


class IllegalTransitionError(Exception):
    """Raised when a stage move is not on the allowed edge set."""


class ActionOutcome(str, Enum):
    """How a recorded non-idempotent action went.

    The distinction between ATTEMPTED and COMPLETED is the whole point of the
    idempotency guard. ATTEMPTED means "we fired the action but do not know
    whether it took" -- exactly the ambiguous case after a crash mid-publish.
    COMPLETED means "we verified the effect". Only COMPLETED is safe to rely
    on; ATTEMPTED must be re-verified before the action is ever considered
    done, and neither allows a blind re-execution.
    """

    ATTEMPTED = "ATTEMPTED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class WorkflowState:
    """One task's position in the workflow, plus what it has already done.

    The state and the executed-action log live together because the safety
    property they jointly enforce -- "do not re-run a non-idempotent step that
    may already have succeeded" -- cannot be expressed by either alone.
    """

    def __init__(self, workflow_id: str, stage: WorkflowStage = WorkflowStage.SETUP):
        self.workflow_id = workflow_id
        self.stage = stage
        self.history: List[WorkflowStage] = [stage]
        self.reasons: List[str] = []
        self.executed: Dict[str, ActionOutcome] = {}
        self.evidence: List[str] = []

    # -- transitions --------------------------------------------------------

    def can_transition_to(self, target: WorkflowStage) -> bool:
        return target in TRANSITIONS[self.stage]

    def transition(self, target: WorkflowStage, reason: str = "") -> WorkflowStage:
        if not self.can_transition_to(target):
            raise IllegalTransitionError(
                f"{self.workflow_id}: {self.stage.value} -> {target.value} is not an "
                f"allowed transition; allowed: "
                f"{sorted(s.value for s in TRANSITIONS[self.stage]) or '(none)'}"
            )
        self.stage = target
        self.history.append(target)
        if reason:
            self.reasons.append(reason)
        return target

    def is_terminal(self) -> bool:
        return self.stage in _TERMINAL | {WorkflowStage.PAUSED_FOR_HUMAN,
                                           WorkflowStage.BLOCKED}

    def is_paused(self) -> bool:
        return self.stage is WorkflowStage.PAUSED_FOR_HUMAN

    # -- idempotency guard ---------------------------------------------------

    def record_action(self, key: str, outcome: ActionOutcome) -> None:
        """Record that a non-idempotent action fired.

        `key` should be stable for the action it represents (e.g.
        "post:facebook:mission-2026-10-03"), because that is what makes the
        guard meaningful across a restart: the same logical action gets the
        same key and the log says "this one already fired".
        """
        self.executed[key] = outcome

    def needs_reverification(self, key: str) -> bool:
        """True when a prior attempt means the effect may already exist.

        An ATTEMPTED action may have landed (a crash between the click and the
        verification is the case this exists for); a COMPLETED one definitely
        did. Both must be checked against the live page before the action is
        repeated. Only FAILED is safe to retry blindly.
        """
        return self.executed.get(key) in (ActionOutcome.ATTEMPTED,
                                          ActionOutcome.COMPLETED)

    # -- pause / resume ------------------------------------------------------

    def pause_for_human(self, reason: str) -> None:
        """Move to the handoff state. Allowed from any in-progress stage.

        Guarded on `is_terminal()` so a task that has already stopped (failed,
        blocked, or paused) cannot be "paused" again: that would overwrite its
        final state with a softer one and lose the reason it actually stopped.
        """
        if self.is_terminal():
            raise IllegalTransitionError(
                f"{self.workflow_id}: already {self.stage.value}; cannot pause")
        self.stage = WorkflowStage.PAUSED_FOR_HUMAN
        self.history.append(self.stage)
        self.reasons.append(f"paused: {reason}")

    def resume_to(self, target: WorkflowStage) -> None:
        """Re-enter the machine after a human acted.

        Deliberately not a plain transition: a pause is not advanced by the
        same code that entered it. The caller must name the stage to return to,
        and the only legal destinations are the ones the workflow would reach
        from the stage it paused in. This is what keeps an approval gate from
        being "resumed" into skipping the approval.
        """
        if self.stage is not WorkflowStage.PAUSED_FOR_HUMAN:
            raise IllegalTransitionError(
                f"{self.workflow_id}: resume called but stage is "
                f"{self.stage.value}, not PAUSED_FOR_HUMAN")
        prior = self._stage_before_pause()
        if target not in TRANSITIONS[prior]:
            raise IllegalTransitionError(
                f"{self.workflow_id}: resume to {target.value} is not allowed from "
                f"the pre-pause stage {prior.value}")
        # PAUSED_FOR_HUMAN is terminal, so a plain transition() cannot leave it.
        # Set the stage directly, having validated against the pre-pause stage.
        self.stage = target
        self.history.append(target)
        self.reasons.append("resumed after human handoff")

    def _stage_before_pause(self) -> WorkflowStage:
        """The stage the task was in when it paused, read from the history.

        The entry just before the final PAUSED_FOR_HUMAN is by definition where
        the work was waiting. Falling back through any earlier pauses keeps the
        answer stable for a task that paused, resumed, and paused again.
        """
        for marker in reversed(self.history[:-1]):
            if marker is not WorkflowStage.PAUSED_FOR_HUMAN:
                return marker
        raise IllegalTransitionError(f"{self.workflow_id}: no pre-pause stage recorded")


# -- persistence ------------------------------------------------------------

def state_to_dict(state: WorkflowState) -> Dict[str, Any]:
    """Serialise for a checkpoint. Everything the resume path needs.

    `executed` is persisted verbatim because it is the idempotency record:
    dropping it would let a restart re-fire a publish that already went out.
    """
    return {
        "workflow_id": state.workflow_id,
        "stage": state.stage.value,
        "history": [s.value for s in state.history],
        "reasons": list(state.reasons),
        "executed": {k: o.value for k, o in state.executed.items()},
        "evidence": list(state.evidence),
    }


def state_from_dict(data: Dict[str, Any]) -> WorkflowState:
    state = WorkflowState(data["workflow_id"], WorkflowStage(data["stage"]))
    state.history = [WorkflowStage(s) for s in data.get("history", [state.stage.value])]
    state.reasons = list(data.get("reasons", []))
    state.executed = {k: ActionOutcome(o) for k, o in data.get("executed", {}).items()}
    state.evidence = list(data.get("evidence", []))
    return state


def persist_state(state: WorkflowState, path) -> None:
    """Write a state to `path` atomically so a crash leaves no half-file.

    A truncated checkpoint is worse than none: it would resume into an
    unknown stage. The temp-then-rename is the same guarantee the task ledger
    and the approval file already rely on.
    """
    import os
    from pathlib import Path

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(state_to_dict(state), indent=2), encoding="utf-8")
    os.replace(str(tmp), str(target))


def load_state(path) -> Optional[WorkflowState]:
    """Read a persisted state. A missing or unreadable file means "no state".

    Returning None (rather than raising) is deliberate: a fresh run has no
    checkpoint, and a checkpoint that failed to parse must not be silently
    treated as a task that is partway through. The caller decides what "no
    state" means for its workflow, which for a publish is "draft again, do not
    assume it went out".
    """
    from pathlib import Path

    p = Path(path)
    if not p.is_file():
        return None
    try:
        return state_from_dict(json.loads(p.read_text(encoding="utf-8-sig")))
    except Exception:
        return None
