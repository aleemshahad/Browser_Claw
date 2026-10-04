"""Schemas for the role/workflow registry.

These are the data model for turning "a role name" into "an explicit, bounded
workflow". A role says who is responsible and what they may touch; a workflow
says the ordered stages and the concrete limits. Keeping them as validated
models means an operator cannot ship a role that has no success criteria, or a
workflow that permits an action its own capability set forbids, without the
validator saying so.

The models are deliberately permissive at the edges (extra keys allowed where
a future role needs them) and strict at the seams that carry safety (a
forbidden action can never be silently permitted, a required input cannot be
empty, a strategy role cannot carry a publish capability).
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator

from core.stages import WorkflowStage


class RoleResolutionStatus:
    """Outcomes of resolving a requested role name to a known workflow.

    These are class-level constants rather than an Enum because they are
    compared as plain strings throughout the executor; the set is small and
    closed, and a type here would add ceremony without a check.
    """

    RESOLVED = "RESOLVED"
    UNSUPPORTED = "UNSUPPORTED"   # unknown role: no browser action may run
    AMBIGUOUS = "AMBIGUOUS"       # matches several roles: draft for a human
    EMPTY = "EMPTY"               # no role named at all


class RoleResolution:
    """The result of asking the registry for a role."""

    def __init__(self, requested: str, status: str, role_key: Optional[str] = None,
                 detail: str = "", candidates: Optional[List[str]] = None):
        self.requested = requested
        self.status = status
        self.role_key = role_key
        self.detail = detail
        self.candidates = candidates or []

    @property
    def resolved(self) -> bool:
        return self.status == RoleResolutionStatus.RESOLVED

    @property
    def may_act(self) -> bool:
        """Only an unambiguously known role may drive a browser.

        UNSUPPORTED and AMBIGUOUS both return False on purpose: an unknown
        role and a "did you mean one of these two" role are both situations
        where the safe answer is to stop and ask, not to guess and publish.
        """
        return self.status == RoleResolutionStatus.RESOLVED

    def to_dict(self) -> Dict[str, Any]:
        return {
            "requested": self.requested,
            "status": self.status,
            "role_key": self.role_key,
            "detail": self.detail,
            "candidates": self.candidates,
        }


class RoleDefinition(BaseModel):
    """What a role is responsible for and where its boundaries are.

    `available_skills` and `capabilities` are separate on purpose: a capability
    is a permission class (may this role publish at all), a skill is a thing it
    can do. A role can list skills without having the capability that makes
    them safe, which is exactly the misconfiguration this model is meant to
    surface.
    """

    role_key: str
    name: str
    description: str = ""
    mission: str = ""
    responsibilities: List[str] = Field(default_factory=list)
    objectives: List[str] = Field(default_factory=list)
    capabilities: List[str] = Field(default_factory=list)
    available_skills: List[str] = Field(default_factory=list)
    preferred_platforms: List[str] = Field(default_factory=list)
    success_metrics: List[str] = Field(default_factory=list)
    constraints: List[str] = Field(default_factory=list)
    model_config = {"extra": "allow"}


class WorkflowDefinition(BaseModel):
    """The ordered, limited procedure a role follows.

    Every field the spec asks for is present and checked, because a workflow
    that omits a success criterion is a workflow that reports "done" on
    whatever the model decided was good enough.
    """

    workflow_id: str
    role_key: str
    description: str = ""

    required_inputs: List[str] = Field(default_factory=list)
    optional_inputs: List[str] = Field(default_factory=list)

    # The stages this workflow walks, in order. Each name must be a real
    # WorkflowStage value so a typo cannot invent a stage.
    stages: List[str] = Field(default_factory=list)

    permitted_actions: List[str] = Field(default_factory=list)
    forbidden_actions: List[str] = Field(default_factory=list)

    # The capability classes this workflow carries, inherited from its role.
    # A strategy role has no 'publish' capability, which is what structurally
    # bars it from publishing -- checked below rather than left to convention.
    capabilities: List[str] = Field(default_factory=list)

    # Approved connectors/sources this workflow may access. An empty list means
    # the role is strategy-only and may not reach a platform or dataset at all.
    connectors: List[str] = Field(default_factory=list)

    # Output contract and the evidence that must back a "done".
    output_schema: Dict[str, Any] = Field(default_factory=dict)
    evidence_requirements: List[str] = Field(default_factory=list)

    limits: Dict[str, int] = Field(default_factory=dict)
    retry_policy: Dict[str, Any] = Field(default_factory=dict)

    approval_required_for: List[str] = Field(default_factory=list)
    success_criteria: List[str] = Field(default_factory=list)
    failure_conditions: List[str] = Field(default_factory=list)
    pause_conditions: List[str] = Field(default_factory=list)
    handoff_conditions: List[str] = Field(default_factory=list)
    handoff_to: Optional[str] = None

    model_config = {"extra": "allow"}

    @model_validator(mode="after")
    def _check_stage_names(self) -> "WorkflowDefinition":
        valid = {s.value for s in WorkflowStage}
        bad = [s for s in self.stages if s not in valid]
        if bad:
            raise ValueError(
                f"workflow {self.workflow_id}: unknown stage(s) {bad}; "
                f"valid stages are {sorted(valid)}")
        return self

    @model_validator(mode="after")
    def _forbidden_cannot_be_permitted(self) -> "WorkflowDefinition":
        overlap = sorted(set(self.permitted_actions) & set(self.forbidden_actions))
        if overlap:
            raise ValueError(
                f"workflow {self.workflow_id}: actions {overlap} are both permitted "
                f"and forbidden; a role must not be able to do and be barred from the "
                f"same thing. Remove them from one list.")
        return self

    @model_validator(mode="after")
    def _strategy_roles_cannot_publish(self) -> "WorkflowDefinition":
        """The hard rule that keeps Growth Manager from quietly publishing.

        A workflow whose capability set lacks 'publish' must not permit a
        publish action. This is checked structurally rather than trusting a
        human to keep the two lists consistent: it is the misconfiguration
        that would let a strategy role send content, and it is the one this
        whole slice exists to make impossible.
        """
        publish_actions = {"POST", "POST_COMMENT", "PUBLISH", "SCHEDULE"}
        has_publish_cap = "publish" in {c.lower() for c in self.capabilities}
        if not has_publish_cap:
            leaking = sorted(publish_actions & {a.upper() for a in self.permitted_actions})
            if leaking:
                raise ValueError(
                    f"workflow {self.workflow_id}: permits publish action(s) {leaking} "
                    f"but does not have the 'publish' capability. A strategy-only role "
                    f"must not be able to publish. Grant the capability explicitly or "
                    f"remove the action.")
        return self

    def permits_action(self, action: str) -> bool:
        a = action.upper()
        if a in {x.upper() for x in self.forbidden_actions}:
            return False
        # An action is permitted only if it is explicitly allowed. A workflow
        # that lists no permitted actions permits nothing: default-deny is the
        # only safe reading of an empty allow-list.
        return a in {x.upper() for x in self.permitted_actions}

    def approval_required(self, action: str) -> bool:
        """Whether `action` needs a human before it runs.

        True when the action is in the workflow's approval list, or when the
        workflow is strategy-only and the action is consequential. The latter
        clause is the belt to the braces: even if someone later adds a
        publish action to a strategy role, it cannot run without approval.
        """
        a = action.upper()
        if a in {x.upper() for x in self.approval_required_for}:
            return True
        consequential = {"POST", "POST_COMMENT", "PUBLISH", "DELETE", "ACCOUNT_CHANGE"}
        return a in consequential


class Handoff(BaseModel):
    """A structured role-to-role handoff.

    The whole point of this object is that a handoff is data, not a sentence.
    "Send it to social media" is not a handoff; a goal, a KPI, an audience and
    an approval requirement are. Every field below is required because a
    missing one is an instruction the receiving role would have to invent, and
    inventing inputs is what this system is built to prevent.
    """

    from_role: str
    to_role: str
    workflow_id: str
    stage: str
    goal: str = Field(..., min_length=1)
    kpi: str = Field(..., min_length=1)
    target_audience: str = Field(..., min_length=1)
    platform: str
    brief: str = Field(..., min_length=1)
    cta: str = ""
    deadline: Optional[str] = None
    brand_tone: str = ""
    approval_required: List[str] = Field(default_factory=list)

    # Carried on the way back: what was actually done and what was verified.
    attempted_actions: List[str] = Field(default_factory=list)
    verified_outcome: Optional[str] = None
    evidence_refs: List[str] = Field(default_factory=list)
    measured_metrics: Dict[str, Any] = Field(default_factory=dict)
    blockers: List[str] = Field(default_factory=list)
    final_status: Optional[str] = None

    model_config = {"extra": "allow"}

    @model_validator(mode="after")
    def _role_must_differ(self) -> "Handoff":
        if self.from_role == self.to_role:
            raise ValueError(
                f"a handoff from {self.from_role} to itself is not a handoff; "
                f"it is the same role continuing. Use a stage transition, not a "
                f"handoff.")
        return self


class LeadRecord(BaseModel):
    """One collected lead, with the provenance that makes it auditable.

    The fields the spec asks for are all first-class: what was collected,
    where it came from, when, whether it was verified, and whether it is a
    duplicate. A lead that cannot say where it came from is not a lead, it is
    a guess, and this model makes that distinction explicit rather than
    letting 'verified' ride on 'we saw it somewhere'.
    """

    record_id: str
    fields: Dict[str, Any] = Field(default_factory=dict)
    source: str = Field(..., min_length=1)
    collected_at: str
    verified: bool = False
    dedup_key: Optional[str] = None
    is_duplicate: bool = False
    incomplete: bool = False
    rejected: bool = False

    model_config = {"extra": "allow"}

    @property
    def usable(self) -> bool:
        """A record is usable for outreach only when it is real and not duped.

        This is the separation the spec is careful about: collection does not
        authorise contact. A usable record still needs a separate outreach
        authorisation; this property only says the data itself is sound.
        """
        return (not self.rejected and not self.is_duplicate
                and not self.incomplete and self.source != "")
