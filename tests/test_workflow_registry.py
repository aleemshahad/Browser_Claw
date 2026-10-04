"""Role -> workflow resolution and the permissions that fall out of it.

The shipped `config/workflows.json` is exercised in one test so a dead handoff
target or an inconsistent definition cannot ship; the rest use a small
in-memory registry so each behaviour is tested on its own terms rather than
through the accident of what the shipped file happens to contain.
"""

import json

import pytest

from core.workflow_registry import WorkflowRegistry, RegistryError, _normalise
from schema.workflow import RoleResolutionStatus


def _registry(tmp_path, workflows, aliases=None, default="social_media_manager"):
    data = {
        "default_workflow_role": default,
        "aliases": aliases or {},
        "workflows": workflows,
    }
    path = tmp_path / "workflows.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return WorkflowRegistry(path)


def _social(tmp_path):
    return _registry(tmp_path, {
        "social_media_manager": {
            "workflow_id": "publish", "role_key": "social_media_manager",
            "stages": ["SETUP", "READY", "PLANNED", "DRAFTED",
                       "APPROVAL_PENDING", "EXECUTING", "VERIFYING", "COMPLETED"],
            "permitted_actions": ["TYPE", "POST", "POST_COMMENT"],
            "forbidden_actions": ["ACCOUNT_CHANGE", "DELETE"],
            "capabilities": ["publish"],
            "connectors": ["facebook"],
        },
    })


def test_known_key_resolves(tmp_path):
    r = _social(tmp_path)
    res = r.resolve("social_media_manager")
    assert res.status == RoleResolutionStatus.RESOLVED
    assert res.role_key == "social_media_manager"
    assert res.may_act


def test_unknown_role_is_unsupported_and_cannot_act(tmp_path):
    r = _social(tmp_path)
    res = r.resolve("quant_trader")
    assert res.status == RoleResolutionStatus.UNSUPPORTED
    assert not res.may_act
    # And the permission checks default-deny for that unknown role.
    assert not r.permits_action("quant_trader", "POST")
    assert r.requires_approval("quant_trader", "POST")


def test_empty_role_is_empty_not_unsupported(tmp_path):
    r = _social(tmp_path)
    assert r.resolve("").status == RoleResolutionStatus.EMPTY
    assert not r.resolve("").may_act


def test_alias_resolves(tmp_path):
    r = _registry(tmp_path, {
        "growth_manager": {
            "workflow_id": "growth", "role_key": "growth_manager",
            "stages": ["SETUP", "READY", "PLANNED"],
            "permitted_actions": ["ANALYZE", "DRAFT_BRIEF"],
            "forbidden_actions": ["POST", "POST_COMMENT"],
            "capabilities": ["analyze", "report"],
        },
    }, aliases={"growth & automation lead": "growth_manager"})
    # The alias "growth & automation lead" normalises to "growth and automation lead"
    res = r.resolve("Growth & Automation Lead")
    assert res.status == RoleResolutionStatus.RESOLVED
    assert res.role_key == "growth_manager"


def test_ambiguous_match_reports_candidates(tmp_path):
    r = _registry(tmp_path, {
        "lead_hunter": {"workflow_id": "a", "role_key": "lead_hunter",
                         "stages": ["SETUP"]},
        "lead_researcher": {"workflow_id": "b", "role_key": "lead_researcher",
                            "stages": ["SETUP"]},
    })
    res = r.resolve("lead")   # substring matches both
    assert res.status == RoleResolutionStatus.AMBIGUOUS
    assert set(res.candidates) == {"lead_hunter", "lead_researcher"}
    assert not res.may_act


def test_strategy_role_cannot_publish(tmp_path):
    r = _registry(tmp_path, {
        "growth_manager": {
            "workflow_id": "growth", "role_key": "growth_manager",
            "stages": ["SETUP", "READY", "PLANNED"],
            "permitted_actions": ["ANALYZE", "DRAFT_BRIEF", "REPORT"],
            "forbidden_actions": ["POST", "POST_COMMENT"],
            "capabilities": ["analyze", "report"],
        },
    })
    assert not r.permits_action("growth_manager", "POST")
    assert not r.permits_action("growth_manager", "POST_COMMENT")
    assert r.permits_action("growth_manager", "ANALYZE")
    # And an action not in the permitted list is denied, not allowed.
    assert not r.permits_action("growth_manager", "SCROLL")


def test_consequential_actions_require_approval(tmp_path):
    r = _social(tmp_path)
    assert r.requires_approval("social_media_manager", "POST")
    # A non-consequential permitted action does not need a human.
    assert not r.requires_approval("social_media_manager", "TYPE")


def test_missing_required_inputs_are_detected(tmp_path):
    r = _registry(tmp_path, {
        "growth_manager": {
            "workflow_id": "growth", "role_key": "growth_manager",
            "stages": ["SETUP"],
            "required_inputs": ["business_goal", "target_audience"],
        },
    })
    missing = r.missing_required("growth_manager", {"business_goal": "Grow leads"})
    assert missing == ["target_audience"]
    missing = r.missing_required("growth_manager",
                                 {"business_goal": "  ", "target_audience": "agencies"})
    assert missing == ["business_goal"], "a blank goal is the same as no goal"


def test_dead_handoff_target_is_rejected(tmp_path):
    """A workflow that hands off to a role nobody registered cannot ship."""
    data = {
        "default_workflow_role": "social_media_manager",
        "aliases": {},
        "workflows": {
            "social_media_manager": {
                "workflow_id": "publish", "role_key": "social_media_manager",
                "stages": ["SETUP", "COMPLETED"],
                "handoff_to": "a_role_that_does_not_exist",
            },
        },
    }
    path = tmp_path / "workflows.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RegistryError) as exc:
        WorkflowRegistry(path)
    assert "a_role_that_does_not_exist" in str(exc.value)


def test_a_forbidden_action_cannot_also_be_permitted(tmp_path):
    """The model refuses a definition that permits and forbids the same action."""
    from schema.workflow import WorkflowDefinition
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        WorkflowDefinition(
            workflow_id="w", role_key="r",
            permitted_actions=["POST"], forbidden_actions=["POST"])


def test_a_strategy_workflow_cannot_permite_publish(tmp_path):
    """The structural rule: no 'publish' capability means no publish action."""
    from schema.workflow import WorkflowDefinition
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as exc:
        WorkflowDefinition(
            workflow_id="growth", role_key="growth_manager",
            permitted_actions=["DRAFT_BRIEF", "POST"],
            capabilities=["analyze"])
    assert "publish" in str(exc.value).lower()


def test_the_shipped_registry_loads_and_stays_consistent():
    """Not a synthetic one: the file that ships in the repository.

    This is the test that catches a handoff target being deleted, a capability
    being dropped, or a stage name typo landing in the real file.
    """
    import core.workflow_registry as wr

    registry = WorkflowRegistry()
    known = set(registry.known_roles())
    for role_key, wf in registry.workflows.items():
        if wf.handoff_to:
            assert wf.handoff_to in known, \
                f"{role_key} hands off to unregistered {wf.handoff_to}"
    # The roles the product actually depends on must all be present.
    assert {"social_media_manager", "growth_manager", "lead_hunter"} <= known
    # And the load-time guarantee that still holds after edits: growth can't publish.
    assert not registry.permits_action("growth_manager", "POST")


def test_normalise_is_stable_for_lookups():
    """Normalisation must be idempotent and case/whitespace-insensitive.

    These are the properties a lookup depends on: folding the same input twice
    must not move the target, and an operator's capitalisation must not change
    which role they meant.
    """
    for sample in ("Growth & Automation Lead", "SOCIAL MEDIA MANAGER",
                   "lead hunter", "outreach"):
        assert _normalise(_normalise(sample)) == _normalise(sample)
    assert _normalise("  SOCIAL   MEDIA  MANAGER ") == "social media manager"
    # '&' folds to 'and' so a title and its spelled-out form resolve identically.
    assert _normalise("growth & automation lead") == _normalise("growth and automation lead")
