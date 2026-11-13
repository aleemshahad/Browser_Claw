"""Action policy: classification, the gate, approvals, limits, and the stop file.

These run the real `core.policy` code on real inputs. Nothing here touches a
browser, a socket, or the network, and nothing writes outside `tmp_path`.

The cases that matter most are the ones that would let a consequential action
through: an unclassified action, a config that tries to approve its way past a
denial, an approval recorded for a different step, and the limit that has to
stop a run *before* the last publish rather than after it.
"""

import json
from pathlib import Path

import pytest

from core.policy import (
    ALLOW,
    CONSEQUENTIAL,
    DENY,
    KillSwitch,
    NEEDS_APPROVAL,
    READ_ONLY,
    REVERSIBLE,
    Policy,
    PolicyViolation,
    policy_from_control,
    summarise,
    validate_policy_block,
)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def test_every_schema_action_is_classified():
    """An action the executor implements must not fall through to the default.

    The default for an unknown action is CONSEQUENTIAL, which is safe but would
    mean a routine scroll silently started demanding approval. This catches the
    opposite failure: a real action nobody classified.
    """
    import re
    from pathlib import Path as P
    import schema.contracts as sc

    source = P(sc.__file__).read_text(encoding="utf-8")
    pattern = re.search(r'pattern=\(\s*"(.*?)"\s*\),\s*\n\s*\)', source, re.S)
    assert pattern, "could not read the action pattern out of the schema"
    actions = set(re.findall(r"[A-Z_]{3,}", pattern.group(1)))

    from core.policy import ACTION_RISK

    assert actions, "no actions parsed from the schema"
    missing = actions - set(ACTION_RISK)
    assert not missing, f"executor actions with no risk classification: {missing}"


def test_unknown_action_is_consequential_not_harmless():
    """Fail closed. A new action must be classified on purpose."""
    assert Policy.classify("TOTALLY_NEW_ACTION") == CONSEQUENTIAL
    assert Policy.classify("") == CONSEQUENTIAL


def test_publishing_actions_are_consequential():
    for action in ("POST", "POST_COMMENT"):
        assert Policy.classify(action) == CONSEQUENTIAL


def test_observation_actions_are_read_only():
    for action in ("WAIT", "WAIT_UNTIL", "ASSERT_MISSING",
                   "CAPTURE_POST_URL", "CAPTURE_BANNER"):
        assert Policy.classify(action) == READ_ONLY


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------

def test_dry_run_allows_everything_because_nothing_leaves_the_page():
    """dry_run is a documented mode, not a policy failure."""
    p = Policy(dry_run=True)
    for action in ("POST", "POST_COMMENT", "SCROLL", "CLICK"):
        d = p.decide(action)
        assert d.allowed, f"{action} should be permitted under dry_run"


def test_live_publishing_requires_both_switches():
    """allow_live_actions alone is not permission to publish."""
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=False)
    assert p.decide("POST").denied
    assert "allow_publish" in p.decide("POST").detail

    p2 = Policy(dry_run=False, allow_live_actions=False, allow_publish=True)
    assert p2.decide("POST").denied

    p3 = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
                require_approval_for=())
    assert p3.decide("POST").allowed


def test_consequential_action_needs_approval_by_default():
    """The default requires a human. That default is the safety property."""
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=True)
    d = p.decide("POST", step_id=4)
    assert d.needs_approval
    assert d.reason == "approval_required"


def test_approval_is_bound_to_the_step_not_just_the_action(tmp_path):
    """An approval for step 4 must not authorise step 5.

    Otherwise approving "POST once" silently becomes "POST forever", which is the
    blanket approval this design refuses to express.
    """
    approvals = tmp_path / "approvals.json"
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
               approvals_path=approvals)
    p.approve("POST", step_id=4, approver="hamza")

    assert p.decide("POST", step_id=4).allowed
    assert p.decide("POST", step_id=5).needs_approval


def test_reversible_actions_run_without_approval_when_configured():
    """With approval scoped to CONSEQUENTIAL only, local page edits flow freely."""
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
               require_approval_for=())
    assert p.decide("SCROLL").allowed
    assert p.decide("TYPE").allowed
    assert p.decide("POST").allowed


def test_scoped_approval_still_gates_the_consequential_action():
    """The previous case with CONSEQUENTIAL back in the approval set."""
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
               require_approval_for=(CONSEQUENTIAL,))
    assert p.decide("SCROLL").allowed
    assert p.decide("POST").needs_approval


def test_reversible_action_can_be_configured_to_need_approval():
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
               require_approval_for=(CONSEQUENTIAL, REVERSIBLE))
    assert p.decide("TYPE").needs_approval
    assert p.decide("SCROLL").needs_approval
    assert p.decide("WAIT_UNTIL").allowed, "observation is never gated"


def test_allowlist_admits_an_otherwise_gated_reversible_action():
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
               require_approval_for=(CONSEQUENTIAL, REVERSIBLE),
               allowed_reversible=("SCROLL",))
    assert p.decide("SCROLL").allowed
    assert p.decide("TYPE").needs_approval


# ---------------------------------------------------------------------------
# Kill switch
# ---------------------------------------------------------------------------

def test_kill_switch_denies_even_read_only_actions(tmp_path):
    """The stop control must work when it is the only thing that does.

    Reading the page is still an action against someone's live session, and an
    operator reaching for the stop file should not have to reason about which
    subset of the run it covers.
    """
    stop = tmp_path / "KILL_SWITCH"
    stop.write_text("stop", encoding="utf-8")
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
               kill_switch=KillSwitch(stop))
    d = p.decide("WAIT_UNTIL")
    assert d.denied and d.reason == "kill_switch_engaged"
    assert p.decide("POST").denied


def test_kill_switch_outranks_approval(tmp_path):
    """A recorded approval must not survive the stop file."""
    stop = tmp_path / "KILL_SWITCH"
    approvals = tmp_path / "approvals.json"
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
               approvals_path=approvals, kill_switch=KillSwitch(stop))
    p.approve("POST", step_id=1)
    assert p.decide("POST", step_id=1).allowed

    stop.write_text("stop", encoding="utf-8")
    assert p.decide("POST", step_id=1).denied


def test_kill_switch_is_noticed_mid_run(tmp_path):
    """An operator must be able to stop a running loop without restarting it."""
    stop = tmp_path / "KILL_SWITCH"
    switch = KillSwitch(stop)
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
               require_approval_for=(), kill_switch=switch)
    assert p.decide("POST").allowed

    switch.engage()
    assert p.decide("POST").denied

    switch.release()
    assert p.decide("POST").allowed


def test_release_reports_whether_there_was_anything_to_release(tmp_path):
    switch = KillSwitch(tmp_path / "KILL_SWITCH")
    assert switch.release() is False
    switch.engage()
    assert switch.release() is True


# ---------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------

def test_limit_stops_the_run_before_the_cap_is_exceeded():
    """3 allowed means 3 ran and the 4th is refused, not 4."""
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
               require_approval_for=(), max_consequential_per_run=3)
    for i in range(3):
        d = p.decide("POST", step_id=i)
        assert d.allowed
        p.record(d)
        p.consume(d)
    assert p.consequential_done == 3
    assert p.limit_exceeded(CONSEQUENTIAL, p.consequential_done)

    over = p.decide("POST", step_id=99)
    assert over.denied, "the fourth publish must be refused"


def test_zero_limit_forbids_publishing_entirely():
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
               require_approval_for=(), max_consequential_per_run=0)
    assert p.limit_exceeded(CONSEQUENTIAL, 0)


def test_a_paused_decision_spends_no_budget():
    """An approval prompt is not an execution."""
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
               max_consequential_per_run=1)
    paused = p.decide("POST", step_id=1)
    p.record(paused)
    p.consume(paused)
    assert p.consequential_done == 0


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------

def test_every_decision_is_recorded_with_enough_to_audit_it():
    sink = []
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=False,
               audit_sink=sink)
    p.record(p.decide("POST", step_id=2), platform="facebook")
    assert len(sink) == 1
    entry = sink[0]
    assert entry["action"] == "POST"
    assert entry["risk"] == CONSEQUENTIAL
    assert entry["decision"] == DENY
    assert entry["step_id"] == 2
    assert entry["platform"] == "facebook"
    assert entry["ts"]


# ---------------------------------------------------------------------------
# Approvals on disk
# ---------------------------------------------------------------------------

def test_approval_file_is_valid_json_and_atomic(tmp_path):
    approvals = tmp_path / "approvals.json"
    p = Policy(approvals_path=approvals)
    p.approve("POST", step_id=3, approver="hamza", note="checked the draft")

    data = json.loads(approvals.read_text(encoding="utf-8"))
    assert data["POST#3"]["approver"] == "hamza"
    assert data["POST#3"]["note"] == "checked the draft"
    assert not list(tmp_path.glob("*.tmp")), "temp file left behind"


def test_corrupt_approval_file_is_treated_as_no_approvals(tmp_path):
    """Fail closed: an unreadable approval file must not approve anything."""
    approvals = tmp_path / "approvals.json"
    approvals.write_text("{not json", encoding="utf-8")
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
               approvals_path=approvals)
    p._approvals = p._load_approvals()
    assert p._approvals == {}
    assert p.decide("POST", step_id=1).needs_approval


def test_approval_survives_a_restart(tmp_path):
    """A new process must honour what a human already approved."""
    approvals = tmp_path / "approvals.json"
    first = Policy(approvals_path=approvals)
    first.approve("POST", step_id=7)

    second = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
                    approvals_path=approvals)
    second._approvals = second._load_approvals()
    assert second.decide("POST", step_id=7).allowed


def test_revoke_removes_the_approval(tmp_path):
    approvals = tmp_path / "approvals.json"
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
               approvals_path=approvals)
    p.approve("POST", step_id=1)
    assert p.revoke("POST", step_id=1) is True
    assert p.revoke("POST", step_id=1) is False
    p._approvals = p._load_approvals()
    assert p.decide("POST", step_id=1).needs_approval


def test_bom_in_the_approval_file_does_not_break_it(tmp_path):
    """Windows editors add BOMs. This repo has been bitten by that twice."""
    approvals = tmp_path / "approvals.json"
    approvals.write_text('{"POST#1": {"approver": "hamza"}}',
                         encoding="utf-8-sig")
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
               approvals_path=approvals)
    p._approvals = p._load_approvals()
    assert p.decide("POST", step_id=1).allowed


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

def test_missing_policy_block_means_the_safe_default():
    p = policy_from_control({})
    assert p.allow_live_actions is False
    assert p.allow_publish is False
    assert p.dry_run is True
    assert p.max_consequential_per_run == 3


def test_dry_run_is_read_from_social_settings_when_policy_omits_it():
    """One switch, one answer, whichever block the operator used."""
    p = policy_from_control({"social_settings": {"dry_run": False}})
    assert p.dry_run is False


def test_explicit_policy_dry_run_wins_over_social_settings():
    p = policy_from_control({
        "social_settings": {"dry_run": False},
        "policy": {"dry_run": True},
    })
    assert p.dry_run is True


@pytest.mark.parametrize("block,expected_fragment", [
    ({"allow_live_actions": "yes"}, "must be true or false"),
    ({"allow_publish": 1}, "must be true or false"),
    ({"max_consequential_per_run": -1}, "0 or more"),
    ({"max_consequential_per_run": "3"}, "whole number"),
    ({"max_consequential_per_run": True}, "whole number"),
    ({"require_approval_for": ["LOUD"]}, "unknown risk"),
    ({"require_approval_for": "CONSEQUENTIAL"}, "list drawn from"),
    ({"allowed_reversible": "SCROLL"}, "list of action names"),
    ({"role": 7}, "must be a string"),
])
def test_malformed_policy_is_rejected_with_an_actionable_message(block,
                                                                 expected_fragment):
    """Refuse, and say what is wrong. Never silently repair a policy."""
    with pytest.raises(ValueError) as exc:
        validate_policy_block(block)
    assert expected_fragment in str(exc.value)


def test_policy_block_must_be_an_object():
    with pytest.raises(ValueError) as exc:
        validate_policy_block(["allow_publish"])
    assert "must be an object" in str(exc.value)


def test_valid_policy_block_round_trips():
    out = validate_policy_block({
        "allow_live_actions": True,
        "allow_publish": True,
        "dry_run": False,
        "allowed_reversible": ["scroll"],
        "require_approval_for": ["CONSEQUENTIAL"],
        "max_consequential_per_run": 2,
        "role": "social_media_manager",
    })
    assert out["allowed_reversible"] == ("SCROLL",)
    assert out["require_approval_for"] == (CONSEQUENTIAL,)
    assert out["max_consequential_per_run"] == 2
    assert out["role"] == "social_media_manager"


def test_unknown_keys_in_policy_are_rejected():
    """A typo'd safety key must not read as a permissive default."""
    with pytest.raises(ValueError) as exc:
        validate_policy_block({"allow_publsh": True})
    assert "allow_publsh" in str(exc.value)
    assert "did you mean 'allow_publish'" in str(exc.value)


def test_documentation_keys_are_allowed():
    """Every other config block in this repo carries `_comment`.

    Found by loading the real browserclaw_control.json: the first version of the
    validator rejected the shipped file because of its own documentation keys.
    Underscore-prefixed entries are documentation, not settings.
    """
    out = validate_policy_block({
        "_comment": "explains what reads this",
        "_how_to_publish": "set the switches, then approve the step",
        "allow_publish": True,
    })
    assert out == {"allow_publish": True}


def test_the_shipped_control_file_resolves_to_safe_defaults():
    """Not a synthetic block: the file that is actually in the repository."""
    import json
    from pathlib import Path

    import core.policy as policy_mod

    cfg = json.loads(
        (Path(policy_mod.__file__).resolve().parent.parent
         / "browserclaw_control.json").read_text(encoding="utf-8-sig"))
    policy = policy_mod.policy_from_control(cfg)

    assert policy.allow_live_actions is False
    assert policy.allow_publish is False
    decision = policy.decide("POST", step_id=4)
    assert decision.denied, "the shipped config must not permit publishing"
    assert decision.reason == policy_mod.REASON_LIVE_DISABLED
    # Observation is still permitted, so a cycle can be inspected without
    # publishing anything.
    assert policy.decide("WAIT_UNTIL").allowed


def test_summarise_reports_the_resolved_policy():
    p = policy_from_control({"policy": {"allow_publish": True,
                                        "dry_run": False}})
    s = summarise(p)
    assert s["allow_publish"] is True
    assert s["dry_run"] is False
    assert s["kill_switch_engaged"] is False
    assert s["consequential_executed"] == 0


# ---------------------------------------------------------------------------
# Role blocklist: the constraint that a strategy role cannot publish even when
# every global switch is open
# ---------------------------------------------------------------------------

def test_role_blocklist_outweighs_open_global_switches():
    """A role that forbids POST cannot publish, even with allow_publish=True.

    This is the separation the spec demands between a strategy role and an
    execution role. Without it, granting 'publish' live would let growth
    manager send content, and the only thing standing in the way would be a
    human remembering which role was active.
    """
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
               require_approval_for=(),
               role="growth_manager",
               forbidden_actions=frozenset({"POST", "POST_COMMENT"}))
    assert p.decide("POST", step_id=4).denied
    assert p.decide("POST_COMMENT", step_id=5).denied
    # Observation still flows, so the role can analyse without being stuck.
    assert p.decide("WAIT_UNTIL").allowed


def test_role_blocklist_does_not_constrain_an_unconstrained_role():
    """A role with an empty blocklist behaves exactly like pre-role policy."""
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
               require_approval_for=(),
               role="social_media_manager",
               forbidden_actions=frozenset())
    assert p.decide("POST", step_id=4).allowed


def test_no_blocklist_means_no_role_constraint():
    """`forbidden_actions=None` is the pre-role behaviour, kept working."""
    p = Policy(dry_run=False, allow_live_actions=True, allow_publish=True,
               require_approval_for=())
    assert p.forbidden_actions is None
    assert p.decide("POST", step_id=4).allowed

