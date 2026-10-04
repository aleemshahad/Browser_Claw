"""Structured handoffs: growth <-> social, validated so nothing is invented.

These test the constructor layer, which is where a handoff becomes data or an
error. The property under test in every case is "a missing or contradictory
field is rejected with an actionable message" -- because the receiving role
would otherwise fill the gap with a guess, and that is the failure this whole
slice exists to stop.
"""

import pytest

from core import handoff
from schema.workflow import Handoff


def _good_growth_brief():
    return {
        "from_role": "growth_manager",
        "to_role": "social_media_manager",
        "goal": "Grow qualified leads",
        "kpi": "+10 MQL/month",
        "target_audience": "SEO agencies",
        "platform": "linkedin",
        "brief": "Weekly technical-insight post with a DM CTA",
        "cta": "DM me",
        "approval_required": ["POST"],
    }


def test_growth_to_social_accepts_a_complete_brief():
    h = handoff.growth_to_social(_good_growth_brief())
    assert isinstance(h, Handoff)
    assert h.from_role == "growth_manager"
    assert h.to_role == "social_media_manager"
    assert h.kpi == "+10 MQL/month"
    assert "POST" in h.approval_required


@pytest.mark.parametrize("field", ["goal", "kpi", "target_audience", "platform", "brief"])
def test_growth_to_social_rejects_a_missing_required_field(field):
    brief = _good_growth_brief()
    brief.pop(field)
    with pytest.raises(ValueError) as exc:
        handoff.growth_to_social(brief)
    assert field in str(exc.value)


def test_growth_to_social_rejects_a_blank_field():
    """Present-but-empty is the same as missing: a blank KPI is no KPI."""
    brief = _good_growth_brief()
    brief["kpi"] = "   "
    with pytest.raises(ValueError):
        handoff.growth_to_social(brief)


def test_social_to_growth_rejects_unverified_completion():
    """The spec's strictest rule, expressed as a handoff: a click is not a win."""
    result = _good_growth_brief()
    result.update({
        "from_role": "social_media_manager",
        "to_role": "growth_manager",
        "final_status": "COMPLETED",
        "verified_outcome": None,
    })
    with pytest.raises(ValueError) as exc:
        handoff.social_to_growth(result)
    assert "verified_outcome" in str(exc.value)


def test_social_to_growth_accepts_a_verified_result():
    result = _good_growth_brief()
    result.update({
        "from_role": "social_media_manager",
        "to_role": "growth_manager",
        "final_status": "COMPLETED",
        "verified_outcome": "post visible in feed at https://...",
        "evidence": ["results/v09_cycle_results.json"],
        "measured_metrics": {"impressions": 1200},
    })
    h = handoff.social_to_growth(result)
    assert h.verified_outcome
    assert h.measured_metrics["impressions"] == 1200
    assert "results/v09_cycle_results.json" in h.evidence_refs


def test_social_to_growth_allows_an_honest_not_verified():
    """The system is allowed to say 'I could not confirm it'. That is the point."""
    result = _good_growth_brief()
    result.update({
        "from_role": "social_media_manager",
        "to_role": "growth_manager",
        "final_status": "NOT_VERIFIED",
        "verified_outcome": None,
        "blockers": ["post button never became enabled"],
    })
    h = handoff.social_to_growth(result)
    assert h.final_status == "NOT_VERIFIED"
    assert h.blockers


def test_a_role_cannot_hand_off_to_itself():
    """Same-role 'handoff' is really a stage transition; calling it a handoff hides the flow."""
    brief = _good_growth_brief()
    brief["to_role"] = "growth_manager"
    with pytest.raises(ValueError) as exc:
        handoff.growth_to_social(brief)
    assert "not a handoff" in str(exc.value)
