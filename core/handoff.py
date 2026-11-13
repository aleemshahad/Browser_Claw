"""Structured role-to-role handoffs, validated so nothing is invented.

The `Handoff` model in `schema.workflow` defines the shape. This module is the
constructor layer: it takes the unstructured brief or result a role has in hand
and produces a validated handoff, or an actionable error naming exactly which
field is missing. The point is that a handoff is data. "Send it to social media
and make it perform well" is not a handoff, and this module will not accept it,
because the receiving role would have to invent the goal, the KPI and the
audience, and inventing inputs is the failure mode the whole registry exists to
prevent.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from schema.workflow import Handoff


def _required(data: Dict[str, Any], field: str, role: str, label: str) -> str:
    value = data.get(field)
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(
            f"{label} handoff from {role!r} is missing a required {field!r} field. "
            f"A handoff that omits it forces the receiving role to invent it. "
            f"Supply {field!r} and re-issue."
        )
    return str(value).strip()


def growth_to_social(brief: Dict[str, Any]) -> Handoff:
    """Validate a growth-manager brief for handoff to the execution role.

    The brief carries everything the executor needs to work without re-deriving
    it: the goal, the KPI that defines success, the audience, the platform, the
    message and the approval needs. Missing any of them is rejected here rather
    than discovered at publish time.
    """
    role = str(brief.get("from_role") or "growth_manager")
    required = ("goal", "kpi", "target_audience", "platform", "brief")
    for field in required:
        _required(brief, field, role, "growth->social")

    return Handoff(
        from_role=role,
        to_role=str(brief.get("to_role") or "social_media_manager"),
        workflow_id=str(brief.get("workflow_id") or "social_media_publish"),
        stage=str(brief.get("stage") or "APPROVAL_PENDING"),
        goal=_required(brief, "goal", role, "growth->social"),
        kpi=_required(brief, "kpi", role, "growth->social"),
        target_audience=_required(brief, "target_audience", role, "growth->social"),
        platform=_required(brief, "platform", role, "growth->social"),
        brief=_required(brief, "brief", role, "growth->social"),
        cta=str(brief.get("cta") or ""),
        deadline=brief.get("deadline"),
        brand_tone=str(brief.get("brand_tone") or brief.get("tone") or ""),
        approval_required=[str(x) for x in (brief.get("approval_required") or [])],
    )


def social_to_growth(result: Dict[str, Any]) -> Handoff:
    """Validate a social-media result for handoff back to the strategy role.

    This is the return path and its honesty is what makes the loop trustworthy:
    it must say what was attempted, whether it was verified (not merely clicked),
    where the evidence is, what was measured, and what is still uncertain. A
    result that claims success without a verified outcome is rejected, because
    the strategy role plans its next experiment on exactly this report.
    """
    role = str(result.get("from_role") or "social_media_manager")
    required = ("goal", "kpi", "platform")
    for field in required:
        _required(result, field, role, "social->growth")

    # The one field the spec is strictest about: do not report a click as a win.
    outcome = result.get("verified_outcome")
    status = str(result.get("final_status") or "").upper()
    if status == "COMPLETED" and not outcome:
        raise ValueError(
            f"social->growth handoff from {role!r} reports final_status COMPLETED "
            f"but has no verified_outcome. A completion claim without verified "
            f"evidence is a false pass and will not be handed off. Set "
            f"verified_outcome, or report NOT_VERIFIED.")

    return Handoff(
        from_role=role,
        to_role=str(result.get("to_role") or "growth_manager"),
        workflow_id=str(result.get("workflow_id") or "growth_strategy"),
        stage=str(result.get("stage") or "VERIFYING"),
        goal=_required(result, "goal", role, "social->growth"),
        kpi=_required(result, "kpi", role, "social->growth"),
        target_audience=str(result.get("target_audience") or ""),
        platform=_required(result, "platform", role, "social->growth"),
        brief=str(result.get("brief") or ""),
        attempted_actions=[str(x) for x in (result.get("attempted_actions") or [])],
        verified_outcome=outcome,
        evidence_refs=[str(x) for x in (result.get("evidence") or
                                        result.get("evidence_refs") or [])],
        measured_metrics=dict(result.get("measured_metrics") or {}),
        blockers=[str(x) for x in (result.get("blockers") or [])],
        final_status=result.get("final_status"),
    )


def validate_handoff(data: Dict[str, Any]) -> Handoff:
    """Validate an already-shaped handoff dict against the model.

    Thin wrapper so callers that already have a `Handoff` dict get the same
    field-level validation without knowing which direction it was built in.
    """
    return Handoff.model_validate(data)


def is_valid_handoff(brief: Dict[str, Any], direction: str = "growth_to_social"
                      ) -> Optional[Handoff]:
    """Return the validated handoff, or None with the cause logged.

    Convenience for callers that prefer not to catch ValueError. The direction
    argument selects which constructor to run.
    """
    builders = {
        "growth_to_social": growth_to_social,
        "social_to_growth": social_to_growth,
    }
    builder = builders.get(direction)
    if builder is None:
        import logging
        logging.getLogger("BrowserClaw.handoff").error(
            "unknown handoff direction %r", direction)
        return None
    try:
        return builder(brief)
    except ValueError:
        import logging
        logging.getLogger("BrowserClaw.handoff").error(
            "handoff rejected: %s",
            _describe_error(brief, direction))
        return None


def _describe_error(brief: Dict[str, Any], direction: str) -> str:
    try:
        ({"growth_to_social": growth_to_social,
           "social_to_growth": social_to_growth})[direction](brief)
    except ValueError as exc:
        return str(exc)
    return "unknown"
