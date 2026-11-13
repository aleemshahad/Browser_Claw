"""BrowserClaw V0.7 — Evaluation State Bridge

Builds the same ElementEvidence the production loop consumes
(real_browser_environment -> BrowserObserver.observe -> detector.scan) from a
plain BrowserState, so the evaluation suite runs on the EXACT production
encoding path (v07/brain/state_encoder.StateEncoder) and the EXACT goal
semantics (v07/mission/planner.Planner.goal_met).

This is the single authorized mapping for the simulated browser. It must not
re-implement feature extraction: it only translates fields so the production
encoder/planner can run unchanged.
"""

from ..browser.adapter import ActionContext, BrowserState
from ..browser.element_detector import ElementEvidence


def evidence_from_browser_state(
        state: BrowserState,
        context: ActionContext = None) -> ElementEvidence:
    """Map a BrowserState into the ElementEvidence shape of a DOM scan.

    The simulator has no DOM, so it cannot measure text/aria similarity or a
    real tag. Those features read 0.0 (the frozen brain's "unsearched"
    semantics) and the tag match is taken from the mission context, not from
    a fabricated DOM read.
    """
    ctx = context or ActionContext()
    target_tag = (ctx.target_tag or "button").lower()
    if target_tag == "button":
        type_match = 1.0
    elif target_tag:
        type_match = 0.5   # no DOM evidence -> neutral, honest
    else:
        type_match = 0.5

    return ElementEvidence(
        target_text=ctx.target_text or "",
        target_aria=ctx.target_aria_label or "",
        target_tag=target_tag,
        candidate_count=int(getattr(state, "element_count", 0) or 0),
        text_similarity=0.0,
        aria_similarity=0.0,
        element_visible=bool(state.element_visible),
        element_clickable=bool(state.element_clickable),
        element_exists=bool(state.element_exists),
        element_type_match=type_match,
        page_loaded=bool(state.page_loaded),
        page_changed=bool(state.page_changed),
        scroll_position=float(getattr(state, "scroll_position", 0.0) or 0.0),
        stale_error=bool(state.stale_error_occurred),
        not_clickable=bool(state.not_clickable),
    )