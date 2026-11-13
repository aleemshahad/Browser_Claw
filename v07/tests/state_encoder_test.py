"""BrowserClaw V0.7 — State Encoder Test

Pure-logic tests for the 13-feature encoder contract. No browser needed.

Run:  python v07/tests/state_encoder_test.py
"""

from _common import run, summary

import numpy as np


def _evidence(text_sim=0.0, aria_sim=0.0, count=0, visible=False, clickable=False,
              page_loaded=True, stale=False, changed=False, scroll=0.0,
              exists=None):
    from v07.browser.element_detector import ElementEvidence
    return ElementEvidence(
        target_text="t", target_aria="a", target_tag="button",
        best_text="text", best_aria="aria",
        candidate_count=count,
        text_similarity=text_sim, aria_similarity=aria_sim,
        element_visible=visible, element_clickable=clickable,
        element_exists=count > 0 if exists is None else exists,
        element_type_match=1.0,
        page_loaded=page_loaded, page_changed=changed,
        stale_error=stale, scroll_position=scroll,
        not_clickable=(count > 0 and not visible),
    )


def test_shape_and_order():
    from v07.brain.state_encoder import StateEncoder
    from v07.brain.v06.loader import FEATURE_NAMES, NUM_FEATURES, normalize_state
    from v07.browser.adapter import BrowserState

    enc = StateEncoder()
    state = BrowserState()
    vec = enc.encode(state, _evidence(), None)
    assert vec.shape == (NUM_FEATURES,), vec.shape
    expected = FEATURE_NAMES[:]
    desc = enc.describe(vec)
    assert list(desc.keys()) == expected, list(desc.keys())
    assert np.allclose(normalize_state(vec), vec)
    return f"shape=({vec.shape[0]},) names=13"


def test_zero_state():
    from v07.brain.state_encoder import StateEncoder
    from v07.browser.adapter import BrowserState
    from v07.browser.element_detector import ElementEvidence
    enc = StateEncoder()
    vec = enc.encode(BrowserState(), ElementEvidence(), None)
    assert np.all(vec == 0.0), vec
    assert vec.dtype == np.float64
    return "all-zero baseline"


def test_adapter_class_sanity():
    from v07.brain.adapter import BrainAdapter
    assert BrainAdapter.action_name(0) == "WAIT"
    assert BrainAdapter().n_parameters == 0  # instance before load
    return "adapter class constants load"


def test_saturation():
    from v07.brain.state_encoder import StateEncoder, MAX_ELEMENT_COUNT
    from v07.browser.adapter import BrowserState
    enc = StateEncoder()
    state = BrowserState(retry_count=99, consecutive_failures=99,
                         time_elapsed=9999.0, element_visible=True,
                         element_exists=True, element_clickable=True)
    vec = enc.encode(state, _evidence(count=5 * MAX_ELEMENT_COUNT, visible=True,
                                      clickable=True), None)
    assert vec[4] <= 1.0, "element_count must saturate"
    assert vec[9] == 1.0, "retry_count must saturate"
    assert vec[10] == 1.0, "time_elapsed must saturate"
    assert vec[11] == 1.0, "consecutive_failures must saturate"
    assert vec[3] == 1.0, "element_visible reflected"
    return "saturation at feature bounds"


if __name__ == "__main__":
    print("== state_encoder_test ==")
    run("shape + feature-name order", test_shape_and_order)
    run("zero-state baseline", test_zero_state)
    run("adapter class sanity", test_adapter_class_sanity)
    run("feature saturation", test_saturation)
    summary("STATE_ENCODER_TEST")