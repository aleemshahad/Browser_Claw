"""BrowserClaw V0.7 — Encoding-Equivalence Test (P5)

The evaluation suite must run the EXACT production encoding path and the
EXACT production goal semantics — never a second, divergent implementation.
These checks pin that equivalence and the deletion of the old duplicate
browser modules (executor / verifier / observer / page_state).
"""

import importlib

from _common import run, summary


def test_eval_uses_production_encoder():
    import v07.evaluation.evaluate_v07 as ev
    import v07.brain.state_encoder as se
    assert ev.StateEncoder is se.StateEncoder, \
        "evaluation must use v07.brain.state_encoder.StateEncoder"
    return "evaluate_v07.StateEncoder -> production encoder"


def test_output_model_matches_loader():
    from v07.brain.state_encoder import StateEncoder
    from v07.brain.v06.loader import FEATURE_NAMES, NUM_FEATURES
    from v07.environment.browser_test_environment import SimulatedBrowserAdapter
    from v07.evaluation.state_bridge import evidence_from_browser_state

    adapter = SimulatedBrowserAdapter(seed=42)
    adapter.connect()
    try:
        context = adapter.setup_scenario("s1_element_available")
        state = adapter.observe_state()
        ev = evidence_from_browser_state(state, context)
        vec = StateEncoder().encode(state, ev, context)
        assert vec.shape == (NUM_FEATURES,), f"shape {vec.shape}"
        desc = StateEncoder().describe(vec)
        assert list(desc.keys()) == FEATURE_NAMES, \
            f"feature order mismatch:\n{list(desc.keys())}\n{FEATURE_NAMES}"
        assert all(0.0 <= v <= 1.0 for v in vec), "values must be in [0,1]"
        return f"{NUM_FEATURES} features, order matches FEATURE_NAMES"
    finally:
        adapter.close()


def test_production_env_uses_same_encoder():
    import v07.environment.real_browser_environment as rbe
    import v07.brain.state_encoder as se
    assert rbe.StateEncoder is se.StateEncoder
    return "real_browser_environment.StateEncoder -> production encoder"


def test_old_duplicate_modules_deleted():
    for mod in ("v07.browser.executor", "v07.browser.verifier",
                "v07.browser.observer", "v07.browser.page_state"):
        try:
            importlib.import_module(mod)
        except ModuleNotFoundError:
            continue
        raise AssertionError(f"{mod} still importable — must be deleted")
    return "duplicate browser modules removed"


if __name__ == "__main__":
    print("== encoding_equivalence_test ==")
    run("eval uses production encoder", test_eval_uses_production_encoder)
    run("feature order matches FEATURE_NAMES", test_output_model_matches_loader)
    run("production env uses same encoder", test_production_env_uses_same_encoder)
    run("old duplicate modules deleted", test_old_duplicate_modules_deleted)
    summary("ENCODING_EQUIVALENCE_TEST")