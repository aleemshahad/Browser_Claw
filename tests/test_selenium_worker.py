"""Offline-safe tests for the real-browser Selenium layer.

These tests NEVER open a browser: they cover worker construction, deterministic
observation/Wall detection logic, the frozen V0.6 13-feature encoder, and the
read-only RecoveryDecider brain bridge. Actual browser automation is exercised
only by the validated runs documented in reports/SELENIUM_VALIDATION.md.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = Path(__file__).resolve().parents[1]


def test_worker_constructs_without_opening_browser(tmp_path):
    from workers.selenium_worker import SeleniumWorker
    worker = SeleniumWorker(dry_run=True, evidence_dir=tmp_path / "evidence")
    try:
        assert worker.dry_run is True
        assert worker.is_running() is False, "no browser may be open after construction"
        assert worker.manager is not None
    finally:
        worker.close()


def test_detect_login_wall_heuristics():
    from workers.selenium_worker import detect_login_wall
    clean = {"url": "https://www.facebook.com", "title": "Facebook",
             "visible_text": "Share your day with friends."}
    ok, detail = detect_login_wall(clean)
    assert ok is False

    in_url = {"url": "https://www.facebook.com/login", "title": "Facebook",
              "visible_text": ""}
    ok, detail = detect_login_wall(in_url)
    assert ok is True
    assert "url" in detail

    in_title = {"url": "https://www.facebook.com", "title":
                "Log in to Facebook", "visible_text": ""}
    ok, detail = detect_login_wall(in_title)
    assert ok is True

    in_body = {"url": "https://www.facebook.com", "title": "Meta",
               "visible_text": "You must sign in to continue."}
    ok, detail = detect_login_wall(in_body)
    assert ok is True


def test_xpath_literal_quoting():
    from workers.selenium_worker import _xpath_literal
    assert _xpath_literal("simple") == "'simple'"
    assert _xpath_literal("With ' quote") == '"With \' quote"'
    assert _xpath_literal('With " double') == "'With \" double'"
    assert _xpath_literal("Equal = and & &&") == "'Equal = and & &&'"


def test_state_encoder_13_features():
    from workers.state_encoder import SeleniumStateEncoder, FEATURE_ORDER
    encoder = SeleniumStateEncoder()
    obs = {"ready_state": "complete", "element_visible": True,
           "element_count": 40, "stale_error": True, "not_clickable": True,
           "scroll_position": 0.9, "text_similarity": 0.4, "element_type_match": 1}
    vec = encoder.encode(obs, retry_count=2, consecutive_failures=1)
    assert vec.shape == (13,)
    assert len(FEATURE_ORDER) == 13
    assert 0.0 <= vec.max() <= 1.0
    saturated = encoder.encode(obs, retry_count=100, consecutive_failures=100)
    assert float(saturated[9]) == 1.0      # retry saturation
    assert float(saturated[11]) == 1.0     # consecutive-failure saturation
    desc = encoder.describe(vec)
    assert set(desc) == set(FEATURE_ORDER)


def test_encoder_ready_state_mapping():
    from workers.state_encoder import SeleniumStateEncoder
    encoder = SeleniumStateEncoder()
    assert float(encoder.encode({"ready_state": "complete"})[2]) == 1.0
    assert float(encoder.encode({"ready_state": "interactive"})[2]) == 0.5
    assert float(encoder.encode({"ready_state": "loading"})[2]) == 0.0
    assert float(encoder.encode({})[2]) == 0.0


def test_recovery_decider_v06_brain_readonly():
    from workers.brain_glue import ACTION_NAMES, RecoveryDecider
    decider = RecoveryDecider()
    assert decider.brain_loaded or decider.load_error
    obs = {"url": "about:blank", "title": "", "ready_state": "complete",
           "element_count": 0, "element_visible": False,
           "visible_text": "", "scroll_position": 0.0}
    decision = decider.decide(obs)
    assert decision.action_name in ACTION_NAMES
    assert decision.source in ("v06-brain", "rule-recovery",
                               "v06-brain+rule-escalation")
    assert np.asarray(decision.vector).shape == (13,)


def test_recovery_decider_escalates_after_wait_streak():
    from workers.brain_glue import ACTION_NAMES, RecoveryDecider
    decider = RecoveryDecider()
    obs = {"url": "about:blank", "title": "", "ready_state": "interactive",
           "element_count": 0, "element_visible": False, "visible_text": ""}
    sources = [decider.decide(obs) for _ in range(6)]
    for decision in sources:
        assert decision.action_name in ACTION_NAMES
    source_names = [d.source for d in sources]
    if decider.brain_loaded:
        assert "v06-brain" in source_names
        assert "v06-brain+rule-escalation" in source_names, \
            "a WAIT streak must escalate into the rule-recovery policy"
    else:
        assert set(source_names) == {"rule-recovery"}


def test_rule_recovery_policy_exhausts_actions():
    from workers.brain_glue import ACTION_NAMES, _RuleRecoveryPolicy
    policy = _RuleRecoveryPolicy()
    features = {"page_loaded": 1.0, "not_clickable": 0.0,
                "element_count": 0.0, "element_visible": 0.0}
    seen = {policy.decide(features) for _ in range(8)}
    assert seen.issubset(set(ACTION_NAMES))
    assert len(seen) >= 3, "rule policy must cycle through multiple recovery actions"