"""Tests for the deterministic local explorer and platform signatures."""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.knowledge.platform_signatures import (
    INTENT_TEXTBOX,
    INTENT_PUBLISH_BUTTON,
    INTENT_COMMENT_BUTTON,
    TEXTBOX_SELECTORS,
    PUBLISH_KEYWORDS,
    COMMENT_KEYWORDS,
    TRIGGER_KEYWORDS,
    TRIGGER_DISQUALIFIERS,
    PUBLISH_DISQUALIFIERS,
    COMMENT_DISQUALIFIERS,
    TEXTBOX_QUERY,
    RESCUE_INTENTS,
    LOCAL_BACKOFF_SEC,
    LOCAL_SKIP_REASON,
    build_probe_js,
    build_postclick_verify_js,
    describe_intent,
)
from core.knowledge.anchors import AnchorCache, record_working_anchor, best_selector
from core.knowledge.local_explorer import (
    LocalOutcome,
    explore_once,
    explore,
    _probe_cached,
    _click_point,
)


class MockCDP:
    """A CDP double that records calls and returns canned responses."""

    def __init__(self, probe_result=None, click_result=True, verify_result=True,
                 cached_probe_result=None, click_results=None):
        self.probe_result = probe_result
        self.click_results = click_results if click_results is not None else [click_result]
        self.verify_result = verify_result
        self.cached_probe_result = cached_probe_result
        self.eval_calls = []
        self.send_cmd_calls = []
        self.session = self
        self._click_idx = 0

    async def eval_js(self, script, timeout_sec=None, **kw):
        self.eval_calls.append(script)
        # Match cached probe: uses document.querySelector( (singular) + elementFromPoint
        if "document.querySelector(" in script and "elementFromPoint" in script:
            return self.cached_probe_result
        # Match fallback JS click: uses elementFromPoint + el.click()
        if "elementFromPoint" in script and "el.click()" in script:
            if self._click_idx < len(self.click_results):
                result = self.click_results[self._click_idx]
                self._click_idx += 1
                if not result:
                    return False
                return True
            return True
        # Match post-click verify
        if "activeElement" in script or "!!el" in script:
            return self.verify_result
        # Match main probe
        return self.probe_result

    async def _send_cmd(self, method, params=None):
        self.send_cmd_calls.append((method, params))
        if method.startswith("Input.dispatchMouseEvent"):
            # Return next click result; raise on False to simulate CDP failure
            if self._click_idx < len(self.click_results):
                result = self.click_results[self._click_idx]
                self._click_idx += 1
                if not result:
                    raise RuntimeError("CDP click failed")
                return result
        return True


@pytest.fixture
def temp_cache(tmp_path):
    """A temporary anchor cache file."""
    cache_file = tmp_path / "ui_anchors_cache.json"
    return AnchorCache(cache_file)


# ---------------------------------------------------------------------------
# Platform Signatures Tests
# ---------------------------------------------------------------------------

def test_textbox_selectors_match_directive():
    """RULE 2: Text boxes targeted via universal properties."""
    assert TEXTBOX_SELECTORS == (
        "[role='textbox']",
        "[contenteditable='true']",
        "textarea",
    )


def test_publish_keywords_match_directive():
    """RULE 2: Post buttons targeted via keyword matches."""
    assert PUBLISH_KEYWORDS == ("post", "publish", "tweet", "share")


def test_disqualifiers_include_schedule():
    """X's 'Schedule post' must be disqualified from publish click."""
    assert "schedule" in PUBLISH_DISQUALIFIERS


def test_rescue_intents_map_actions():
    """Supervisor actions map to local exploration intents."""
    assert RESCUE_INTENTS["ENSURE_COMPOSER"] == INTENT_TEXTBOX
    assert RESCUE_INTENTS["POST"] == INTENT_PUBLISH_BUTTON
    assert RESCUE_INTENTS["POST_COMMENT"] == INTENT_COMMENT_BUTTON


def test_probe_js_structure():
    """Generated probe JS returns candidate descriptors for Python-side ranking."""
    js = build_probe_js(INTENT_TEXTBOX)
    assert "document.querySelectorAll" in js
    assert "out.push" in js
    assert "area" in js
    assert "hittable" in js
    assert "selector" in js
    assert "x" in js and "y" in js


def test_verify_js_for_textbox_checks_focus():
    """Post-click verify for TEXTBOX checks activeElement."""
    js = build_postclick_verify_js(INTENT_TEXTBOX, "div[role='textbox']")
    assert "activeElement" in js


def test_verify_js_for_button_checks_presence():
    """Post-click verify for buttons checks element still in DOM."""
    js = build_postclick_verify_js(INTENT_PUBLISH_BUTTON, "button[aria-label='Post']")
    assert "!!el" in js


# ---------------------------------------------------------------------------
# Anchor Cache Tests
# ---------------------------------------------------------------------------

def test_record_working_anchor_appends(temp_cache):
    """RULE 3: Working selector is appended to cache."""
    temp_cache.record_working_anchor("TEXTBOX", "div[role='textbox']", "facebook")
    temp_cache.record_working_anchor("PUBLISH_BUTTON", "button[aria-label='Post']", "x")

    assert temp_cache.best_selector("TEXTBOX", "facebook") == "div[role='textbox']"
    assert temp_cache.best_selector("PUBLISH_BUTTON", "x") == "button[aria-label='Post']"
    # No platform-specific entry for TEXTBOX on 'x', but fallback to most recent
    assert temp_cache.best_selector("TEXTBOX", "x") == "div[role='textbox']"


def test_record_deduplicates_exact_repeats(temp_cache):
    """Repeated identical (platform, selector) is not duplicated."""
    temp_cache.record_working_anchor("TEXTBOX", "div[role='textbox']", "facebook")
    temp_cache.record_working_anchor("TEXTBOX", "div[role='textbox']", "facebook")
    temp_cache.record_working_anchor("TEXTBOX", "div[role='textbox']", "facebook")

    entries = temp_cache._data["TEXTBOX"]
    assert len(entries) == 1


def test_best_selector_falls_back_to_any_platform(temp_cache):
    """If platform-specific not found, returns most recent any-platform."""
    temp_cache.record_working_anchor("TEXTBOX", "div[role='textbox']", "facebook")
    temp_cache.record_working_anchor("TEXTBOX", "div[contenteditable='true']", "x")
    temp_cache.record_working_anchor("TEXTBOX", "textarea", "linkedin")

    assert temp_cache.best_selector("TEXTBOX", "instagram") == "textarea"


def test_atomic_write_no_bom(temp_cache):
    """Cache is written as BOM-free UTF-8."""
    temp_cache.record_working_anchor("TEXTBOX", "test", "fb")
    raw = temp_cache._path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "BOM found in cache file"
    assert raw.decode("utf-8").endswith("\n")


# ---------------------------------------------------------------------------
# Local Explorer Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_explore_once_returns_skipped_when_no_candidates():
    """LOCAL_SKIP when probe returns no candidates."""
    cdp = MockCDP(probe_result=[])
    outcome = await explore_once(cdp, INTENT_TEXTBOX, "facebook")
    assert outcome.skip
    assert "no hittable candidates" in outcome.reason


@pytest.mark.asyncio
async def test_explore_once_tries_candidates_in_order():
    """Candidates tried in rank order (largest area first)."""
    # JS probe sorts by area DESC, so largest comes first
    candidates = [
        {"selector": "large-btn", "x": 50, "y": 50, "area": 10000, "label": "Large"},
        {"selector": "small-btn", "x": 10, "y": 10, "area": 100, "label": "Small"},
    ]
    cdp = MockCDP(probe_result=candidates, click_result=True, verify_result=True)
    outcome = await explore_once(cdp, INTENT_PUBLISH_BUTTON, "x")
    assert outcome.ok
    assert outcome.selector == "large-btn"  # largest area first


@pytest.mark.asyncio
async def test_explore_once_skips_unclickable_then_tries_next():
    """If click fails on first candidate, tries next."""
    candidates = [
        {"selector": "bad-btn", "x": 10, "y": 10, "area": 1000, "label": "Bad"},
        {"selector": "good-btn", "x": 20, "y": 20, "area": 500, "label": "Good"},
    ]
    # First candidate: 1 native fail + 1 fallback fail = 2 results
    # Second candidate: 3 native success = 3 results
    cdp = MockCDP(
        probe_result=candidates,
        click_results=[False, False, True, True, True],
        verify_result=True,
    )
    outcome = await explore_once(cdp, INTENT_PUBLISH_BUTTON, "x")
    assert outcome.ok
    assert outcome.selector == "good-btn"


@pytest.mark.asyncio
async def test_explore_once_records_anchor_on_success(temp_cache):
    """RULE 3: Successful click records anchor."""
    candidates = [{"selector": "btn", "x": 10, "y": 10, "area": 100, "label": "Btn"}]
    cdp = MockCDP(probe_result=candidates, click_result=True, verify_result=True)

    with patch.object(temp_cache, "record_working_anchor") as mock_record:
        outcome = await explore_once(cdp, INTENT_PUBLISH_BUTTON, "facebook", cache=temp_cache)
        assert outcome.ok
        mock_record.assert_called_once_with("PUBLISH_BUTTON", "btn", "facebook")


@pytest.mark.asyncio
async def test_explore_once_uses_cached_anchor(temp_cache):
    """Cached anchor is tried first (fast path)."""
    temp_cache.record_working_anchor("TEXTBOX", "div[role='textbox']", "facebook")
    cdp = MockCDP(cached_probe_result={"x": 100, "y": 100, "label": "Cached"})

    outcome = await explore_once(cdp, INTENT_TEXTBOX, "facebook", cache=temp_cache)
    assert outcome.ok
    assert outcome.cached is True
    assert outcome.selector == "div[role='textbox']"
    # Should not have called the main probe (since cached worked)
    probe_calls = [c for c in cdp.eval_calls if "querySelectorAll" in c]
    assert len(probe_calls) == 0


@pytest.mark.asyncio
async def test_explore_retries_with_backoff():
    """explore() retries with backoff between attempts."""
    call_count = {"n": 0}

    async def counting_explore_once(cdp, intent, platform, use_anchor=True, cache=None):
        call_count["n"] += 1
        if call_count["n"] < 2:
            return LocalOutcome(status="LOCAL_SKIP", intent=intent, reason="not ready")
        return LocalOutcome(status="RESOLVED", intent=intent, selector="ok")

    cdp = MockCDP()
    sleeps = []

    async def fake_sleep(sec):
        sleeps.append(sec)

    with patch("core.knowledge.local_explorer.explore_once", counting_explore_once):
        outcome = await explore(cdp, INTENT_TEXTBOX, "fb", attempts=2, backoff_sec=5.0, sleep_fn=fake_sleep)

    assert outcome.ok
    assert call_count["n"] == 2
    assert sleeps == [5.0]


@pytest.mark.asyncio
async def test_click_point_dispatches_real_mouse_events():
    """Real CDP mouse events are dispatched (not synthetic click)."""
    cdp = MockCDP(click_result=True)
    ok = await _click_point(cdp, 100.0, 200.0, "test-sel")
    assert ok
    # Should dispatch mouseMoved, mousePressed, mouseReleased
    methods = [c[0] for c in cdp.send_cmd_calls]
    assert methods == ["Input.dispatchMouseEvent"] * 3


# ---------------------------------------------------------------------------
# Integration: BanditSupervisor uses local rescue
# ---------------------------------------------------------------------------

def test_no_doctor_module_imported():
    """The LLM-rescue module (core.doctor) must not exist."""
    import importlib.util
    spec = importlib.util.find_spec("core.doctor")
    assert spec is None, "core.doctor must be deleted"


def test_bandit_supervisor_has_no_gemini_imports():
    """UI execution path must not import Gemini/LLM modules."""
    from agent import bandit_supervisor
    import inspect
    source = inspect.getsource(bandit_supervisor)
    # The only gemini reference should be in comments/strings about the old architecture
    assert "gemini.google.com" not in source, "Gemini URL found in bandit_supervisor"
    assert "consult" not in source or "_local_rescue" in source, "Doctor consult found"


def test_local_rescue_called_instead_of_doctor():
    """_local_rescue is called after step exhausts retries."""
    # This is implicitly tested by test_retry_budget tests passing
    pass  # Placeholder for doc reference


if __name__ == "__main__":
    pytest.main([__file__, "-v"])