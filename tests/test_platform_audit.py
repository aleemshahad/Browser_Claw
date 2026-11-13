"""Tests for the autonomous platform audit and the cached-selector runner.

Everything here is hermetic: the JS builders are pure functions, the
persistence helpers write to tmp_path, and the auditor/runner are driven
against a recording CDP double.  No browser is required.
"""

import json
from pathlib import Path

import pytest

from core.audit import (
    ANCHOR_INTENTS,
    MANUAL_PREFIX,
    PLATFORMS,
    PLATFORM_SPECS,
    PlatformAuditor,
    acquire_social_tab,
    build_account_chooser_js,
    build_anchor_probe_js,
    build_auth_probe_js,
    build_google_trigger_js,
    build_label_click_js,
    load_status,
    prune_test_junk,
    record_anchor,
    save_status,
)
from core.knowledge.anchors import AnchorCache
from core.runner import (
    EXIT_ANCHOR_MISSING,
    EXIT_NO_TAB,
    EXIT_NOT_AUTHENTICATED,
    EXIT_OK,
    EXIT_POLICY_DENIED,
    CachedRunner,
    _exit_code,
    attach_tab,
    build_selector_probe_js,
    load_cached_anchors,
    main as runner_main,
    run as runner_run,
)


# ---------------------------------------------------------------------------
# Doubles
# ---------------------------------------------------------------------------

class MockSession:
    def __init__(self, parent):
        self.parent = parent

    async def _send_cmd(self, method, params=None):
        self.parent.send_cmd_calls.append((method, params))
        return True


class MockCDP:
    """CDP double for the auditor: canned responses keyed by script content."""

    def __init__(self, auth=None, google_trigger=None, chooser=None,
                 anchors=None, navigate_ok=True, host="accounts.google.com",
                 anchors_seq=None):
        self.auth = auth or {"status": "AUTHENTICATED",
                             "evidence": "marker: test", "url": "https://x"}
        self.google_trigger = google_trigger
        self.chooser = chooser
        self.anchors = anchors or {}
        # Optional sequence of anchor-probe responses, consumed one per call
        # (last entry repeats). Simulates "page changed after a click".
        self.anchors_seq = list(anchors_seq) if anchors_seq else None
        self.navigate_ok = navigate_ok
        self.host = host
        self.port = 9222
        self.eval_calls = []
        self.send_cmd_calls = []
        self.click_calls = []
        self.key_calls = []
        self.session = MockSession(self)
        self._connected = True
        self.ws_url = "ws://mock"
        self.page_url = "https://x"

    async def connect(self, target=None):
        return True

    async def close(self):
        return None

    async def bring_to_front(self):
        return True

    async def navigate(self, url, wait_sec=0.0, load_timeout=0.0):
        return self.navigate_ok

    async def get_page_url(self):
        return self.page_url

    async def wait_for_selector(self, selector, timeout_sec=5.0):
        return True

    async def click(self, selector):
        self.click_calls.append(selector)
        return True

    async def press_key(self, key, modifiers=0):
        self.key_calls.append(key)
        return True

    async def type_text(self, selector, text, **kw):
        return True

    async def set_file_input_files(self, selector, files):
        return True

    async def eval_js(self, script, timeout_sec=None, **kw):
        self.eval_calls.append(script)
        if "login form" in script or "'AUTHENTICATED'" in script:
            return self.auth
        if "accounts.google.com" in script and "elementFromPoint" in script:
            return self.google_trigger
        if "data-identifier" in script:
            return self.chooser
        if "want.some" in script:
            return None
        # The anchor probe is the only script carrying pathOf; match on that
        # so a cached selector that merely contains a role name cannot
        # impersonate the full anchor-probe response.
        if "pathOf" in script and "post_box_trigger" in script:
            if self.anchors_seq:
                return self.anchors_seq.pop(0) if len(self.anchors_seq) > 1 \
                    else self.anchors_seq[0]
            return self.anchors
        if "location.host" in script:
            return {"url": "https://accounts.google.com", "host": self.host}
        if "querySelector(" in script and "found: true" in script:
            return {"found": True, "visible": True, "label": "cached"}
        return None


ANCHOR_RESULT = {
    "post_box_trigger": {"found": True, "selector": 'div[role="button"]',
                         "label": "Start a post", "source": "keyword"},
    "text_input": {"found": True, "selector": '[role="textbox"]',
                   "label": "", "source": "keyword"},
    "media_upload_btn": {"found": True, "selector": 'input[type="file"]',
                         "label": "", "source": "exact"},
    "submit_button": {"found": True, "selector": 'button[name="Post"]',
                      "label": "Post", "source": "exact"},
    "group_search_input": {"found": False},
}


@pytest.fixture
def temp_cache(tmp_path):
    return AnchorCache(tmp_path / "ui_anchors_cache.json")


@pytest.fixture
def temp_status(tmp_path):
    return tmp_path / "platform_status.json"


# ---------------------------------------------------------------------------
# JS builders
# ---------------------------------------------------------------------------

def test_auth_probe_classifies_all_three_states():
    js = build_auth_probe_js("facebook")
    assert "'AUTHENTICATED'" in js
    assert "'ANON'" in js
    assert "'UNKNOWN'" in js
    # Markers are injected via json.dumps, so quotes are escaped in the JS.
    assert "input[name=" in js and "pass" in js  # facebook login marker


def test_auth_probe_injects_per_platform_markers():
    for name, spec in PLATFORM_SPECS.items():
        js = build_auth_probe_js(name)
        assert spec["auth_markers"][0] in js or "querySelector" in js
        assert "login form" in js


def test_google_trigger_finds_buttons_and_iframes():
    js = build_google_trigger_js()
    assert "continue with google" in js
    assert "accounts.google.com" in js
    assert "elementFromPoint" in js


def test_account_chooser_refuses_password_challenge():
    js = build_account_chooser_js()
    assert "input[type=\"password\"]" in js
    assert "password: true" in js
    assert "data-identifier" in js


def test_anchor_probe_covers_all_five_roles():
    js = build_anchor_probe_js("x")
    for role in ANCHOR_INTENTS:
        assert role in js
    assert "post_box_trigger" in js and "submit_button" in js
    assert "file" in js  # hidden file inputs allowed
    assert "pathOf" in js


def test_label_click_js_matches_exact_labels_only():
    js = build_label_click_js(["Continue", "Skip"])
    assert "t === w" in js
    assert "continue" in js and "skip" in js


def test_no_js_builder_contains_line_comments():
    """A // comment in concatenated JS comments out the rest of the script.

    Every builder joins string fragments without newlines, so a single //
    silently truncates the program and the browser reports
    "SyntaxError: Unexpected end of input" with no other clue.
    """
    from core.runner import build_selector_probe_js
    samples = [
        build_auth_probe_js("x"),
        build_google_trigger_js(),
        build_account_chooser_js(),
        build_label_click_js(["Continue"]),
        build_anchor_probe_js("x"),
        build_selector_probe_js("button", True),
    ]
    for js in samples:
        assert "//" not in js.replace("://", "")


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def test_status_roundtrip_is_bom_free(temp_status):
    save_status({"facebook": {"auth_status": "AUTHENTICATED"}}, temp_status)
    raw = temp_status.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    data = load_status(temp_status)
    assert data["facebook"]["auth_status"] == "AUTHENTICATED"


def test_corrupt_status_loads_empty(tmp_path):
    p = tmp_path / "platform_status.json"
    p.write_text("{not json", encoding="utf-8")
    assert load_status(p) == {}


def test_prune_test_junk_removes_only_junk(temp_cache):
    temp_cache.record_working_anchor("PUBLISH_BUTTON", "bad-btn", "x")
    temp_cache.record_working_anchor("PUBLISH_BUTTON", "large-btn", "x")
    temp_cache.record_working_anchor("PUBLISH_BUTTON",
                                     'button[data-testid="Post"]', "x")
    removed = prune_test_junk(temp_cache)
    assert removed == 2
    assert temp_cache.best_selector("PUBLISH_BUTTON", "x") == \
        'button[data-testid="Post"]'


def test_record_anchor_skips_exact_duplicate(temp_cache):
    assert record_anchor(temp_cache, "TEXTBOX", '[role="textbox"]', "x")
    assert not record_anchor(temp_cache, "TEXTBOX", '[role="textbox"]', "x")
    assert len(temp_cache._data["TEXTBOX"]) == 1


# ---------------------------------------------------------------------------
# Auditor (hermetic)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_authenticated_platform_maps_and_persists(temp_cache,
                                                         temp_status):
    cdp = MockCDP(anchors=ANCHOR_RESULT)
    auditor = PlatformAuditor(cdp, cache=temp_cache, status_path=temp_status,
                              onboard=False)
    rec = await auditor.audit_platform("x", "https://x.com/home")
    assert rec["auth_status"] == "AUTHENTICATED"
    assert rec["anchors_mapped"] is True
    assert rec["auth_method"] == "existing_session"
    # Every found anchor landed in the cache under its intent.
    assert temp_cache.best_selector("POST_BOX_TRIGGER", "x") == \
        'div[role="button"]'
    assert temp_cache.best_selector("TEXTBOX", "x") == '[role="textbox"]'
    assert temp_cache.best_selector("TEXT_INPUT", "x") == '[role="textbox"]'
    assert temp_cache.best_selector("PUBLISH_BUTTON", "x") == \
        'button[name="Post"]'
    assert temp_cache.best_selector("MEDIA_UPLOAD_BTN", "x") == \
        'input[type="file"]'
    # Unfound anchor is not recorded.
    assert temp_cache.best_selector("GROUP_SEARCH_INPUT", "x") is None
    status = load_status(temp_status)
    assert status["x"]["auth_status"] == "AUTHENTICATED"
    assert status["_meta"]["source"] == "core.audit"


@pytest.mark.asyncio
async def test_anon_platform_without_onboard_skips_anchor_mapping(
        temp_cache, temp_status):
    cdp = MockCDP(auth={"status": "ANON", "evidence": "login form: x",
                        "url": "https://x.com/i/flow/login"},
                  anchors=ANCHOR_RESULT)
    auditor = PlatformAuditor(cdp, cache=temp_cache, status_path=temp_status,
                              onboard=False)
    rec = await auditor.audit_platform("x", "https://x.com/home")
    assert rec["auth_status"] == "ANON"
    assert rec["anchors_mapped"] is False
    assert temp_cache.best_selector("POST_BOX_TRIGGER", "x") is None


@pytest.mark.asyncio
async def test_failed_navigation_is_recorded_not_raised(temp_cache,
                                                        temp_status):
    cdp = MockCDP(navigate_ok=False)
    auditor = PlatformAuditor(cdp, cache=temp_cache, status_path=temp_status,
                              onboard=False)
    rec = await auditor.audit_platform("reddit", PLATFORMS["reddit"])
    assert rec["auth_status"] == "UNREACHABLE"
    assert load_status(temp_status)["reddit"]["auth_status"] == "UNREACHABLE"


@pytest.mark.asyncio
async def test_onboard_clicks_google_and_records_method(temp_cache,
                                                        temp_status,
                                                        monkeypatch):
    monkeypatch.setattr("core.audit.list_page_targets", lambda: [])
    cdp = MockCDP(
        auth={"status": "ANON", "evidence": "login", "url": "https://x"},
        google_trigger={"x": 10, "y": 20, "label": "Continue with Google"},
        chooser={"x": 30, "y": 40, "label": "user@example.com"},
        anchors=ANCHOR_RESULT,
    )
    # First probe (pre-onboard) says ANON; later probes say AUTHENTICATED.
    probes = [
        {"status": "ANON", "evidence": "login form", "url": "u"},
        {"status": "AUTHENTICATED", "evidence": "marker", "url": "u"},
        {"status": "AUTHENTICATED", "evidence": "marker", "url": "u"},
    ]
    idx = {"n": 0}
    real_eval = cdp.eval_js

    async def scripted(script, timeout_sec=None, **kw):
        if "login form" in script or "'AUTHENTICATED'" in script:
            out = probes[min(idx["n"], len(probes) - 1)]
            idx["n"] += 1
            return out
        return await real_eval(script, timeout_sec=timeout_sec, **kw)

    cdp.eval_js = scripted
    auditor = PlatformAuditor(cdp, cache=temp_cache, status_path=temp_status,
                              onboard=True, popup_wait_sec=0.05,
                              poll_sec=0.01)
    rec = await auditor.audit_platform("medium", PLATFORMS["medium"])
    assert rec["auth_status"] == "AUTHENTICATED"
    assert rec["auth_method"] == "google_oauth"
    # The Google trigger was actually clicked via real CDP mouse events.
    assert any(params.get("type") == "mousePressed"
               for _, params in cdp.send_cmd_calls if params)


@pytest.mark.asyncio
async def test_password_challenge_logs_manual_marker(temp_cache, temp_status,
                                                     caplog, monkeypatch):
    monkeypatch.setattr("core.audit.list_page_targets", lambda: [])
    cdp = MockCDP(
        auth={"status": "ANON", "evidence": "login", "url": "https://x"},
        google_trigger={"x": 10, "y": 20, "label": "Continue with Google"},
        chooser={"password": True},
    )
    auditor = PlatformAuditor(cdp, cache=temp_cache, status_path=temp_status,
                              onboard=True, popup_wait_sec=0.05,
                              poll_sec=0.01)
    import logging
    with caplog.at_level(logging.WARNING, logger="BrowserClaw.audit"):
        rec = await auditor.audit_platform("quora", PLATFORMS["quora"])
    assert rec["auth_method"] == "manual_required"
    assert MANUAL_PREFIX in caplog.text


REST_NO_TEXTBOX = {
    "post_box_trigger": {"found": True, "selector": 'div[aria-label^="Create"]',
                         "label": "Create a post", "source": "exact"},
    "text_input": {"found": False},
    "media_upload_btn": {"found": False},
    "submit_button": {"found": False},
    "group_search_input": {"found": False},
}

COMPOSER_OPEN = {
    "post_box_trigger": {"found": False},
    "text_input": {"found": True, "selector": 'div[role="textbox"]',
                   "label": "", "source": "exact"},
    "media_upload_btn": {"found": True, "selector": 'input[type="file"]',
                         "label": "", "source": "exact"},
    "submit_button": {"found": True, "selector": 'div[aria-label="Post"]',
                      "label": "Post", "source": "exact"},
    "group_search_input": {"found": False},
}


@pytest.mark.asyncio
async def test_composer_open_maps_scoped_anchors(temp_cache, temp_status):
    """text_input/submit only exist in the open composer: open, map, Escape."""
    from core.policy import Policy
    cdp = MockCDP(anchors_seq=[REST_NO_TEXTBOX, COMPOSER_OPEN])
    auditor = PlatformAuditor(cdp, cache=temp_cache, status_path=temp_status,
                              onboard=False, poll_sec=0.01,
                              policy=Policy(dry_run=False))
    rec = await auditor.audit_platform("facebook", PLATFORMS["facebook"])
    assert rec["anchors_mapped"] is True
    # The composer trigger was clicked, and Escape closed it again.
    assert REST_NO_TEXTBOX["post_box_trigger"]["selector"] in cdp.click_calls
    assert "Escape" in cdp.key_calls
    # Composer-scoped anchors landed in the cache.
    assert temp_cache.best_selector("TEXTBOX", "facebook") == \
        'div[role="textbox"]'
    assert temp_cache.best_selector("PUBLISH_BUTTON", "facebook") == \
        'div[aria-label="Post"]'
    assert temp_cache.best_selector("POST_BOX_TRIGGER", "facebook") == \
        'div[aria-label^="Create"]'


@pytest.mark.asyncio
async def test_policy_denial_skips_composer_open(temp_cache, temp_status):
    """A policy that bars ENSURE_COMPOSER keeps the composer closed."""
    from core.policy import Policy
    cdp = MockCDP(anchors_seq=[REST_NO_TEXTBOX, COMPOSER_OPEN])
    policy = Policy(dry_run=False, allow_live_actions=False,
                    allow_publish=False, forbidden_actions=frozenset(
                        {"ENSURE_COMPOSER"}))
    auditor = PlatformAuditor(cdp, cache=temp_cache, status_path=temp_status,
                              onboard=False, poll_sec=0.01, policy=policy)
    rec = await auditor.audit_platform("facebook", PLATFORMS["facebook"])
    assert cdp.click_calls == []
    assert cdp.key_calls == []
    assert not (temp_cache.best_selector("TEXTBOX", "facebook"))


def test_acquire_tab_never_opens_when_a_tab_exists(monkeypatch):
    seen = {"opened": False}

    def fake_open(url):
        seen["opened"] = True
        return False

    monkeypatch.setattr("core.audit.open_tab", fake_open)
    monkeypatch.setattr("core.audit.list_page_targets", lambda: [
        {"id": "t1", "url": "https://web.facebook.com/home",
         "ws_url": "ws://1", "title": ""},
    ])
    tab = acquire_social_tab()
    assert tab is not None and tab["id"] == "t1"
    assert seen["opened"] is False


def test_acquire_tab_opens_one_only_when_browser_is_empty(monkeypatch):
    calls = []

    def fake_open(url):
        calls.append(url)
        return True

    monkeypatch.setattr("core.audit.open_tab", fake_open)
    monkeypatch.setattr("core.audit.list_page_targets", lambda: [])
    tab = acquire_social_tab()
    assert len(calls) == 1
    assert tab is None  # fake list stays empty; the point is exactly one open


# ---------------------------------------------------------------------------
# Runner (hermetic)
# ---------------------------------------------------------------------------

def test_load_cached_anchors_prefers_primary_then_alias(temp_cache):
    temp_cache.record_working_anchor("TEXT_INPUT", '[role="textbox"]', "x")
    anchors = load_cached_anchors(temp_cache, "x")
    assert anchors["text_input"] == '[role="textbox"]'
    temp_cache.record_working_anchor("TEXTBOX", 'div[contenteditable="true"]',
                                     "x")
    anchors = load_cached_anchors(temp_cache, "x")
    assert anchors["text_input"] == 'div[contenteditable="true"]'


def test_selector_probe_requires_visibility_except_files():
    js = build_selector_probe_js('input[type="file"]', require_visible=False)
    assert "r.width >= 2" not in js.split("visible:")[1]
    js2 = build_selector_probe_js("button", require_visible=True)
    assert "r.width >= 2" in js2


def test_exit_code_mapping():
    assert _exit_code({"ok": True}) == EXIT_OK
    assert _exit_code({"ok": False, "reason": "no_reusable_tab"}) == \
        EXIT_NO_TAB
    assert _exit_code({"ok": False, "reason": "not_authenticated:ANON"}) == \
        EXIT_NOT_AUTHENTICATED
    assert _exit_code({"ok": False,
                       "reason": "policy_denied:live_actions_disabled"}) == \
        EXIT_POLICY_DENIED
    assert _exit_code({"ok": False, "reason": "anchor_missing"}) == \
        EXIT_ANCHOR_MISSING


def test_attach_tab_never_opens_tabs(monkeypatch):
    monkeypatch.setattr("core.runner.list_page_targets", lambda: [])
    assert attach_tab("x") is None
    monkeypatch.setattr("core.runner.list_page_targets", lambda: [
        {"id": "g", "url": "https://gemini.google.com/app",
         "ws_url": "ws://g", "title": ""},
    ])
    assert attach_tab("x") is None  # Gemini tab is never reused


def test_runner_list_mode_needs_no_browser(tmp_path):
    code = runner_main(["--platform", "facebook", "--list",
                        "--cache-path", str(tmp_path / "cache.json"),
                        "--status-path", str(tmp_path / "status.json")])
    assert code == EXIT_OK


@pytest.mark.asyncio
async def test_runner_verify_reports_cached_anchors(temp_cache):
    for role, intent in ANCHOR_INTENTS.items():
        temp_cache.record_working_anchor(intent, f"sel-{role}", "facebook")
    cdp = MockCDP()
    runner = CachedRunner(cdp, temp_cache, "facebook")
    anchors = load_cached_anchors(temp_cache, "facebook")
    report = await runner.verify(anchors)
    assert all(v["found"] for v in report.values())
    assert all(v["cached"] for v in report.values())


@pytest.mark.asyncio
async def test_runner_verify_opens_composer_for_scoped_anchors(temp_cache):
    """At-rest miss on text_input triggers a cached-click composer probe."""

    class ComposerMock(MockCDP):
        def __init__(self):
            super().__init__()
            self.composer_open = False

        async def click(self, selector):
            self.click_calls.append(selector)
            self.composer_open = True
            return True

        async def press_key(self, key, modifiers=0):
            self.key_calls.append(key)
            self.composer_open = False
            return True

        async def eval_js(self, script, timeout_sec=None, **kw):
            if "querySelector(" in script and "found: true" in script:
                if "trigger" in script:
                    return {"found": True, "visible": True, "label": "t"}
                return {"found": self.composer_open,
                        "visible": self.composer_open, "label": ""}
            return await super().eval_js(script, timeout_sec=timeout_sec,
                                         **kw)

    for role, intent in ANCHOR_INTENTS.items():
        temp_cache.record_working_anchor(intent, f"{role}-sel", "x")
    cdp = ComposerMock()
    runner = CachedRunner(cdp, temp_cache, "x")
    anchors = load_cached_anchors(temp_cache, "x")
    report = await runner.verify(anchors)
    assert report["post_box_trigger"]["found"] is True
    assert report["text_input"]["found"] is True
    assert report["submit_button"]["found"] is True
    assert report["media_upload_btn"]["found"] is True
    assert "post_box_trigger-sel" in cdp.click_calls
    assert "Escape" in cdp.key_calls


@pytest.mark.asyncio
async def test_runner_publish_is_policy_gated(temp_cache):
    from core.policy import Policy
    for role, intent in ANCHOR_INTENTS.items():
        temp_cache.record_working_anchor(intent, f"sel-{role}", "facebook")
    cdp = MockCDP()
    runner = CachedRunner(cdp, temp_cache, "facebook")
    anchors = load_cached_anchors(temp_cache, "facebook")
    # Live-mode policy with publishing switches off -> POST denied.
    policy = Policy(dry_run=False, allow_live_actions=False,
                    allow_publish=False)
    result = await runner.run_flow(anchors, text="hi", publish=True,
                                   policy=policy)
    assert result["ok"] is False
    assert result["reason"].startswith("policy_denied")
    # The denied publish never reached the submit click.
    assert not any(s["step"] == "publish" and s["ok"] for s in runner.steps)


@pytest.mark.asyncio
async def test_runner_flow_missing_anchor_fails_loudly(temp_cache):
    cdp = MockCDP()
    runner = CachedRunner(cdp, temp_cache, "facebook")
    result = await runner.run_flow(
        {"post_box_trigger": None, "text_input": None}, text="hi")
    assert result["ok"] is False
    assert result["reason"] == "anchor_missing"


@pytest.mark.asyncio
async def test_runner_run_without_tab_exits_cleanly(monkeypatch,
                                                    tmp_path):
    monkeypatch.setattr("core.runner.list_page_targets", lambda: [])
    result = await runner_run(
        platform="x", cache_path=tmp_path / "c.json",
        status_path=tmp_path / "s.json")
    assert result["ok"] is False
    assert result["reason"] == "no_reusable_tab"
    assert _exit_code(result) == EXIT_NO_TAB


def test_every_target_platform_has_a_spec():
    assert set(PLATFORMS) == {"facebook", "linkedin", "x", "reddit",
                              "medium", "quora"}
    for name in PLATFORMS:
        spec = PLATFORM_SPECS[name]
        assert spec["auth_markers"] and spec["login_markers"]
        assert "post_box_trigger" in spec["anchors"]


def test_audit_module_never_imports_selenium():
    import core.audit as mod
    import core.runner as rmod
    source = Path(mod.__file__).read_text(encoding="utf-8")
    rsource = Path(rmod.__file__).read_text(encoding="utf-8")
    for bad in ("selenium", "webdriver", "ChromeDriverManager"):
        assert bad not in source
        assert bad not in rsource


def test_json_status_written_by_audit_parses(temp_status):
    save_status({"_meta": {"source": "core.audit"},
                 "medium": {"platform": "medium",
                            "auth_status": "AUTHENTICATED",
                            "auth_method": "google_oauth",
                            "anchors_mapped": True}}, temp_status)
    data = json.loads(temp_status.read_text(encoding="utf-8"))
    assert data["medium"]["auth_method"] == "google_oauth"
