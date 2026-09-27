"""Offline regression tests for the v09 stabilization fixes.

These cover the three failures that were stopping cycles, none of which need a
live browser:

  * the cycle aborting outright when Gemini could not produce artwork
  * the Sentinel firing ESC_MODAL while a compose dialog was still mounting
  * the bandit handing out ESC_MODAL during that same window

A tiny fake CDP engine stands in for the real one: every test asserts on the
scripts and commands the production code would have sent.
"""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bridge.gemini_session as gs
import core.semantic_finder as sf
import core.sentinel as sentinel
from agent.bandit_supervisor import ARMS, ContextualBandit
from browser import cdp_engine


class FakeEngine:
    """Records every eval_js script and dispatched mouse event."""

    def __init__(self, answers=None, session_ok=True):
        self.scripts = []
        self.commands = []
        self.answers = answers or {}
        self.session_ok = session_ok
        self.session = self

    async def eval_js(self, script, timeout_sec=None, await_promise=False):
        self.scripts.append(script)
        for needle, value in self.answers.items():
            if needle in script:
                return value
        return None

    async def _send_cmd(self, method, params=None):
        self.commands.append((method, params or {}))

    async def bring_to_front(self):
        return True

    async def close(self):
        return True


# A resolved click target as _click_matching expects to receive.
CLICK_POINT = {"x": 400.0, "y": 300.0, "label": "Create a post"}


# ---------------------------------------------------------------------------
# Task 1a: the banner is enrichment, never a precondition
# ---------------------------------------------------------------------------


def test_generate_cycle_banner_returns_str_never_none():
    """A failed generation must degrade to '' or the default, never None.

    `main.py` checks truthiness, so a None here is not an error state — it is a
    crash waiting on `.strip()`.
    """
    import inspect

    sig = inspect.signature(gs.generate_cycle_banner)
    assert sig.return_annotation is str, "must return str so text-only is expressible"


def test_fallback_banner_prefers_checked_in_default(tmp_path, monkeypatch):
    default = tmp_path / "default_banner.png"
    default.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
    monkeypatch.setattr(gs, "DEFAULT_BANNER_FILE", default)

    assert gs.fallback_banner_path() == str(default.resolve())


def test_fallback_banner_is_empty_when_no_default(tmp_path, monkeypatch):
    """No default on disk means text-only, not an exception."""
    monkeypatch.setattr(gs, "DEFAULT_BANNER_FILE", tmp_path / "absent.png")

    assert gs.fallback_banner_path() == ""


def test_banner_failure_degrades_instead_of_raising(monkeypatch):
    """A 500 mid-generation must land on the default, not propagate."""
    default = Path("data/default_banner.png")
    monkeypatch.setattr(gs, "DEFAULT_BANNER_FILE", default)

    async def boom(*_a, **_k):
        raise RuntimeError("HTTP 500 from Gemini")

    monkeypatch.setattr(gs, "_submit_fresh_prompt", boom)

    class E:
        async def connect(self, **_k):
            return True

        async def bring_to_front(self):
            return True

        async def close(self):
            return True

    monkeypatch.setattr(gs, "CDPEngine", lambda: E())

    result = asyncio.run(gs.generate_cycle_banner())
    assert result == (str(default.resolve()) if default.is_file() else "")


def test_fetch_budget_is_tight_and_render_budget_is_not():
    """25s applies to extraction only; rendering stays generous.

    Capping the render at 25s would guarantee a text-only cycle, because Gemini
    routinely needs 30-90s to produce an image.
    """
    assert gs.BANNER_FETCH_BUDGET_SEC == 25.0

    import inspect

    sig = inspect.signature(gs._download_banner_image)
    assert sig.parameters["timeout_sec"].default == 180.0
    assert sig.parameters["fetch_budget_sec"].default == 25.0


def test_main_has_no_banner_abort():
    """The cycle must never refuse to publish over a missing image."""
    import main

    source = Path(main.__file__).read_text(encoding="utf-8")
    assert "no cycle banner; no platforms will be published" not in source
    assert "cycle banner generation failed" not in source


def test_live_contract_without_banner_is_text_only():
    """An empty banner_path must yield a valid, shorter contract."""
    import main

    with_image = main.build_contract("hello world", False, "facebook", "", "C:/x.png")
    without = main.build_contract("hello world", False, "facebook", "", "")

    assert any(s.action == "ATTACH_BANNER" for s in with_image.steps)
    assert not any(s.action == "ATTACH_BANNER" for s in without.steps)
    # The rest of the mission is untouched: this degrades, it does not shrink.
    assert any(s.action == "POST" for s in without.steps)
    assert any(s.action == "POST_COMMENT" for s in without.steps)


# ---------------------------------------------------------------------------
# Task 1b: the composer trigger is scrolled to and actually clicked
# ---------------------------------------------------------------------------


def test_trigger_click_scrolls_feed_to_top():
    """A collapsed composer lives above the fold; without this the click misses."""
    engine = FakeEngine(answers={"return true": True})

    asyncio.run(sf.find_composer(engine, timeout=1.0))
    assert any("window.scrollTo(0, 0)" in s for s in engine.scripts), (
        "composer lookup never rewound the feed"
    )


def test_trigger_click_verifies_hittability():
    """elementFromPoint is what rejects a match hidden under an overlay."""
    engine = FakeEngine(answers={"return true": True})

    asyncio.run(sf.find_composer(engine, timeout=1.0))

    point_scripts = [s for s in engine.scripts if "elementFromPoint" in s]
    assert point_scripts, "no visibility/hit-test guard in the click resolver"


def test_trigger_click_dispatches_real_mouse_event():
    """React ignores el.click(); a native press is required."""
    engine = FakeEngine(answers={"return {x:": CLICK_POINT})

    assert asyncio.run(
        sf._click_matching(engine, "button", ("post",))
    ) is True
    methods = [m for m, _ in engine.commands]
    assert "Input.dispatchMouseEvent" in methods
    assert any(p.get("type") == "mousePressed" for _, p in engine.commands)
    pressed = [p for _, p in engine.commands if p.get("type") == "mousePressed"][0]
    assert (pressed["x"], pressed["y"]) == (CLICK_POINT["x"], CLICK_POINT["y"])


def test_trigger_click_reports_failure_when_nothing_visible():
    engine = FakeEngine(answers={})  # resolver finds no match -> None

    assert asyncio.run(sf._click_matching(engine, "button", ("post",))) is False
    assert engine.commands == [], "dispatched a click with no verified target"


# ---------------------------------------------------------------------------
# Task 1c: ESC_MODAL must not fire while a composer is assembling
# ---------------------------------------------------------------------------


def test_sentinel_holds_fire_while_composer_mounts():
    sentinel.note_composer_mounting(grace_sec=30.0)
    try:
        # The dialog is present but its textbox is not injected yet, so the
        # normal :has(textbox) guard cannot see the composer.
        engine = FakeEngine(answers={"!!document.querySelector": True})
        assert asyncio.run(sentinel.ModalSentinel.check_browser_modals(engine)) is False
    finally:
        sentinel.clear_composer_mounting()


def test_dismiss_is_suppressed_while_composer_mounts():
    sentinel.note_composer_mounting(grace_sec=30.0)
    try:
        engine = FakeEngine(answers={"return removed": 1})
        assert asyncio.run(sentinel.ModalSentinel.dismiss_modal(engine)) is False
    finally:
        sentinel.clear_composer_mounting()


def test_sentinel_resumes_after_the_grace_window():
    """A real popup still gets dismissed once mounting is over."""
    sentinel.clear_composer_mounting()
    engine = FakeEngine(answers={"!!document.querySelector": True})
    assert asyncio.run(sentinel.ModalSentinel.check_browser_modals(engine)) is True


def test_composer_mount_flag_clears_on_success():
    sentinel.note_composer_mounting(grace_sec=30.0)
    engine = FakeEngine(answers={"!!document.querySelector": True})

    # An editor is already present, so the mount is done on the first poll.
    assert asyncio.run(sf.find_composer(engine, timeout=1.0)) == sf.COMPOSER_SELECTOR
    assert sentinel.composer_is_mounting() is False


def test_bandit_never_picks_esc_modal_while_mounting():
    idx = ARMS.index("ESC_MODAL")
    bandit = ContextualBandit()
    # Drive every arm's weight high so the greedy argmax would otherwise choose
    # the excluded one; the mask has to win.
    bandit.weights[idx] = [10.0] * bandit.feature_dim

    # Force the greedy branch: the 0.15 epsilon roll explores randomly and
    # would make this assertion flaky for reasons that have nothing to do with
    # the mask under test.
    with patch("agent.bandit_supervisor.random.random", return_value=0.99):
        for _ in range(50):
            chosen = bandit.choose_arm([1.0] * 12, excluded=[idx])
            assert chosen != idx, "ESC_MODAL leaked through the mount mask"


def test_bandit_still_learns_esc_modal_normally():
    """The mask is situational, not a permanent disable."""
    idx = ARMS.index("ESC_MODAL")
    bandit = ContextualBandit()
    bandit.weights[idx] = [10.0] * bandit.feature_dim

    with patch("agent.bandit_supervisor.random.random", return_value=0.99):
        assert bandit.choose_arm([1.0] * 12) == idx


def test_bandit_choose_arm_tolerates_full_exclusion():
    bandit = ContextualBandit()
    with patch("agent.bandit_supervisor.random.random", return_value=0.99):
        assert bandit.choose_arm([0.0] * 12, excluded=list(range(5))) == 0


def test_external_repos_never_shadow_this_projects_modules():
    r"""Regression: skills.handlers used to sys.path.insert(0, ...).

    Both external repos contain a main.py, so prepending them made a later
    `import main` resolve to E:\Social_media_Automation\main.py. Anything
    imported after skills.handlers silently got the wrong module.
    """
    import skills.handlers  # noqa: F401  (imported for the side effect)

    project_root = str(Path(__file__).resolve().parents[1])
    for repo in (r"E:\Social_media_Automation", r"E:\Nexus-vedio_poster"):
        if repo in sys.path:
            assert sys.path.index(repo) > sys.path.index(project_root), (
                f"{repo} is ahead of the project root on sys.path"
            )

    import main as project_main

    assert Path(project_main.__file__).resolve().parent == Path(project_root)
    assert hasattr(project_main, "load_flows")


# ---------------------------------------------------------------------------
# Task 3: browser.port is honoured instead of decorative
# ---------------------------------------------------------------------------


def test_port_comes_from_control_file(monkeypatch, tmp_path):
    cfg = tmp_path / "nexus_control.json"
    cfg.write_text('{"browser": {"port": 9333}}', encoding="utf-8")
    monkeypatch.setattr(cdp_engine, "CONTROL_FILE", cfg)
    monkeypatch.setattr(cdp_engine, "CDP_PORT", 9222)

    assert cdp_engine.configured_port() == 9333


def test_bad_port_falls_back_to_default(monkeypatch, tmp_path):
    cfg = tmp_path / "nexus_control.json"
    cfg.write_text('{"browser": {"port": "not-a-port"}}', encoding="utf-8")
    monkeypatch.setattr(cdp_engine, "CONTROL_FILE", cfg)
    monkeypatch.setattr(cdp_engine, "CDP_PORT", 9222)

    assert cdp_engine.configured_port() == 9222


def test_missing_control_file_falls_back_to_default(monkeypatch, tmp_path):
    monkeypatch.setattr(cdp_engine, "CONTROL_FILE", tmp_path / "absent.json")
    monkeypatch.setattr(cdp_engine, "CDP_PORT", 9222)

    assert cdp_engine.configured_port() == 9222


def test_control_file_has_no_dead_sections():
    """Every remaining key must be one the live path actually reads."""
    import json

    cfg = json.loads(
        (Path(__file__).resolve().parents[1] / "nexus_control.json")
        .read_text(encoding="utf-8")
    )
    real = {k: v for k, v in cfg.items() if not k.startswith("_")}
    assert set(real) == {"social_settings", "browser", "runtime"}, (
        f"unexpected top-level sections: {sorted(set(real) - {'social_settings', 'browser', 'runtime'})}"
    )
    # These were read only by the unwired autopilot path.
    for orphan in ("active_modules", "mission", "fail_safe", "discord"):
        assert orphan not in real, f"{orphan} is dead config in the v09 path"
