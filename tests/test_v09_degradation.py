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

    async def capture_bbox_screenshot(self, path, selector="", condition="",
                                      args=None, **kw):
        """Record the request; tests that care about the bytes patch this."""
        self.commands.append(("Page.captureScreenshot",
                              {"path": path, "selector": selector,
                               "condition": condition}))
        return None

    async def bring_to_front(self):
        return True

    async def wait_until(self, condition, timeout_sec=0.0, args=None,
                         poll_interval_ms=250):
        """State-driven wait, mirrored from the real engine.

        The double drives the real condition probe so a composer test asserts on
        the same predicate the browser runs, rather than on a hand-written stub
        that could drift from production behaviour.
        """
        from core.conditions import resolve as resolve_condition

        cond = resolve_condition(condition)
        script = cond.probe_js(args)
        value = await self.eval_js(script, timeout_sec=5.0)
        return {
            "condition": condition,
            "satisfied": bool(value),
            "timed_out": not bool(value),
            "polls": 1,
            "elapsed_ms": 0.0,
        }

    async def close(self):
        return True


# A resolved click target as _click_matching expects to receive.
CLICK_POINT = {"x": 400.0, "y": 300.0, "label": "Create a post"}


def _png_bytes(width, height, flat):
    """Build a real RGB PNG, either a uniform fill or one with actual detail.

    Written with struct/zlib rather than Pillow so these tests do not depend on
    a package that is absent from requirements.txt, and so the "flat capture"
    fixture is provably the same kind of file that caused the live failure: a
    well-formed PNG whose pixels carry no information.
    """
    import struct
    import zlib

    rows = []
    for y in range(height):
        if flat:
            rows.append(b"\x00" + bytes((250, 249, 249)) * width)
        else:
            # A deterministic gradient/pattern: compresses poorly, so it clears
            # both the byte floor and the entropy floor.
            row = bytearray(b"\x00")
            for x in range(width):
                row += bytes(((x * 7 + y * 3) % 256,
                              (x * 13) % 256,
                              (y * 11 + x) % 256))
            rows.append(bytes(row))

    def chunk(tag, payload):
        body = tag + payload
        return (struct.pack(">I", len(payload)) + body
                + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(rows), 6))
            + chunk(b"IEND", b""))


async def _no_sleep(_seconds):
    """Drop-in for asyncio.sleep so tests do not wait on compositor settle."""
    return None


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


def test_banner_is_capped_and_never_blocks_but_the_cap_outlasts_a_render():
    """Artwork is optional, so the render wait stays hard-capped.

    The cap exists so one slow image request cannot hold every platform behind
    it for three minutes. What it must NOT do is expire before Gemini has
    finished drawing, because that orphans a finished image: a live run gave up
    at 20s, degraded to the default banner, and the generated picture then sat
    on screen undownloaded while the next cycle pasted a second prompt over it.

    So the ceiling is asserted from both sides — still bounded, and longer than
    a generation Gemini actually completes.
    """
    assert gs.BANNER_FETCH_BUDGET_SEC == 25.0
    # Bounded: a hard ceiling, nowhere near the old 180s stall.
    assert 0 < gs.BANNER_RENDER_CEILING_SEC <= 90.0
    # Long enough that a normal generation is not thrown away. The observed
    # failure was a picture that arrived after 20s.
    assert gs.BANNER_RENDER_CEILING_SEC >= 45.0

    import inspect

    sig = inspect.signature(gs._download_banner_image)
    assert sig.parameters["timeout_sec"].default == gs.BANNER_RENDER_CEILING_SEC
    assert sig.parameters["fetch_budget_sec"].default == 25.0


def test_a_flat_capture_can_never_be_published_as_the_banner():
    """A valid PNG of nothing but page background must be rejected.

    Observed live: clipping the generated image returned a well-formed 1798-byte
    PNG that was 100% the single colour (250, 249, 249), and the old code
    accepted it and wrote it to data/current_cycle_banner.png. Existence and
    size checks cannot see that, so the pixels have to be inspected.
    """
    flat = _png_bytes(724, 411, flat=True)
    assert flat.startswith(b"\x89PNG"), "fixture must be a real PNG"
    assert len(flat) < gs.MIN_BANNER_BYTES, "a flat fill compresses to almost nothing"
    assert gs._looks_like_real_image(flat, {"w": 724, "h": 411}) is False

    # The good default banner in the repo is real artwork and must pass.
    default = Path("data/default_banner.png")
    if default.is_file():
        from PIL import Image

        with Image.open(default) as im:
            w, h = im.size
        assert gs._looks_like_real_image(default.read_bytes(), {"w": w, "h": h}) is True

    # A non-image and a truncated file are both refused.
    assert gs._looks_like_real_image(b"not an image at all", {}) is False
    assert gs._looks_like_real_image(flat[:64], {"w": 724, "h": 411}) is False


def test_a_banner_already_on_screen_is_harvested_instead_of_reprompting():
    """A render that landed late must be collected, not covered by a new prompt."""
    import base64
    import json

    png_bytes = _png_bytes(96, 54, flat=False)
    engine = FakeEngine(answers={
        # The probe sees a finished, decoded generated image with a blob: src.
        "cands[cands.length - 1]": json.dumps({
            "url": "blob:https://gemini.google.com/late", "w": 96, "h": 54,
            "x": 0, "y": 0, "rw": 96, "rh": 54,
        }),
        # The blob read returns real bytes, so no screenshot is needed at all.
        # __URL__ itself is substituted away before the script is sent, so the
        # needle has to come from the surrounding fetch code.
        "const step = 0x8000": base64.b64encode(png_bytes).decode(),
    })

    result = asyncio.run(gs._harvest_existing_banner(engine))
    assert result is not None, "an image already on screen must not be ignored"
    data, meta = result
    assert data == png_bytes
    assert meta["source"] == "preflight-harvest-blob"
    assert not any("Page.captureScreenshot" in c[0] for c in engine.commands), (
        "reading the blob is the preferred path and needs no compositor"
    )


def test_harvest_returns_nothing_when_no_image_is_on_screen():
    """No image means no shortcut: the caller must fall through to a prompt."""
    engine = FakeEngine(answers={"cands[cands.length - 1]": ""})
    assert asyncio.run(gs._harvest_existing_banner(engine)) is None


def test_a_blank_clip_is_not_returned_as_a_harvested_banner(tmp_path, monkeypatch):
    """Even via the clip fallback, a flat capture yields no banner."""
    import json

    flat = _png_bytes(96, 54, flat=True)
    clip = tmp_path / "flat.png"
    clip.write_bytes(flat)

    engine = FakeEngine(answers={
        # Probe finds the image, but the blob read comes back empty, so the
        # clip fallback is what would be used.
        "cands[cands.length - 1]": json.dumps({
            "url": "blob:https://gemini.google.com/gone", "w": 96, "h": 54,
            "x": 0, "y": 0, "rw": 96, "rh": 54,
        }),
        "const step = 0x8000": "",
    })

    async def fake_capture(path, selector="", condition="", args=None, **kw):
        return str(clip)

    monkeypatch.setattr(gs.asyncio, "sleep", _no_sleep)
    monkeypatch.setattr(engine, "capture_bbox_screenshot", fake_capture,
                        raising=False)

    assert asyncio.run(gs._harvest_existing_banner(engine)) is None, (
        "a flat grey rectangle must never become the cycle banner"
    )


def test_harvest_probe_ignores_logos_and_avatars():
    """The same Gemini tab carries a 22px logo and a 28px account avatar.

    Neither is artwork, so the probe must key on the marks that actually
    distinguish a generated picture (a blob: src, or alt text naming the
    generation) rather than on size alone.
    """
    script = gs._HARVEST_EXISTING_JS
    assert "blob:" in script, "a blob: src is the strong generated-image signal"
    assert "/generat/i.test(alt)" in script, "alt text names the generation"
    assert "MIN_NAT = 256" in script, "must require a decoded, large bitmap"
    assert "cands.length - 1" in script, "the newest image is the one to keep"


def test_main_logs_the_text_only_fallback_line():
    """The operator must see exactly why a cycle lost its image."""
    import main

    source = Path(main.__file__).read_text(encoding="utf-8")
    assert "Banner skipped or timed out" in source
    assert "Falling back to text-only mission" in source


def test_main_has_no_banner_abort():
    """The cycle must never refuse to publish over a missing image."""
    import main

    source = Path(main.__file__).read_text(encoding="utf-8")
    assert "no cycle banner; no platforms will be published" not in source
    assert "cycle banner generation failed" not in source


def _flow_with_absent_artwork(monkeypatch):
    """Point the flow's declared artwork at a path that cannot exist.

    The registry names a real relative file (`data/today_banner.png`), which a
    live cycle writes on its way past. Whether that file is present therefore
    depends on what the operator last ran, and a test asserting "no artwork
    available" would flip to failing purely because a real run happened to leave
    output behind. These tests are about the no-artwork path, so they get a flow
    that genuinely has no artwork.
    """
    import copy

    import main

    # Captured before patching: looking it up on the module afterwards would
    # find this replacement and recurse.
    original = main.flow_for

    def fake_flow(platform):
        spec = copy.deepcopy(original(platform))
        for step in spec.get("steps", []):
            if str(step.get("action", "")).upper() in ("ATTACH_MEDIA",
                                                       "ATTACH_BANNER"):
                step["file"] = "data/__no_such_banner__.png"
        return spec

    monkeypatch.setattr(main, "flow_for", fake_flow)


def test_live_contract_without_banner_is_text_only(monkeypatch):
    """An empty banner_path must yield a valid, shorter contract."""
    import main

    _flow_with_absent_artwork(monkeypatch)

    # A real file, because the attach path is existence-checked: handing CDP a
    # path that does not exist used to fail deep inside the file-input call
    # with an error that said nothing about a bad filename.
    banner = main.BASE / "data" / "default_banner.png"
    assert banner.is_file(), "the tracked default banner must exist"

    with_image = main.build_contract(
        "hello world", False, "facebook", "", str(banner),
    )
    without = main.build_contract("hello world", False, "facebook", "", "")

    assert any(s.action == "ATTACH_BANNER" for s in with_image.steps)
    assert not any(s.action == "ATTACH_BANNER" for s in without.steps)
    # The rest of the mission is untouched: this degrades, it does not shrink.
    assert any(s.action == "POST" for s in without.steps)
    assert any(s.action == "POST_COMMENT" for s in without.steps)


def test_contract_refuses_to_attach_a_banner_that_does_not_exist(monkeypatch):
    """A phantom path must never reach the file-input call."""
    import main

    _flow_with_absent_artwork(monkeypatch)

    contract = main.build_contract(
        "hello world", False, "facebook", "", "C:/definitely/not/here.png",
    )
    assert not any(s.action == "ATTACH_BANNER" for s in contract.steps)
    # Degrading to text-only must not drop the platform.
    assert any(s.action == "POST" for s in contract.steps)


class _AttachCDP:
    """Answers the two questions _attach_banner asks, and nothing else."""

    def __init__(self, preview_appears: bool):
        self.preview_appears = preview_appears
        self.assigned: list = []

    async def wait_for_selector(self, selector, timeout_sec=None):
        return True

    async def set_file_input_files(self, selector, paths):
        self.assigned.append((selector, paths))
        return True

    async def eval_js(self, script, timeout_sec=None, **kw):
        return self.preview_appears


def _supervisor_for(cdp):
    from agent.bandit_supervisor import BanditSupervisor

    sup = BanditSupervisor.__new__(BanditSupervisor)
    sup.cdp = cdp
    return sup


def test_attach_reports_failure_when_the_image_never_renders():
    """Assigning a file is not proof that a picture appeared.

    Facebook re-renders its composer asynchronously, so CDP can accept a valid
    file for the hidden input and still produce no thumbnail. Reporting success
    there published a real post with no artwork and scored it as a pass.
    """
    import asyncio

    from agent.bandit_supervisor import BanditSupervisor

    cdp = _AttachCDP(preview_appears=False)
    sup = _supervisor_for(cdp)
    # Bound the wait: the real implementation polls until a deadline.
    ok = asyncio.run(
        BanditSupervisor._confirm_media_attached(sup, "facebook", timeout=0.3)
    )
    assert ok is False, "must not claim an image was attached when none rendered"


def test_attach_succeeds_once_a_preview_renders():
    """The normal path still passes, so the guard does not block every upload."""
    import asyncio

    from agent.bandit_supervisor import BanditSupervisor

    cdp = _AttachCDP(preview_appears=True)
    sup = _supervisor_for(cdp)
    ok = asyncio.run(
        BanditSupervisor._confirm_media_attached(sup, "facebook", timeout=2.0)
    )
    assert ok is True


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
    # The needle matches ComposerReady's real probe. `find_composer` no longer
    # asks "is a textbox anywhere in the DOM" — it asks the state condition,
    # which additionally requires a visible, hittable, writable box. `plaintext-only`
    # is unique to that probe, so this answer cannot leak into the click lookup
    # and make the test pass for the wrong reason.
    engine = FakeEngine(answers={"plaintext-only": True})

    # An editor is already present, so the mount is done on the first probe.
    assert asyncio.run(sf.find_composer(engine, timeout=1.0)) == sf.COMPOSER_SELECTOR
    assert sentinel.composer_is_mounting() is False


def test_composer_wait_uses_the_state_condition_not_a_dom_presence_check():
    """The wait must run the real COMPOSER_READY probe, not a bare existence test."""
    engine = FakeEngine(answers={"plaintext-only": True})
    asyncio.run(sf.find_composer(engine, timeout=1.0))
    joined = "\n".join(engine.scripts)
    assert "plaintext-only" in joined, "the condition probe was never evaluated"
    assert "elementFromPoint" in joined, (
        "COMPOSER_READY must verify the composer is actually hittable"
    )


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
    for repo in (r"E:\Social_media_Automation", r"E:\BrowserClaw-vedio_poster"):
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
    cfg = tmp_path / "browserclaw_control.json"
    cfg.write_text('{"browser": {"port": 9333}}', encoding="utf-8")
    monkeypatch.setattr(cdp_engine, "CONTROL_FILE", cfg)
    monkeypatch.setattr(cdp_engine, "CDP_PORT", 9222)

    assert cdp_engine.configured_port() == 9333


def test_bad_port_falls_back_to_default(monkeypatch, tmp_path):
    cfg = tmp_path / "browserclaw_control.json"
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
        (Path(__file__).resolve().parents[1] / "browserclaw_control.json")
        .read_text(encoding="utf-8-sig")
    )
    real = {k: v for k, v in cfg.items() if not k.startswith("_")}
    # `policy` joined this list when core/policy.py was wired into
    # BanditSupervisor. It is read on the live path, unlike the orphans below.
    assert set(real) == {"social_settings", "browser", "runtime", "policy"}, (
        f"unexpected top-level sections: {sorted(set(real) - {'social_settings', 'browser', 'runtime', 'policy'})}"
    )
    # These were read only by the unwired autopilot path.
    for orphan in ("active_modules", "mission", "fail_safe", "discord"):
        assert orphan not in real, f"{orphan} is dead config in the v09 path"

    # A section being allowed is not the same as being read. Pin that `policy` is
    # genuinely consumed by the live path, so this allowlist cannot rot into
    # permitting a section nothing looks at.
    from core.policy import policy_from_control

    policy = policy_from_control(cfg)
    assert policy.role == cfg["policy"]["role"]
    assert policy.max_consequential_per_run == cfg["policy"]["max_consequential_per_run"]
    assert list(policy.require_approval_for) == cfg["policy"]["require_approval_for"]
