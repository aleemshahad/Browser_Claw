"""Real-browser verification of the DOM layer, against local fixtures.

What this file is and is not:

  * It drives the production stack -- ``CDPEngine``, ``semantic_finder``,
    ``BanditSupervisor`` -- through a real Chrome on 127.0.0.1:9222. No mocks
    below the DOM.
  * It does not touch facebook.com, x.com, linkedin.com or any live account.
    The "platforms" are the local HTML fixtures, which reproduce the exact DOM
    shapes that caused the real bugs: X's Schedule/Post footer, Facebook's
    hidden file input with an async preview, LinkedIn's Next-then-Post
    transition.

That split is deliberate. The bugs these tests guard against were all
invisible to the mock-based suite: the mocks cannot miss-click a button,
cannot drop an image, cannot hide a preview. A real engine against a real DOM
can, and so can catch them.

Run them when Chrome is up:
    python -m pytest tests/test_dom_integration.py -v
"""

import asyncio
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from browser.cdp_engine import CDPEngine
from core import semantic_finder
from dom_fixture import (
    FixtureServer,
    attach_banner_supervisor,
    close_fixture,
    connect_fixture,
    open_fixture_tab,
    requires_chrome,
)


@pytest.fixture()
def server():
    s = FixtureServer()
    s.start()
    try:
        yield s
    finally:
        s.stop()


# ---------------------------------------------------------------------------
# Async helpers. The production CDP stack is fully async; the test bodies are
# sync because pytest does not require pytest-asyncio here. Each scenario is
# driven with asyncio.run, which is exactly what main.py does.
# ---------------------------------------------------------------------------

async def type_into(engine: CDPEngine, selector: str, text: str) -> None:
    assert await engine.type_text(selector, text, 20), \
        f"could not type into {selector}"


async def js(engine: CDPEngine, expr: str):
    return await engine.eval_js(expr, timeout_sec=5.0)


async def post_mounted(engine: CDPEngine) -> bool:
    return bool(await js(engine, "!!document.querySelector('article[data-post]')"))


async def read_clicks(engine: CDPEngine):
    return json.loads(await js(engine, "JSON.stringify(window.__clicks)"))


# ---------------------------------------------------------------------------
# X: the click has to land on Post, not on Schedule post
# ---------------------------------------------------------------------------

@requires_chrome
def test_x_publish_clicks_post_not_schedule_post(server):
    """The user's real bug: X's footer offers both controls and the smaller
    'Schedule post' one used to win the semantic ranking."""
    opened = open_fixture_tab(server, "x_composer.html")

    async def scenario():
        engine = await connect_fixture(opened)
        caption = "Fixture caption for the X composer"
        await type_into(engine, "#text", caption)

        assert await semantic_finder.find_publish_button(engine, timeout=10.0)

        clicks = await read_clicks(engine)
        assert "post" in clicks, f"clicked {clicks} instead of Post"
        assert "schedule" not in clicks, (
            f"clicked Schedule instead of Post: {clicks}"
        )
        assert await post_mounted(engine), "the post was not mounted in the feed"

        mounted = await js(
            engine,
            "document.querySelector('article[data-post]').textContent")
        assert mounted == caption, f"wrong text mounted: {mounted!r}"
        scheduled = await js(
            engine, "document.getElementById('scheduled').textContent")
        assert scheduled == "0"

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(close_fixture(opened))


@requires_chrome
def test_x_only_schedule_available_publishes_nothing(server):
    """The flip side of the fix: excluding 'schedule' must not make the finder
    fall through to the next matching button. Nothing, not a misclick."""
    opened = open_fixture_tab(server, "x_composer.html?schedule-only=1")

    async def scenario():
        engine = await connect_fixture(opened)
        await type_into(engine, "#text", "This must never publish")

        assert not await semantic_finder.find_publish_button(engine, timeout=4.0)
        assert not await post_mounted(engine)

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(close_fixture(opened))


# ---------------------------------------------------------------------------
# Facebook: an attach is done when a preview renders, not when CDP accepts
# ---------------------------------------------------------------------------

@requires_chrome
def test_facebook_banner_attach_verifies_the_preview(server):
    opened = open_fixture_tab(server, "facebook_composer.html")
    image = REPO_ROOT / "data" / "default_banner.png"
    assert image.is_file(), "the tracked default banner must exist"

    async def scenario():
        engine = await connect_fixture(opened)
        await type_into(engine, "#text", "Fixture post with artwork")

        sup = attach_banner_supervisor(engine)
        assert await sup._attach_banner("facebook", str(image), timeout=10.0)

        previews = await js(engine,
                            "document.querySelectorAll("
                            "[data-testid='swipeable-area-media-viewer'] img"
                            ").length")
        assert previews == 1, f"expected exactly one preview, saw {previews}"

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(close_fixture(opened))


@requires_chrome
def test_facebook_broken_preview_is_not_reported_as_attached(server):
    """The false-pass this fix removes: the file reaches the input, the page
    renders nothing, and the old code reported the attach as done.

    Asserting ``_attach_banner`` returns False here is the whole test. It
    cannot be weakened into 'the image was at least assigned', because that is
    precisely what the old code did, and it is precisely what was wrong.
    """
    opened = open_fixture_tab(server, "facebook_composer.html?broken=1")
    image = REPO_ROOT / "data" / "default_banner.png"

    async def scenario():
        engine = await connect_fixture(opened)
        await type_into(engine, "#text", "Fixture post that must not pass without art")

        sup = attach_banner_supervisor(engine)
        assert not await sup._attach_banner("facebook", str(image), timeout=4.0)

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(close_fixture(opened))


# ---------------------------------------------------------------------------
# LinkedIn: the Next -> Post transition
# ---------------------------------------------------------------------------

@requires_chrome
def test_linkedin_next_then_post_publishes(server):
    """LinkedIn's composer only reveals the publish control after the Next
    step. A finder that waits for 'Post' without pressing 'Next' times out."""
    opened = open_fixture_tab(server, "linkedin_composer.html")

    async def scenario():
        engine = await connect_fixture(opened)
        caption = "Fixture caption for the LinkedIn composer"
        await type_into(engine, "#text", caption)

        assert await semantic_finder.find_publish_button(engine, timeout=12.0)
        assert await post_mounted(engine)

        mounted = await js(
            engine,
            "document.querySelector('article[data-post]').textContent")
        assert mounted == caption

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(close_fixture(opened))
