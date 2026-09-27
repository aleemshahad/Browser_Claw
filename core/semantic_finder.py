"""Semantic browser intents shared by every platform flow."""

import asyncio
import json
import logging
from typing import Any, Optional

from core.sentinel import clear_composer_mounting, note_composer_mounting

logger = logging.getLogger("nexus.semantic_finder")

COMPOSER_SELECTOR = (
    "[role='textbox'][contenteditable='true'], [role='textbox'], "
    "div[contenteditable='true'], textarea"
)
COMMENT_SELECTOR = (
    "[role='textbox'][aria-label*='comment' i], "
    "div.comments-comment-box [role='textbox']"
)
TRIGGER_WORDS = ("mind", "post", "start", "share", "write")
PUBLISH_WORDS = ("post", "publish", "tweet", "share", "next")


def _visible_text_script(selector: str, words: tuple[str, ...]) -> str:
    return (
        "(() => { const words = " + json.dumps(words) + "; "
        "const nodes = Array.from(document.querySelectorAll(" + json.dumps(selector) + ")); "
        "for (const el of nodes) { const r = el.getBoundingClientRect(); "
        "const text = ((el.innerText || '') + ' ' + (el.getAttribute('aria-label') || '')).trim(); "
        "if (r.width > 1 && r.height > 1 && words.some(w => text.toLowerCase().includes(w))) "
        "return true; } return false; })()"
    )


async def _click_matching(cdp: Any, selector: str, words: tuple[str, ...],
                          scroll_top: bool = False) -> bool:
    """Click the smallest genuinely clickable semantic match.

    "Clickable" is verified, not assumed. Two checks gate every candidate:

      1. It must intersect the viewport. A long feed keeps off-screen
         duplicates of the same label, and a click at their coordinates lands
         on whatever happens to be scrolled there instead.
      2. `document.elementFromPoint` at its centre must resolve back to it (or
         an ancestor/descendant). This is what catches a match sitting under
         Facebook's sticky header or a leftover overlay: the box has a real
         size, so a width/height test alone waves it through and the click is
         silently swallowed.

    The event is dispatched as a REAL CDP mouse press, because React ignores
    the synthetic `el.click()` that a pure-JS trigger produces; the synthetic
    click is kept only as a fallback if the native dispatch is unavailable.

    `scroll_top` returns the feed to the top first, which is what puts the
    collapsed "Create a post" box on screen at all.
    """
    if scroll_top:
        try:
            await cdp.eval_js(
                "(() => { window.scrollTo(0, 0); "
                "const sc = document.scrollingElement; if (sc) sc.scrollTop = 0; "
                "return true; })()",
                timeout_sec=8.0,
            )
        except Exception as exc:
            logger.warning("Could not scroll the feed to the top: %s", exc)

    point_js = (
        "(() => { const words = " + json.dumps(list(words)) + "; "
        "const nodes = Array.from(document.querySelectorAll(" + json.dumps(selector) + ")); "
        "let best = null, area = Infinity; "
        "for (const el of nodes) { const r = el.getBoundingClientRect(); "
        "if (r.width < 2 || r.height < 2) continue; "
        "const text = ((el.innerText || '') + ' ' + (el.getAttribute('aria-label') || '') "
        "+ ' ' + (el.getAttribute('data-test-id') || '') "
        "+ ' ' + (el.getAttribute('data-tooltip') || '')).toLowerCase(); "
        "if (!words.some(w => text.includes(w))) continue; "
        "if (r.bottom < 0 || r.right < 0 || r.top > window.innerHeight "
        "|| r.left > window.innerWidth) continue; "
        "const x = r.left + r.width / 2, y = r.top + r.height / 2; "
        "const hit = document.elementFromPoint(x, y); "
        "if (!hit || !(hit === el || el.contains(hit) || hit.contains(el))) continue; "
        "if (r.width * r.height < area) { best = {el: el, x: x, y: y}; "
        "area = r.width * r.height; } } "
        "if (!best) return null; "
        "best.el.scrollIntoView({block: 'center', inline: 'center'}); "
        "const r = best.el.getBoundingClientRect(); "
        "return {x: r.left + r.width / 2, y: r.top + r.height / 2, "
        "label: ((best.el.innerText || best.el.getAttribute('aria-label') || '')"
        ".replace(/\\s+/g, ' ').trim().slice(0, 60))}; })()"
    )
    try:
        point = await cdp.eval_js(point_js, timeout_sec=8.0)
    except Exception as exc:
        logger.warning("Semantic click lookup failed: %s", exc)
        return False
    if not isinstance(point, dict) or "x" not in point:
        logger.info("No visible, hittable match for %s in %s", words, selector)
        return False

    x, y = point["x"], point["y"]
    label = point.get("label") or selector
    try:
        for method, params in [
            ("Input.dispatchMouseEvent",
             {"type": "mouseMoved", "x": x, "y": y}),
            ("Input.dispatchMouseEvent",
             {"type": "mousePressed", "x": x, "y": y,
              "button": "left", "clickCount": 1}),
            ("Input.dispatchMouseEvent",
             {"type": "mouseReleased", "x": x, "y": y,
              "button": "left", "clickCount": 1}),
        ]:
            await cdp.session._send_cmd(method, params)
        logger.info("Clicked visible match %r at (%d, %d)", label, int(x), int(y))
        return True
    except Exception as exc:
        logger.warning("Native mouse click on %r failed (%s); using JS click",
                       label, exc)
        return bool(await cdp.eval_js(
            "(() => { const el = document.elementFromPoint("
            + json.dumps(x) + ", " + json.dumps(y) + "); "
            "if (!el) return false; el.click(); return true; })()",
            timeout_sec=8.0,
        ))


async def find_composer(cdp: Any, timeout: float = 10.0) -> Optional[str]:
    """Resolve an active editor, opening a semantic compose trigger if needed."""
    deadline = asyncio.get_running_loop().time() + timeout
    first = True
    while asyncio.get_running_loop().time() < deadline:
        if await cdp.eval_js(
            "!!document.querySelector(" + json.dumps(COMPOSER_SELECTOR) + ")",
            timeout_sec=5.0,
        ):
            # A real editor is present, so the mount is done and the Sentinel can
            # go back to protecting it instead of tolerating it.
            clear_composer_mounting()
            return COMPOSER_SELECTOR
        # Only the first attempt rewinds the feed: a collapsed composer lives at
        # the top, and scrolling back up on every retry would undo the progress
        # the click itself made.
        clicked = await _click_matching(
            cdp, "[role='button'], button, a, div", TRIGGER_WORDS,
            scroll_top=first,
        )
        first = False
        if clicked:
            # Signal to the Sentinel that a composer is mounting, so it holds
            # off on ESC_MODAL for the window in which the dialog exists but
            # its textbox has not been injected yet.
            note_composer_mounting()
        await asyncio.sleep(0.7)
    return None


async def find_publish_button(cdp: Any, timeout: float = 10.0) -> bool:
    """Click a semantic publish action, resolving LinkedIn's Next transition."""
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        has_next = await cdp.eval_js(
            _visible_text_script("[role='button'], button", ("next",)), timeout_sec=5.0
        )
        if has_next:
            if await _click_matching(cdp, "[role='button'], button", ("next",)):
                await asyncio.sleep(1.5)
                continue
        if await cdp.eval_js(
            _visible_text_script("[role='button'], button", ("post", "publish", "tweet", "share")),
            timeout_sec=5.0,
        ):
            return await _click_matching(
                cdp, "[role='button'], button", ("post", "publish", "tweet", "share")
            )
        await asyncio.sleep(0.5)
    logger.warning("No semantic publish button resolved")
    return False


async def find_comment_box(cdp: Any, timeout: float = 10.0) -> Optional[str]:
    """Resolve the latest post's active comment editor."""
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if await cdp.eval_js(
            "!!document.querySelector(" + json.dumps(COMMENT_SELECTOR) + ")",
            timeout_sec=5.0,
        ):
            return COMMENT_SELECTOR
        await _click_matching(cdp, "[role='button'], button, a, div", ("reply", "comment"))
        await asyncio.sleep(0.7)
    return None


async def find_post_permalink(cdp: Any, post_text: str,
                              timeout: float = 10.0) -> str:
    """Find a link inside the latest visible post containing the drafted text."""
    expected = " ".join(str(post_text or "").split())
    script = (
        "(() => { const expected = " + json.dumps(expected) + "; "
        "const links = Array.from(document.querySelectorAll('a[href]')); "
        "for (let i = links.length - 1; i >= 0; i--) { let node = links[i]; "
        "for (let depth = 0; node && depth < 7; depth++, node = node.parentElement) { "
        "if ((node.innerText || '').replace(/\\s+/g, ' ').includes(expected)) "
        "return links[i].href || ''; } } return ''; })()"
    )
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        value = await cdp.eval_js(script, timeout_sec=8.0)
        if isinstance(value, str) and value.startswith("http"):
            return value
        await asyncio.sleep(0.7)
    return ""
