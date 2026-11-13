"""Semantic browser intents shared by every platform flow."""

import asyncio
import json
import logging
from typing import Any, Optional

from core.sentinel import clear_composer_mounting, note_composer_mounting

logger = logging.getLogger("BrowserClaw.semantic_finder")

COMPOSER_SELECTOR = (
    "[role='textbox'][contenteditable='true'], [role='textbox'], "
    "div[contenteditable='true'], textarea"
)
COMMENT_SELECTOR = (
    "[role='textbox'][aria-label*='comment' i], "
    "div.comments-comment-box [role='textbox']"
)
TRIGGER_WORDS = ("mind", "create a post", "start a post", "post", "share", "write")
PUBLISH_WORDS = ("post", "publish", "tweet", "share", "next")

# Labels that describe an action ON an existing post rather than an action that
# CREATES one. On a Facebook feed every post carries a small overflow button
# labelled "Actions for this post by <name>". It matches the bare word "post",
# and because it is ~32px it also wins any "smallest match wins" tiebreak, so a
# composer search that does not exclude it clicks the same overflow menu on
# every retry and never opens a composer. These are matched as substrings of the
# candidate's own label, which keeps the exclusion semantic rather than tied to
# a selector.
TRIGGER_DISQUALIFIERS = (
    "actions for this post",
    "actions for",
    "report post",
    "hide post",
    "unfollow",
    "turn off notifications",
    "more options",
    "copy link",
    "embed",
    "save post",
    "delete post",
)

# The same reasoning applies to the publish click, and more sharply: Facebook's
# overflow button is a `div[role='button']` whose label also contains "post", so
# an unqualified search for a publish action can open a menu on an older post
# instead of submitting the draft.
#
# "schedule" is here for X, and it fails in exactly the way the overflow button
# does. X's composer offers both "Post" and "Schedule post". Matching is a
# substring test, so "Schedule post" contains "post" and is a legal match; being
# a small secondary control it then wins the area tiebreak against the real Post
# button, and the draft is silently queued for later instead of published. The
# label alone cannot separate them, so the intent has to be excluded by name.
PUBLISH_DISQUALIFIERS = TRIGGER_DISQUALIFIERS + (
    "cancel",
    "discard",
    "schedule",
)


def _visible_text_script(selector: str, words: tuple[str, ...]) -> str:
    return (
        "(() => { const words = " + json.dumps(words) + "; "
        "const nodes = Array.from(document.querySelectorAll(" + json.dumps(selector) + ")); "
        "for (const el of nodes) { const r = el.getBoundingClientRect(); "
        "const text = ((el.innerText || '') + ' ' + (el.getAttribute('aria-label') || '')).trim(); "
        "if (r.width > 1 && r.height > 1 && words.some(w => text.toLowerCase().includes(w))) "
        "return true; } return false; })()"
    )


def _match_script(selector: str, words: tuple[str, ...],
                  disqualifiers: tuple[str, ...] = ()) -> str:
    """Build the browser-side candidate search.

    Kept as a module-level function so the exact JavaScript that ships can be
    syntax-checked and executed in a test harness. Ranking is resolved here:
    the first word in `words` that a label contains decides the winner, and only
    labels tying on that rank are separated by area.
    """
    return (
        "(() => { const words = " + json.dumps(list(words)) + "; "
        "const banned = " + json.dumps(list(disqualifiers)) + "; "
        "const nodes = Array.from(document.querySelectorAll(" + json.dumps(selector) + ")); "
        "let best = null, bestRank = Infinity, bestArea = Infinity; "
        "for (const el of nodes) { const r = el.getBoundingClientRect(); "
        "if (r.width < 2 || r.height < 2) continue; "
        "const text = ((el.innerText || '') + ' ' + (el.getAttribute('aria-label') || '') "
        "+ ' ' + (el.getAttribute('data-test-id') || '') "
        "+ ' ' + (el.getAttribute('data-tooltip') || '')).toLowerCase(); "
        "if (banned.length && banned.some(b => text.includes(b))) continue; "
        "let rank = -1; "
        "for (let i = 0; i < words.length; i++) { "
        "  if (text.includes(words[i])) { rank = i; break; } } "
        "if (rank < 0) continue; "
        "if (r.bottom < 0 || r.right < 0 || r.top > window.innerHeight "
        "|| r.left > window.innerWidth) continue; "
        "const x = r.left + r.width / 2, y = r.top + r.height / 2; "
        "const hit = document.elementFromPoint(x, y); "
        "if (!hit || !(hit === el || el.contains(hit) || hit.contains(el))) continue; "
        "const area = r.width * r.height; "
        "if (rank < bestRank || (rank === bestRank && area < bestArea)) { "
        "  best = {el: el, x: x, y: y, rank: rank}; "
        "  bestRank = rank; bestArea = area; } } "
        "if (!best) return null; "
        "best.el.scrollIntoView({block: 'center', inline: 'center'}); "
        "const r = best.el.getBoundingClientRect(); "
        "return {x: r.left + r.width / 2, y: r.top + r.height / 2, "
        "label: ((best.el.innerText || best.el.getAttribute('aria-label') || '')"
        ".replace(/\\s+/g, ' ').trim().slice(0, 60))}; })()"
    )


async def _click_matching(cdp: Any, selector: str, words: tuple[str, ...],
                          scroll_top: bool = False,
                          disqualifiers: tuple[str, ...] = ()) -> bool:
    """Click the best genuine semantic match for `words`.

    "Best" is resolved in three gates, in this order, because each one alone
    picks the wrong element on a real feed:

      1. A candidate must intersect the viewport. A long feed keeps off-screen
         duplicates of the same label, and a click at their coordinates lands
         on whatever happens to be scrolled there instead.
      2. `document.elementFromPoint` at its centre must resolve back to it (or
         an ancestor/descendant). This catches a match sitting under Facebook's
         sticky header or a leftover overlay: the box has a real size, so a
         width/height test alone waves it through and the click is silently
         swallowed.
      3. Its label must not match `disqualifiers`. Without this, "Actions for
         this post by X" is a legal match for the word "post" and, being the
         smallest thing on screen, it wins every retry and the composer is never
         opened.

    Candidates are then ranked by how specific the matching word is, and only
    then by area. Word order is therefore meaningful: "mind" (a composer-only
    phrase) is tried before the generic "post", so Facebook's "What's on your
    mind, <name>?" box beats the "Create a post" button beats nothing.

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

    point_js = _match_script(selector, words, disqualifiers)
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
    """Resolve an active editor, opening a semantic compose trigger if needed.

    The click is still semantic (smallest genuinely clickable text match), but
    the *waiting* is delegated to the `COMPOSER_READY` condition rather than a
    local sleep loop. That matters because the condition knows the difference
    between "present in the DOM" and "visible and hittable", which is the
    difference between Facebook's hidden duplicate composers and a real one.
    """
    deadline = asyncio.get_running_loop().time() + timeout
    first = True
    while asyncio.get_running_loop().time() < deadline:
        # Only the first attempt rewinds the feed: a collapsed composer lives at
        # the top, and scrolling back up on every retry would undo the progress
        # the click itself made.
        clicked = await _click_matching(
            cdp, "[role='button'], button, a, div", TRIGGER_WORDS,
            scroll_top=first,
            disqualifiers=TRIGGER_DISQUALIFIERS,
        )
        first = False
        if clicked:
            # Signal to the Sentinel that a composer is mounting, so it holds
            # off on ESC_MODAL for the window in which the dialog exists but
            # its textbox has not been injected yet.
            note_composer_mounting()

        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            break
        wait = await cdp.wait_until(
            "COMPOSER_READY",
            # Small slices keep the click→check→click loop responsive without
            # ever committing to a single guess about how long mounting takes.
            timeout_sec=min(2.0, remaining),
        )
        if wait.get("satisfied"):
            # A real editor is present, so the mount is done and the Sentinel can
            # go back to protecting it instead of tolerating it.
            clear_composer_mounting()
            return COMPOSER_SELECTOR
    return None


async def find_publish_button(cdp: Any, timeout: float = 10.0) -> bool:
    """Click a semantic publish action, resolving LinkedIn's Next transition.

    LinkedIn splits publishing across two screens: `Next` reveals the sharing
    dialog, and only then does `Post` exist. The old code clicked `Next` and slept
    1.5s before looking again, which is a guess that is too slow on a warm click
    and too fast on a cold one. Instead the click is followed by a state poll, so
    the loop continues the moment the second screen is actually up.
    """
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        has_next = await cdp.eval_js(
            _visible_text_script("[role='button'], button", ("next",)), timeout_sec=5.0
        )
        if has_next:
            if await _click_matching(cdp, "[role='button'], button", ("next",)):
                await _wait_publish_button(cdp, deadline)
                continue
        if await cdp.eval_js(
            _visible_text_script("[role='button'], button", ("post", "publish", "tweet", "share")),
            timeout_sec=5.0,
        ):
            return await _click_matching(
                cdp, "[role='button'], button", ("post", "publish", "tweet", "share"),
                disqualifiers=PUBLISH_DISQUALIFIERS,
            )
        await _wait_publish_button(cdp, deadline)
    logger.warning("No semantic publish button resolved")
    return False


async def _wait_publish_button(cdp: Any, deadline: float) -> None:
    """Poll for the publish control in 250ms slices until `deadline`.

    Slicing rather than passing the whole remaining budget keeps the outer
    loop's click attempts interleaved with the checks, which is what allows a
    `Next` → `Post` transition to be handled without a fixed pause.
    """
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0:
        return
    await cdp.eval_js(
        _visible_text_script("[role='button'], button",
                             ("post", "publish", "tweet", "share", "next")),
        timeout_sec=5.0,
    )
    await asyncio.sleep(0.25)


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
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            break
        await cdp.wait_until("COMPOSER_READY", timeout_sec=min(2.0, remaining))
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
        # The feed re-renders asynchronously after a publish, so the permalink
        # appears some indeterminate time later. Poll in the shared 250ms cadence
        # until the outer deadline instead of assuming a fixed settling time.
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            break
        await asyncio.sleep(0.25)
    return ""
