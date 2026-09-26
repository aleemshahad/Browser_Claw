"""Semantic browser intents shared by every platform flow."""

import asyncio
import json
import logging
from typing import Any, Optional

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


async def _click_matching(cdp: Any, selector: str, words: tuple[str, ...]) -> bool:
    """Click the smallest visible semantic match using the existing CDP mouse path."""
    script = (
        "(() => { const words = " + json.dumps(words) + "; "
        "const nodes = Array.from(document.querySelectorAll(" + json.dumps(selector) + ")); "
        "let best = null, area = Infinity; for (const el of nodes) { const r = el.getBoundingClientRect(); "
        "const text = ((el.innerText || '') + ' ' + (el.getAttribute('aria-label') || '')).toLowerCase(); "
        "if (r.width < 2 || r.height < 2 || !words.some(w => text.includes(w))) continue; "
        "if (r.width * r.height < area) { best = el; area = r.width * r.height; } } "
        "if (!best) return false; best.scrollIntoView({block:'center'}); best.click(); return true; })()"
    )
    return bool(await cdp.eval_js(script, timeout_sec=8.0))


async def find_composer(cdp: Any, timeout: float = 10.0) -> Optional[str]:
    """Resolve an active editor, opening a semantic compose trigger if needed."""
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if await cdp.eval_js(
            "!!document.querySelector(" + json.dumps(COMPOSER_SELECTOR) + ")",
            timeout_sec=5.0,
        ):
            return COMPOSER_SELECTOR
        await _click_matching(cdp, "[role='button'], button, a, div", TRIGGER_WORDS)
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
