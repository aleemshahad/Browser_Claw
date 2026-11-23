"""Universal UI locator table for deterministic local exploration.

This module is the SINGLE SOURCE OF TRUTH for the offline vocabulary used by
the deterministic local explorer. It contains no browser logic, no network
dependencies, and no platform-specific selectors.

The live-path resolver (core/semantic_finder.py) uses narrower, deliberately-
ordered selectors proven by the DOM integration tier. This table provides the
universal fallbacks and vocabulary shared by both paths.
"""

import json
from typing import Tuple, Dict, List

# Universal textbox selectors (RULE 2: "Target text boxes using universal properties")
TEXTBOX_SELECTORS: Tuple[str, ...] = (
    "[role='textbox']",
    "[contenteditable='true']",
    "textarea",
)

# Universal publish button keywords (RULE 2: "Target post buttons using keyword matches")
PUBLISH_KEYWORDS: Tuple[str, ...] = (
    "post",
    "publish",
    "tweet",
    "share",
)

# LinkedIn's two-screen publish: "Next" then "Post"
TRANSITION_KEYWORDS: Tuple[str, ...] = ("next",)

# Compose trigger keywords (semantic_finder's TRIGGER_WORDS)
TRIGGER_KEYWORDS: Tuple[str, ...] = (
    "mind",
    "create a post",
    "start a post",
    "post",
    "share",
    "write",
)

# Comment/reply button keywords
COMMENT_KEYWORDS: Tuple[str, ...] = ("comment", "reply")

# Disqualified labels: actions ON an existing post, not CREATE actions.
# These are matched as substrings of the candidate's label.
# (semantic_finder's TRIGGER_DISQUALIFIERS + PUBLISH_DISQUALIFIERS unified)
TRIGGER_DISQUALIFIERS: Tuple[str, ...] = (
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

PUBLISH_DISQUALIFIERS: Tuple[str, ...] = TRIGGER_DISQUALIFIERS + (
    "cancel",
    "discard",
    "schedule",
)

COMMENT_DISQUALIFIERS: Tuple[str, ...] = TRIGGER_DISQUALIFIERS + (
    "cancel",
    "discard",
)

# Local explorer constants (RULE 3)
LOCAL_BACKOFF_SEC: float = 15.0
LOCAL_SKIP_REASON: str = "Element not ready"

# A single CSS selector string combining all universal textbox selectors.
TEXTBOX_QUERY: str = ", ".join(TEXTBOX_SELECTORS)

# Intent names used by the local explorer and supervisor rescue.
INTENT_TEXTBOX: str = "TEXTBOX"
INTENT_PUBLISH_BUTTON: str = "PUBLISH_BUTTON"
INTENT_COMMENT_BUTTON: str = "COMMENT_BUTTON"

# Mapping from supervisor action to local exploration intent.
RESCUE_INTENTS: Dict[str, str] = {
    "ENSURE_COMPOSER": INTENT_TEXTBOX,
    "POST": INTENT_PUBLISH_BUTTON,
    "POST_COMMENT": INTENT_COMMENT_BUTTON,
}

# JavaScript template for probing the DOM for interactive elements matching
# an intent. Returns a list of candidate descriptors for Python-side ranking.
# Each candidate: {selector, x, y, area, label, in_viewport, hittable, tag, role, aria_label}
def build_probe_js(intent: str, platform: str = "") -> str:
    """Return JavaScript that queries the DOM for candidates matching `intent`.

    The returned script evaluates to an Array of candidate objects (max 10).
    Ranking (largest viewport-area first, hittability required) is done in
    Python for determinism and testability.
    """
    if intent == INTENT_TEXTBOX:
        selectors = TEXTBOX_QUERY
        words = []
        disqualifiers = ()
        min_area = 4
    elif intent == INTENT_PUBLISH_BUTTON:
        selectors = "[role='button'], button, a, div"
        words = PUBLISH_KEYWORDS
        disqualifiers = PUBLISH_DISQUALIFIERS
        min_area = 4
    elif intent == INTENT_COMMENT_BUTTON:
        selectors = "[role='button'], button, a, div"
        words = COMMENT_KEYWORDS
        disqualifiers = COMMENT_DISQUALIFIERS
        min_area = 4
    else:
        return "[]"

    words_json = json.dumps(list(words))
    banned_json = json.dumps(list(disqualifiers))

    return (
        f"(() => {{ const words = {words_json}; "
        f"const banned = {banned_json}; "
        f"const nodes = Array.from(document.querySelectorAll({json.dumps(selectors)})); "
        f"const out = []; "
        f"for (const el of nodes) {{ "
        f"  const r = el.getBoundingClientRect(); "
        f"  if (r.width < 2 || r.height < 2) continue; "
        f"  if (r.area = r.width * r.height, r.area < {min_area}) continue; "
        f"  const text = ((el.innerText || '') + ' ' + (el.getAttribute('aria-label') || '') "
        f"    + ' ' + (el.getAttribute('data-testid') || '') "
        f"    + ' ' + (el.getAttribute('data-tooltip') || '')).toLowerCase(); "
        f"  if (banned.length && banned.some(b => text.includes(b))) continue; "
        f"  let wordRank = -1; "
        f"  for (let i = 0; i < words.length; i++) {{ "
        f"    if (text.includes(words[i])) {{ wordRank = i; break; }} "
        f"  }} "
        f"  if (words.length && wordRank < 0) continue; "
        f"  const inViewport = !(r.bottom < 0 || r.right < 0 || "
        f"    r.top > window.innerHeight || r.left > window.innerWidth); "
        f"  if (!inViewport) continue; "
        f"  const cx = r.left + r.width / 2, cy = r.top + r.height / 2; "
        f"  const hit = document.elementFromPoint(cx, cy); "
        f"  const hittable = !!(hit && (hit === el || el.contains(hit) || hit.contains(el))); "
        f"  if (!hittable) continue; "
        f"  function pathOf(n) {{ "
        f"    let p = [], d = 0; "
        f"    while (n && n.nodeType === 1 && d < 5) {{ "
        f"      let s = n.tagName.toLowerCase(); "
        f"      const tid = n.getAttribute && n.getAttribute('data-testid'); "
        f"      if (tid) {{ p.unshift(s + '[data-testid=\"' + tid.replace(/\\\"/g, '\\\\\"') + '\"]'); break; }} "
        f"      const role = n.getAttribute && n.getAttribute('role'); "
        f"      if (role) s += '[role=\"' + role.replace(/\\\"/g, '\\\\\"') + '\"]'; "
        f"      const al = n.getAttribute && n.getAttribute('aria-label'); "
        f"      if (al && al.length < 40) s += '[aria-label=\"' + al.replace(/\\\"/g, '\\\\\"') + '\"]'; "
        f"      p.unshift(s); n = n.parentElement; d++; "
        f"    }} "
        f"    return p.join(' > '); "
        f"  }} "
        f"  out.push({{ "
        f"    selector: pathOf(el), "
        f"    x: cx, y: cy, "
        f"    area: r.width * r.height, "
        f"    label: ((el.innerText || el.getAttribute('aria-label') || '')"
        f".replace(/\\\\s+/g, ' ').trim().slice(0, 60)), "
        f"    rank: wordRank, "
        f"    tag: el.tagName.toLowerCase(), "
        f"    role: el.getAttribute('role') || '', "
        f"    aria_label: el.getAttribute('aria-label') || '' "
        f"  }}); "
        f"}} "
        f"out.sort((a, b) => b.area - a.area); "
        f"return out.slice(0, 10); "
        f"}})()"
    )


def build_postclick_verify_js(intent: str, selector: str) -> str:
    """Return JavaScript that verifies a click on `selector` had the expected effect.

    For TEXTBOX: the element (or its ancestor) should now be the activeElement.
    For BUTTON intents: the element should still be present in the DOM (click
    didn't navigate away or destroy the UI).
    """
    if intent == INTENT_TEXTBOX:
        return (
            f"(() => {{ "
            f"  const el = document.querySelector({json.dumps(selector)}); "
            f"  if (!el) return false; "
            f"  const ae = document.activeElement; "
            f"  return ae === el || el.contains(ae); "
            f"}})()"
        )
    # PUBLISH_BUTTON, COMMENT_BUTTON: element still in DOM
    return (
        f"(() => {{ "
        f"  const el = document.querySelector({json.dumps(selector)}); "
        f"  return !!el; "
        f"}})()"
    )


def describe_intent(intent: str) -> Dict:
    """Return the vocabulary for an intent (for debugging/logging)."""
    return {
        INTENT_TEXTBOX: {
            "selectors": TEXTBOX_SELECTORS,
            "query": TEXTBOX_QUERY,
        },
        INTENT_PUBLISH_BUTTON: {
            "keywords": PUBLISH_KEYWORDS,
            "disqualifiers": PUBLISH_DISQUALIFIERS,
        },
        INTENT_COMMENT_BUTTON: {
            "keywords": COMMENT_KEYWORDS,
            "disqualifiers": COMMENT_DISQUALIFIERS,
        },
    }.get(intent, {})