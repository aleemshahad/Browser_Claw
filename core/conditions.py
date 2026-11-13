"""State-driven conditions: the replacement for `sleep 25 and hope`.

A condition is a named, versioned predicate over page state. The engine does
not know how long anything takes; it asks "is this true yet?" every 250ms and
moves on the instant the answer flips. Nothing in this file contains a
platform selector a human has to maintain, and nothing contains a duration
tuned to one machine's speed.

Why this exists
---------------
The old pipeline guessed. `await asyncio.sleep(25)` before assuming a banner had
rendered is simultaneously too slow when the image arrives in 3s and too short
when it takes 40s, and it cannot tell the two apart. Guessing wrong in the
"too short" direction produced a half-rendered upload; guessing wrong in the
"too long" direction burned a quarter of the cycle asleep.

A condition inverts the relationship. The flow declares WHAT must be true
(`WAIT_UNTIL: IMAGE_RENDERED`) and never HOW LONG it takes. The timeout is a
failure ceiling, not a plan.

Adding a condition
------------------
Subclass `Condition`, give it a `probe_js` that returns a truthy value when the
state holds, and register it in `CONDITIONS`. Probes must be:
  * side-effect free (they are polled up to 120x per wait)
  * cheap (a single `Runtime.evaluate` round trip on a possibly-busy main thread)
  * total (must return a value, never throw)
"""

import json
import logging
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("BrowserClaw.conditions")

# Fields a condition may declare as an argument placeholder.
# {before} is replaced with the number of matching elements seen before the
# action started, which is how "the NEW image" is distinguished from the
# pre-existing ones still on screen.
_BEFORE = "__BEFORE_COUNT__"


class Condition:
    """Base class for a state-driven wait condition."""

    name: str = ""
    description: str = ""
    # The failure ceiling. This is deliberately generous: it exists to stop a
    # hung page from blocking the cycle forever, not to predict latency.
    default_timeout_sec: float = 30.0
    # True when the condition is about something LEAVING the screen (a closed
    # composer), which flips the Sentinel's expectations for its duration.
    transient: bool = False

    def probe_js(self, args: Optional[Dict[str, Any]] = None) -> str:
        raise NotImplementedError

    def pre_js(self, args: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """Optional JS run once before polling starts (e.g. rewind the feed)."""
        return None

    def rect_js(self, args: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """Optional JS returning a clip rect for this condition's target.

        Returned by `capture_bbox_screenshot`. None means "no specific rect",
        and the engine falls back to its generic newest-image lookup.
        """
        return None

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"<Condition {self.name}>"


# ---------------------------------------------------------------------------
# IMAGE_RENDERED
# ---------------------------------------------------------------------------


class ImageRendered(Condition):
    """A large image is present, decoded, and actually painted.

    The `width > 200` box test alone is not enough: a freshly inserted <img>
    gets its layout box before its bytes arrive, so it would satisfy the
    condition while still decoding and hand us a blank banner. `complete` plus a
    non-zero `naturalWidth` is the difference between "the element exists" and
    "the pixels exist".

    `before` narrows this to the NEWEST image, counted by document order, so a
    chat that already shows a rendered image does not satisfy the wait
    instantly with the previous turn's picture.
    """

    name = "IMAGE_RENDERED"
    description = "A decoded image wider than 200px is painted on screen"
    default_timeout_sec = 120.0

    def probe_js(self, args: Optional[Dict[str, Any]] = None) -> str:
        before = int((args or {}).get("before", 0))
        return (
            "(() => { "
            "const imgs = Array.from(document.querySelectorAll('img')).filter(i => { "
            "  const r = i.getBoundingClientRect(); "
            "  return r.width > 200 && r.height > 100 && i.complete "
            "         && (i.naturalWidth || 0) > 0; "
            "}); "
            f"return imgs.length > {before}; }})()"
        )

    def rect_js(self, args: Optional[Dict[str, Any]] = None) -> str:
        before = int((args or {}).get("before", 0))
        return (
            "(() => { "
            "const imgs = Array.from(document.querySelectorAll('img')).filter(i => { "
            "  const r = i.getBoundingClientRect(); "
            "  return r.width > 200 && r.height > 100 && i.complete "
            "         && (i.naturalWidth || 0) > 0; "
            "}); "
            f"const el = imgs[{before}]; "
            "if (!el) return null; "
            "const r = el.getBoundingClientRect(); "
            "return {x: r.left, y: r.top, width: r.width, height: r.height}; })()"
        )


# ---------------------------------------------------------------------------
# COMPOSER_READY
# ---------------------------------------------------------------------------


class ComposerReady(Condition):
    """An editable surface is on screen and can actually take input.

    "Exists in the DOM" is not ready. Facebook ships hidden duplicates of every
    composer, and a collapsed composer is present-but-not-usable. So this
    requires a real box, on screen, hit-testable at its centre, and not
    disabled or marked readonly.
    """

    name = "COMPOSER_READY"
    description = "A visible, hittable, writable textbox is present"
    default_timeout_sec = 20.0

    EDITABLE = (
        "[role='textbox'], div[contenteditable='true'], "
        "textarea, [contenteditable='plaintext-only']"
    )

    def pre_js(self, args: Optional[Dict[str, Any]] = None) -> Optional[str]:
        # A collapsed composer sits above the fold, so rewind before probing or
        # every poll re-tests a region of the page the user cannot even see.
        return (
            "(() => { window.scrollTo(0, 0); "
            "const sc = document.scrollingElement; if (sc) sc.scrollTop = 0; "
            "return true; })()"
        )

    def probe_js(self, args: Optional[Dict[str, Any]] = None) -> str:
        return (
            "(() => { "
            "const nodes = Array.from(document.querySelectorAll("
            + json.dumps(self.EDITABLE) + ")); "
            "for (const el of nodes) { "
            "  if (el.disabled || el.readOnly) continue; "
            "  if (el.getAttribute('aria-disabled') === 'true') continue; "
            "  if (el.getAttribute('contenteditable') === 'false') continue; "
            "  const r = el.getBoundingClientRect(); "
            "  if (r.width < 20 || r.height < 10) continue; "
            "  if (r.bottom < 0 || r.right < 0 "
            "      || r.top > window.innerHeight || r.left > window.innerWidth) continue; "
            "  const hit = document.elementFromPoint(r.left + r.width / 2, "
            "                                         r.top + r.height / 2); "
            "  if (!hit || !(hit === el || el.contains(hit) || hit.contains(el))) continue; "
            "  return true; "
            "} return false; })()"
        )


# ---------------------------------------------------------------------------
# POST_MOUNTED
# ---------------------------------------------------------------------------


class PostMounted(Condition):
    """The composer is gone AND the drafted text is visible in the feed.

    Both halves matter. The composer closing only proves the dialog was
    dismissed, which is also what a validation error or an accidental Escape
    looks like. The text appearing proves the submit was accepted and the feed
    re-rendered. Requiring both is what makes this a real proof of work rather
    than a hopeful guess.
    """

    name = "POST_MOUNTED"
    description = "Composer closed and the post text is visible in the feed"
    default_timeout_sec = 45.0
    transient = True

    EDITABLE = ComposerReady.EDITABLE

    def probe_js(self, args: Optional[Dict[str, Any]] = None) -> str:
        text = " ".join(str((args or {}).get("text", "")).split())
        # A short caption can match unrelated feed noise, so only assert on the
        # text when there is enough of it to be a real fingerprint.
        needle = text if len(text) >= 12 else ""
        return (
            "(() => { "
            "const editors = Array.from(document.querySelectorAll("
            + json.dumps(self.EDITABLE) + ")); "
            "const anyEditor = editors.some(el => { "
            "  const r = el.getBoundingClientRect(); "
            "  return r.width > 20 && r.height > 10; }); "
            "if (anyEditor) return false; "
            + (
                "const expected = " + json.dumps(needle) + "; "
                "if (!expected) return true; "
                "const chunks = document.body.innerText.split(/\\n{2,}/); "
                "return chunks.some(c => c.replace(/\\s+/g, ' ').includes(expected)); "
                if needle
                else "return true; "
            )
            + "})()"
        )


# ---------------------------------------------------------------------------
# PROMPT_READY
# ---------------------------------------------------------------------------


class PromptReady(Condition):
    """The Gemini prompt box is on screen and accepts input.

    Gemini is a client-rendered SPA, so a freshly opened tab has no editor for
    a second or two. Polling for "the prompt box exists" is the honest way to
    wait for it; a sleep is a guess that is wrong in both directions on a cold
    start versus a warm one.
    """

    name = "PROMPT_READY"
    description = "A visible, writable prompt editor is present"
    default_timeout_sec = 30.0

    SELECTORS = (
        "rich-textarea .ql-editor",
        "div[contenteditable='true'][role='textbox']",
        "rich-textarea",
        "textarea",
    )

    def probe_js(self, args: Optional[Dict[str, Any]] = None) -> str:
        pairs = ",".join(json.dumps(s) for s in self.SELECTORS)
        return (
            "(() => { const sels = [" + pairs + "]; "
            "for (const sel of sels) { "
            "  const el = document.querySelector(sel); "
            "  if (!el) continue; "
            "  if (el.disabled) continue; "
            "  const r = el.getBoundingClientRect(); "
            "  if (r.width < 20 || r.height < 10) continue; "
            "  if (r.bottom < 0 || r.right < 0 "
            "      || r.top > window.innerHeight || r.left > window.innerWidth) continue; "
            "  return sel; "
            "} return ''; })()"
        )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

CONDITIONS: Dict[str, Condition] = {
    c.name: c for c in (
        ImageRendered(), ComposerReady(), PostMounted(), PromptReady(),
    )
}

# Alternative spellings that mean the same state.
#
# These are aliases, not separate conditions, on purpose: a second class would be
# a second probe to keep in sync, and the whole point of the registry is that one
# state has exactly one definition. An alias resolves to the identical probe, so
# `BANNER_RENDERED` and `IMAGE_RENDERED` can never disagree about what "rendered"
# means.
ALIASES: Dict[str, str] = {
    "BANNER_RENDERED": "IMAGE_RENDERED",
    "MEDIA_RENDERED": "IMAGE_RENDERED",
    "PROMPT_EDITOR_READY": "PROMPT_READY",
    "COMPOSER_OPEN": "COMPOSER_READY",
    "POST_LIVE": "POST_MOUNTED",
}


def get_condition(name: str) -> Optional[Condition]:
    """Look up a condition by name or alias, case-insensitively."""
    key = str(name or "").strip().upper()
    cond = CONDITIONS.get(key)
    if cond is not None:
        return cond
    canonical = ALIASES.get(key)
    return CONDITIONS.get(canonical) if canonical else None


def canonical_condition_name(name: str) -> str:
    """Resolve an alias to its canonical condition name, or "" if unknown.

    Callers that need to *classify* a condition must compare canonical names.
    Comparing the raw string would treat `BANNER_RENDERED` and `IMAGE_RENDERED`
    as different states even though they are the same probe, which silently
    misroutes a step to the wrong phase of the cycle.
    """
    key = str(name or "").strip().upper()
    if key in CONDITIONS:
        return key
    return ALIASES.get(key, "")


def known_conditions() -> List[str]:
    """Canonical condition names only, without aliases."""
    return sorted(CONDITIONS)


def known_condition_names() -> List[str]:
    """Canonical names plus accepted aliases, for error messages."""
    return sorted(set(CONDITIONS) | set(ALIASES))


def resolve(name: str) -> Condition:
    """Look up a condition or raise with the list of valid names.

    Failing loudly here is deliberate: a typo in a condition name must be a
    startup error, not a wait that silently burns its whole timeout before
    reporting failure.
    """
    cond = get_condition(name)
    if cond is None:
        raise KeyError(
            f"Unknown condition {name!r}. Known: {', '.join(known_condition_names())}"
        )
    return cond
