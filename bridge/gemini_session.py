"""Gemini bridge for the NEXUS v09 two-tab pipeline.

Stage 2 of the flow: attach to the already-open Gemini tab on port 9222,
type a prompt, wait for the streamed answer to settle, extract the clean
caption text, and persist it to `tmp_snapshots/current_post.json`.

Pure WebSocket CDP only (no Selenium, no headless). Every failure path
degrades gracefully: if the Gemini tab is missing or the UI has moved, the
caller gets the last known-good caption from disk instead of hanging.
"""

import asyncio
import base64
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from browser.cdp_engine import CDPEngine, find_page_target

logger = logging.getLogger("nexus.gemini")

GEMINI_URL_HINT = "gemini.google.com"
STATE_FILE = Path("tmp_snapshots/current_post.json")
STRATEGY_FILE = Path("config/strategy.json")
BANNER_FILE = Path(__file__).resolve().parent.parent / "data" / "current_cycle_banner.png"

DEFAULT_CAPTION = (
    "I moved a client's entire manual reporting workflow to an automated "
    "pipeline. It used to take 12 hours a week of copy-paste; now it runs "
    "itself and the team got those two days back every week."
)

DEFAULT_COMMENT = (
    "DM me if your agency wants a custom automation that handles this "
    "end to end."
)

# Rotating editorial angles, one per draft in a run. Pure prompt engineering:
# it is what stops consecutive drafts from collapsing onto the same story.
# Must be defined before build_prompt() runs at import time below.
ANGLES: List[str] = [
    "how many hours the team got back and what they did with them",
    "a specific revenue or conversion number that moved",
    "the exact manual workflow that used to eat the whole afternoon",
    "a client retention or churn number that improved",
    "the point in the month where the hours were previously lost",
    "what the team stopped doing manually and never went back to",
    "an order-tracking or fulfilment workflow",
    "a client reporting or dashboard workflow",
    "a lead qualification or onboarding workflow",
    "an inventory or stock-update workflow",
]

# The public posts must sell the outcome, never the tooling. Naming the
# protocol or the anti-bot angle in a public post invites both platform
# moderation and copycats, so those terms never reach the composer.
#
# Phrase-level rules run BEFORE the single-word ones: "custom CDP scraper" has
# to collapse to "custom automation" while "CDP" alone can only become
# "automation", and doing it in the other order leaves "custom automation
# automated data collection".
_BYPASS_OBJECT = (
    r"(?:the\s+)?(?:usual\s+)?(?:scraping\s+blocks?|cloudflare|bot\s+detection"
    r"|anti-?bot\s*\w*|all\s+bot\s+checks?|checks?)"
)

_TERM_MAP = (
    # "bypass X" / "bypass X and Y" is dropped as a whole clause: rewriting it
    # instead leaves a dangling fragment ("...with an automated pipeline rate
    # limits.") because the verb no longer agrees with the sentence.
    (r"[,;]?\s*(?:and|which|that|while|so)?\s*bypass(?:ing|es|ed)?\s+"
     + _BYPASS_OBJECT
     + r"(?:\s*(?:,|and|or)\s*" + _BYPASS_OBJECT + r")*",
     ""),
    (r"[,;]?\s*(?:and|which|that)?\s*without\s+(?:getting\s+)?"
     r"(?:blocked|flagged|caught)\b",
     ""),
    (r"\b(?:custom|a|the)?\s*CDP\s+scrapers?\b", "custom automation"),
    (r"\bPython\s*\+?\s*CDP\b", "an automated pipeline"),
    (r"\bCDP\s+automation\b", "automation"),
    (r"\bChrome DevTools Protocol\b", "an automated pipeline"),
    (r"\bbot\s+detection\b", "rate limits"),
    (r"\banti-?bot\b", "rate limits"),
    (r"\bCloudflare\b", "the usual blocking"),
    (r"\bCDP\b", "automation"),
    (r"\bDrissionPage\b", "automation"),
    (r"\bSelenium\b", "automation"),
    (r"\bweb\s+scraping\b", "data collection"),
    (r"\bscrapers?\b", "automated data collection"),
    # Last-resort sweep for a bare "bypass" with nothing to delete it with.
    (r"\bbypass(?:ing|es|ed)?\b", "automate"),
)

# Clean up the seams left behind by the substitutions above.
_SEAM_FIXES = (
    (r"\ba\s+automated\b", "an automated"),
    (r"\ban\s+automated\s+(?:automation|data collection|pipeline)\s+"
     r"(?:rate limits|blocking|checks?)\b",
     "an automated pipeline"),
    (r"\ban automated pipeline automation\b", "an automated pipeline"),
    (r"\bautomation\s+automated data collection\b", "custom automation"),
    (r"\bautomate\s+(?:its|their)\b", "automate it"),
    (r"\ba\s+custom\s+custom\b", "a custom"),
    (r"\bautomation\s+automation\b", "automation"),
    (r"\bthe the\b", "the"),
    (r"\ba a\b", "a"),
    (r"\s{2,}", " "),
    (r"\s+([\.,!])", r"\1"),
    (r"\s+[,\.;:]", ""),
    (r"^[\s,\.;:]+", ""),
)


def sanitize_for_post(text: str) -> str:
    """Strip tooling and anti-bot jargon so only the outcome is published."""
    out = str(text or "")
    for pattern, replacement in _TERM_MAP:
        out = re.sub(pattern, replacement, out, flags=re.IGNORECASE)
    for pattern, replacement in _SEAM_FIXES:
        out = re.sub(pattern, replacement, out, flags=re.IGNORECASE)
    return " ".join(out.split()).strip()


def load_strategy() -> Dict[str, Any]:
    """Read config/strategy.json, degrading to an empty dict when absent."""
    try:
        return json.loads(STRATEGY_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Could not read %s: %s", STRATEGY_FILE, exc)
        return {}


def build_prompt(strategy: Optional[Dict[str, Any]] = None,
                 platform: str = "", variant: int = 0) -> str:
    """Build the Gemini prompt from the strategy file.

    Gemini is asked for two clearly labelled outputs so the runner can post the
    body (Output A) and then drop the CTA as the first comment (Output B)
    without a second round trip.

    `platform` tailors the ask to the channel it is about to be published on
    (X is capped at 270 characters, LinkedIn reads more professional), so every
    platform in a cycle gets its own fresh idea instead of a shared caption.

    `variant` picks the editorial angle for this draft, which is what keeps
    consecutive drafts from returning the same story.

    The strategy file describes the internal stack, but that is deliberately
    kept out of the public wording: posts sell the client's saved hours, never
    the tooling or the anti-bot angle.
    """
    strategy = strategy if strategy is not None else load_strategy()
    role = (strategy.get("agent_directives", {}) or {}).get(
        "role", "Growth & Automation Lead for Nexus Automation"
    )
    audience = (strategy.get("target_audience", {}) or {}).get(
        "primary", "Digital Marketing Agencies, SEO Agency Owners, and E-commerce Founders"
    )
    platform = str(platform or "").strip().lower()
    channel_hint = {
        "facebook": "This one goes to Facebook, so keep it conversational and complete.",
        "x": "This one goes to X, so keep it under 260 characters, punchy, no line breaks.",
        "linkedin": "This one goes to LinkedIn, so use a professional, insight-led tone.",
    }.get(platform, "")
    tail = f"\n{channel_hint}\n" if channel_hint else ""
    # Gemini happily answers two near-identical prompts with the same story, so
    # the run index selects a different angle each time. Without this a cycle
    # can publish the exact same post to Facebook and X.
    angle = ANGLES[int(variant) % len(ANGLES)]
    return (
        f"Act as {role} targeting {audience}.\n\n"
        "Write for busy agency owners and e-commerce founders who lose hours "
        "every week to manual, repetitive work.\n\n"
        f"For this one, focus on {angle}. Do not reuse a generic "
        "'saved time' framing.\n\n"
        "Reply with EXACTLY two labelled blocks and nothing else:\n"
        "POST: a 2-sentence post about automating a real manual workflow and "
        "the hours it gives back. Lead with the client's result, never the "
        "tooling. No hashtags, no emojis.\n"
        "COMMENT: one short line inviting agency owners to DM for a custom "
        "automation built for their workflow. No hashtags, no emojis.\n\n"
        "Do NOT mention any programming language, browser automation library, "
        "protocol, scraping, bot detection, rate limits, or any technical tool "
        "name. Talk only about time saved, revenue, and client results."
        f"{tail}"
    )


PROMPT = build_prompt()

# Gemini's prompt box and response containers change class names often, so we
# probe a list of stable-looking selectors rather than one brittle string.
PROMPT_SELECTORS: List[str] = [
    "rich-textarea .ql-editor",
    "div.ql-editor.textarea",
    "div[contenteditable='true'][aria-label*='prompt' i]",
    "div[contenteditable='true'][role='textbox']",
    "rich-textarea",
]

RESPONSE_SELECTORS: List[str] = [
    "model-response .markdown",
    "div.model-response-text",
    "message-content .markdown",
    ".markdown",
    "[data-test-id='model-response']",
]

SUBMIT_SELECTORS: List[str] = [
    'button[aria-label="Send message"]',
    "button[aria-label*='Send' i]",
    "button[aria-label*='Submit' i]",
    "button.send-button",
]


def _clean(text: str) -> str:
    """Normalize extracted model text into a single clean caption."""
    if not text:
        return ""
    lines = [ln.strip() for ln in str(text).replace("\r", "\n").split("\n")]
    kept = [
        ln for ln in lines
        if ln
        and not ln.startswith("```")
        and "sure, here" not in ln.lower()
        and "here is" not in ln.lower()[:12]
    ]
    caption = " ".join(kept)
    caption = " ".join(caption.split())
    return caption.strip()


def parse_outputs(raw: str) -> Dict[str, str]:
    """Split Gemini's answer into the post body and the first-comment CTA.

    The prompt asks for `POST:` and `COMMENT:` labels. When a model answers
    without them (or with different casing/punctuation) the whole reply is
    treated as the post and the CTA falls back to the default, so a formatting
    slip never blocks the cycle.
    """
    text = str(raw or "").replace("\r", "\n")
    post, comment = "", ""
    for line in text.split("\n"):
        stripped = line.strip()
        low = stripped.lower()
        if low.startswith("post:") and not post:
            post = stripped[len("post:"):].strip()
        elif low.startswith("comment:") and not comment:
            comment = stripped[len("comment:"):].strip()
        elif post:
            post = f"{post} {stripped}".strip()

    if not post:
        post = _clean(text)
    if not comment:
        comment = DEFAULT_COMMENT
    return {
        "post": sanitize_for_post(post),
        "comment": sanitize_for_post(comment),
    }


def save_caption(caption: str, source: str = "gemini",
                 comment: str = "") -> Dict[str, Any]:
    """Persist the drafted post + CTA so the pipeline can fall back to them."""
    payload = {
        "caption": caption,
        "comment": comment or DEFAULT_COMMENT,
        "source": source,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Caption saved to %s (source=%s)", STATE_FILE, source)
    except Exception as exc:
        logger.warning("Could not save caption: %s", exc)
    return payload


def load_caption() -> Optional[str]:
    """Read the last known-good post body from disk."""
    return (load_state() or {}).get("caption") or None


def load_state() -> Optional[Dict[str, Any]]:
    """Read the last known-good post + CTA pair from disk."""
    try:
        if not STATE_FILE.is_file():
            return None
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception as exc:
        logger.warning("Could not read saved caption: %s", exc)
        return None


def gemini_tab_available() -> bool:
    """True when a Gemini page tab is open on the debugger port."""
    return find_page_target(GEMINI_URL_HINT) is not None


async def _count_responses(engine: CDPEngine) -> int:
    """How many response containers exist right now."""
    for sel in RESPONSE_SELECTORS:
        try:
            n = await engine.eval_js(
                f"document.querySelectorAll({json.dumps(sel)}).length"
            )
        except Exception:
            n = None
        if isinstance(n, int) and n > 0:
            return n
    return 0


async def _latest_response(engine: CDPEngine) -> str:
    """Return the text of the MOST RECENT non-empty response container.

    Taking the first match would re-read an older answer on every loop
    iteration. Scanning from the end and skipping empty nodes matters too: a
    freshly created streaming container is present but still has no text, and
    returning it would look like an empty response.
    """
    for sel in RESPONSE_SELECTORS:
        try:
            val = await engine.eval_js(
                f"(() => {{ const list = document.querySelectorAll({json.dumps(sel)}); "
                f"for (let i = list.length - 1; i >= 0; i--) {{ "
                f"const t = (list[i].innerText || '').trim(); "
                f"if (t) return t; }} return ''; }})()"
            )
        except Exception:
            val = None
        if isinstance(val, str) and val.strip():
            return val
    return ""


async def _wait_for_response_stable(engine: CDPEngine,
                                    baseline: str = "",
                                    before_count: Optional[int] = None,
                                    timeout_sec: float = 90.0) -> str:
    """Wait for a NEW response to appear and finish streaming.

    Streaming is detected by stability: once two consecutive polls return the
    same text the answer has finished rendering.

    Freshness is decided by comparing the latest response TEXT with `baseline`,
    the last answer captured before the prompt was submitted. Counting response
    containers is not a reliable signal here: Gemini re-uses and merges nodes as
    a conversation grows, so the count can stay flat while a genuinely new
    answer has already landed, and every platform in the cycle would then be
    handed the same stale post.
    """
    deadline = time.monotonic() + timeout_sec
    previous = ""
    stable_polls = 0
    seen_new = not baseline
    while time.monotonic() < deadline:
        current = await _latest_response(engine)
        if current and not seen_new:
            fresh = current.strip() != baseline.strip()
            if not fresh and before_count is not None:
                fresh = await _count_responses(engine) > before_count
            if not fresh:
                previous = current
                await asyncio.sleep(1.5)
                continue
            seen_new = True
            # A brand new answer resets the stability counter, otherwise two
            # matching polls of still-streaming text could return early.
            stable_polls = 0
            previous = ""
        if current and current == previous:
            stable_polls += 1
            if stable_polls >= 2:
                return current
        else:
            stable_polls = 0
        previous = current or previous
        await asyncio.sleep(1.5)
    return previous


NEW_CHAT_SELECTORS: List[str] = [
    '[data-test-id="new-chat-button"]',
    'button[aria-label="New chat"]',
    'a[href="/app"]',
]


async def _start_new_chat(engine: CDPEngine) -> bool:
    """Open a fresh Gemini conversation, returning True when one was started."""
    for sel in NEW_CHAT_SELECTORS:
        try:
            exists = await engine.eval_js(
                f"!!document.querySelector({json.dumps(sel)})", timeout_sec=10.0
            )
        except Exception:
            exists = False
        if not exists:
            continue
        if await engine.click_js(sel):
            logger.info("Started a new Gemini chat (%s)", sel)
            return True
    return False


async def _wait_for_prompt_editor(engine: CDPEngine, timeout_sec: float = 25.0) -> Optional[str]:
    """Poll until the Gemini prompt editor exists, returning its selector.

    Gemini renders its app client-side, so a freshly created tab has no prompt
    box for a few seconds. Polling avoids a pointless fallback when the tab is
    merely still loading.
    """
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        for sel in PROMPT_SELECTORS:
            try:
                exists = await engine.eval_js(
                    f"!!document.querySelector({json.dumps(sel)})"
                )
            except Exception:
                exists = False
            if exists:
                logger.info("Gemini prompt editor found: %s", sel)
                return sel
        await asyncio.sleep(1.0)
    return None


async def _wait_for_send_button(engine: CDPEngine, timeout_sec: float = 12.0) -> Optional[str]:
    """Poll until Gemini's send control exists.

    The send button only materializes after the editor emits its input event
    and the framework re-renders, so checking once right after typing is a
    race. Polling removes it.
    """
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        for sel in SUBMIT_SELECTORS:
            try:
                usable = await engine.eval_js(
                    "(() => { const b = document.querySelector(" + json.dumps(sel) + "); "
                    "if (!b) return false; "
                    "if (b.disabled || b.getAttribute('aria-disabled') === 'true') return false; "
                    "return !!(b.offsetWidth || b.offsetHeight); })()"
                )
            except Exception:
                usable = False
            if usable:
                return sel
        await asyncio.sleep(0.5)
    return None


async def _submit_fresh_prompt(engine: CDPEngine, prompt: str,
                               image_selector: str = "") -> Optional[int]:
    """Open a fresh Gemini conversation, enter a prompt, and submit it."""
    target_sel = await _wait_for_prompt_editor(engine)
    if not target_sel:
        await engine.navigate("https://gemini.google.com/app", wait_sec=2.0)
        target_sel = await _wait_for_prompt_editor(engine)
    if not target_sel:
        return None

    if await _start_new_chat(engine):
        for _ in range(6):
            await asyncio.sleep(1.5)
            target_sel = await _wait_for_prompt_editor(engine, timeout_sec=3.0)
            if target_sel:
                break
    if not target_sel:
        return None

    image_count = 0
    if image_selector:
        count = await engine.eval_js(
            "document.querySelectorAll(" + json.dumps(image_selector) + ").length"
        )
        image_count = count if isinstance(count, int) else 0

    await engine.clear_element(target_sel)
    if not await engine.type_text(target_sel, prompt, human_delay_ms=15):
        return None
    send_sel = await _wait_for_send_button(engine)
    if send_sel and await engine.click_js(send_sel):
        return image_count
    if send_sel and await engine.click(send_sel):
        return image_count
    if await engine.press_key("Enter"):
        return image_count
    return None


async def _wait_for_banner_data(engine: CDPEngine, before_count: int,
                                timeout_sec: float = 150.0) -> str:
    """Wait for a newly rendered Gemini image and convert it to PNG data."""
    selector = (
        "model-response img, [data-test-id='model-response'] img, "
        "main img"
    )
    deadline = time.monotonic() + timeout_sec
    expression = (
        "(async () => { const imgs = Array.from(document.querySelectorAll(" + json.dumps(selector) + ")); "
        "const ready = imgs.filter(i => i.complete && i.naturalWidth >= 256 && i.naturalHeight >= 256); "
        f"if (ready.length <= {int(before_count)}) return ''; "
        "const img = ready[ready.length - 1]; "
        "try { const response = await fetch(img.currentSrc || img.src); "
        "if (!response.ok) return ''; const blob = await response.blob(); "
        "const bitmap = await createImageBitmap(blob); "
        "const canvas = document.createElement('canvas'); canvas.width = bitmap.width; "
        "canvas.height = bitmap.height; canvas.getContext('2d').drawImage(bitmap, 0, 0); "
        "return canvas.toDataURL('image/png'); } catch (_) { "
        "try { const canvas = document.createElement('canvas'); canvas.width = img.naturalWidth; "
        "canvas.height = img.naturalHeight; canvas.getContext('2d').drawImage(img, 0, 0); "
        "return canvas.toDataURL('image/png'); } catch (_) { return ''; } } })()"
    )
    while time.monotonic() < deadline:
        data_url = await engine.eval_js(
            expression, timeout_sec=20.0, await_promise=True
        )
        if isinstance(data_url, str) and data_url.startswith("data:image/png;base64,"):
            return data_url.partition(",")[2]
        await asyncio.sleep(1.5)
    return ""


async def generate_cycle_banner(strategy: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Generate the shared cycle image in Gemini and save it as a PNG."""
    strategy = strategy if strategy is not None else load_strategy()
    strategy_text = json.dumps(strategy, ensure_ascii=False)
    prompt = (
        "Create and render one original 16:9 visual banner image for a social post. "
        "Align the visual subject, mood, and brand direction with this strategy JSON: "
        f"{strategy_text}. Show a clean, premium visual about freeing teams from "
        "repetitive work; use no logos, no interface screenshots, and no embedded words. "
        "Generate the image itself, not a written description."
    )
    engine = CDPEngine()
    try:
        if not await engine.connect(url_contains=GEMINI_URL_HINT):
            raise RuntimeError("could not attach to Gemini tab")
        selector = "model-response img, [data-test-id='model-response'] img, main img"
        before_count = await _submit_fresh_prompt(engine, prompt, selector)
        if before_count is None:
            raise RuntimeError("could not submit the banner prompt")
        encoded = await _wait_for_banner_data(engine, before_count)
        if not encoded:
            raise RuntimeError("Gemini did not render an extractable image")
        image_bytes = base64.b64decode(encoded, validate=True)
        if not image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            raise RuntimeError("Gemini image data was not a valid PNG")
        BANNER_FILE.parent.mkdir(parents=True, exist_ok=True)
        BANNER_FILE.write_bytes(image_bytes)
        logger.info("Cycle banner saved to %s (%d bytes)", BANNER_FILE, len(image_bytes))
        return str(BANNER_FILE)
    except Exception as exc:
        logger.error("Could not generate cycle banner: %s", exc)
        return None
    finally:
        try:
            await engine.close()
        except Exception:
            pass


async def draft_caption(prompt: Optional[str] = None) -> Dict[str, Any]:
    """Stage 2: get a post body + first-comment CTA from the open Gemini tab.

    Returns {"post", "comment", "caption", "source", "ok"}. Never raises: on
    any failure it falls back to the saved state (or the built-in defaults) so
    the pipeline keeps moving instead of hanging.
    """
    prompt = prompt or build_prompt()

    def _fallback(reason: str) -> Dict[str, Any]:
        state = load_state() or {}
        return {
            "post": state.get("caption") or DEFAULT_CAPTION,
            "comment": state.get("comment") or DEFAULT_COMMENT,
            "caption": state.get("caption") or DEFAULT_CAPTION,
            "source": f"fallback:{reason}",
            "ok": False,
        }

    if not gemini_tab_available():
        logger.warning("Gemini tab not open on port 9222 — using saved state")
        return _fallback("no_gemini_tab")

    engine = CDPEngine()
    try:
        if not await engine.connect(url_contains=GEMINI_URL_HINT):
            raise RuntimeError("could not attach to Gemini tab")

        target_sel = await _wait_for_prompt_editor(engine)
        if not target_sel:
            # The tab can be sitting on the bare marketing/landing page, which
            # has no Quill editor at all. One navigation to the app route
            # brings the conversation composer back, so try once more before
            # giving up and returning the saved caption.
            logger.info("Gemini editor absent, navigating to the app route")
            await engine.navigate("https://gemini.google.com/app", wait_sec=2.0)
            for _ in range(8):
                await asyncio.sleep(2.0)
                target_sel = await _wait_for_prompt_editor(engine)
                if target_sel:
                    break
        if not target_sel:
            raise RuntimeError("Gemini prompt editor not found")

        # Start a FRESH conversation for every platform. Reusing one long
        # thread both leaks context between platforms (Facebook's idea shades
        # into X's) and eventually leaves the composer unable to send at all,
        # which silently hands every platform the same stale answer. A new chat
        # also guarantees there is no earlier response to confuse freshness
        # detection.
        if await _start_new_chat(engine):
            for _ in range(6):
                await asyncio.sleep(1.5)
                target_sel = await _wait_for_prompt_editor(engine, timeout_sec=3.0)
                if target_sel:
                    break
        if not target_sel:
            target_sel = await _wait_for_prompt_editor(engine)

        # A fresh draft each run: Quill keeps its own model, so the old prompt
        # must be removed with real select-all + delete keystrokes BEFORE
        # typing, otherwise the new prompt appends onto the previous one.
        await engine.clear_element(target_sel)
        typed = await engine.type_text(target_sel, prompt, human_delay_ms=15)
        if not typed:
            raise RuntimeError("could not type prompt into Gemini")

        before_count = await _count_responses(engine)
        baseline = await _latest_response(engine)

        submitted = False
        send_sel = await _wait_for_send_button(engine)
        if send_sel:
            # Same-eval JS click: a coordinate press can land on a stale spot
            # after Gemini re-lays-out the composer, which silently does nothing
            # and leaves the conversation empty.
            submitted = await engine.click_js(send_sel)
            if not submitted:
                submitted = await engine.click(send_sel)
            logger.info("Gemini submit clicked: %s -> %s", send_sel, submitted)
        if not submitted:
            logger.info("Falling back to Enter key for Gemini submit")
            submitted = await engine.press_key("Enter")
        if not submitted:
            raise RuntimeError("could not submit prompt to Gemini")

        raw = await _wait_for_response_stable(
            engine, baseline=baseline, before_count=before_count
        )
        # Never hand back the answer we were trying to replace. If Gemini did
        # not produce something new, the old text would go straight to the
        # composer and the same post would be published twice in one cycle.
        if baseline and raw.strip() == baseline.strip():
            raise RuntimeError("Gemini returned the previous answer unchanged")
        parsed = parse_outputs(raw)
        if not parsed["post"]:
            raise RuntimeError("Gemini response was empty")

        save_caption(parsed["post"], source="gemini", comment=parsed["comment"])
        return {
            "post": parsed["post"],
            "comment": parsed["comment"],
            "caption": parsed["post"],
            "source": "gemini",
            "ok": True,
        }
    except Exception as exc:
        logger.warning("Gemini bridge failed (%s) — using saved caption", exc)
        return _fallback("error")
    finally:
        try:
            await engine.close()
        except Exception:
            pass
