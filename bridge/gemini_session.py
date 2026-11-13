"""Gemini bridge for the BrowserClaw v09 two-tab pipeline.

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
from typing import Any, Dict, List, Optional, Tuple

from browser.cdp_engine import CDPEngine, find_page_target

logger = logging.getLogger("BrowserClaw.gemini")

GEMINI_URL_HINT = "gemini.google.com"
# Anchored to the repo root, not the working directory. The continuous worker
# can be started from anywhere (Task Scheduler, another drive, a service), and
# a relative path silently degrades the run to the built-in fallback captions
# the moment the CWD is not the project folder.
BASE_DIR = Path(__file__).resolve().parent.parent
STATE_FILE = BASE_DIR / "tmp_snapshots" / "current_post.json"
STRATEGY_FILE = BASE_DIR / "config" / "strategy.json"
BANNER_FILE = Path(__file__).resolve().parent.parent / "data" / "current_cycle_banner.png"
# One folder where every generated banner is kept, so the images can be
# reviewed after the fact instead of only the newest one existing.
BANNER_ARCHIVE_DIR = Path(__file__).resolve().parent.parent / "data" / "banners"
# Checked-in artwork used when Gemini cannot produce an image this cycle. The
# banner is enrichment, not a precondition: a text-only post still reaches the
# feed, so a Gemini outage must never cost the whole cycle.
DEFAULT_BANNER_FILE = Path(__file__).resolve().parent.parent / "data" / "default_banner.png"

# Budget for the download/extract phase, measured from the moment the image is
# visible in the DOM. Rendering genuinely takes 30-90s and is NOT capped; only
# the extraction is, because once the pixels are on screen a slow pull means
# something is wrong (Gemini 5xx, a revoked blob URL) and waiting longer just
# burns the cycle.
BANNER_FETCH_BUDGET_SEC = 25.0

# Artwork is an OPTIONAL asset, never a mission gate. Gemini image generation is
# the single slowest and least reliable step in a cycle, so the whole render is
# hard-capped: BANNER_RENDER_CEILING_SEC to see a decoded image, then
# BANNER_FETCH_BUDGET_SEC to pull it. Past that the cycle drops to text-only and
# still publishes. A 180s render wait meant one bad image request stalled every
# platform behind it.
#
# The cap has to sit ABOVE a normal Gemini generation, not below it. A live probe
# of the Gemini tab during a 2026-10-02 run showed the picture arriving after the
# 20s window had already expired: 73 polls, condition unsatisfied, cycle degraded
# to default artwork, and the rendered image then sat on screen undownloaded
# because the next cycle immediately pasted a second prompt. 20s was truncating
# generations Gemini was about to finish, which is the one failure mode this cap
# is not allowed to cause. 60s still bounds a real outage, and the pre-flight
# harvest in _harvest_existing_banner() means a late image is picked up on the
# following cycle instead of being orphaned.
BANNER_RENDER_CEILING_SEC = 60.0

# A capture can come back as a real PNG file that contains nothing but a flat
# rectangle of the page background. Observed live: a 724x411 harvest clip of a
# 1024x572 generated image returned a valid 1798-byte PNG that was 100% the
# single colour (250, 249, 249), and was written straight to
# data/current_cycle_banner.png. A file-existence check cannot see that, so
# every extraction result is verified before it is allowed to become a banner.
#
# Two independent gates, because a size floor alone is a guess and a pixel check
# alone is unavailable on a minimal install:
#   1. signature + size floor, always, using stdlib only;
#   2. exact flatness/uniformity measurement when Pillow happens to be
#      importable. Pillow is NOT in requirements.txt and is never required.
MIN_BANNER_BYTES = 8192
# A real banner carries far more entropy per pixel than a flat fill, so its
# compressed size stays well above this fraction of the pixel count.
MIN_BYTES_PER_PIXEL = 0.02


def _looks_like_real_image(data: bytes, meta: Optional[Dict[str, Any]] = None) -> bool:
    """Reject flat/blank captures that would otherwise be published as artwork.

    Returns True when `data` is plausibly a real rendered picture. The two checks
    are: the file is a PNG or JPEG and large enough to hold detail, and — when
    Pillow is importable — it does not collapse to a single uniform colour.
    """
    if not data or len(data) < MIN_BANNER_BYTES:
        return False
    if not (data.startswith(b"\x89PNG\r\n\x1a\n") or data.startswith(b"\xff\xd8\xff")):
        return False

    meta = meta or {}
    nat_w = int(meta.get("w") or 0)
    nat_h = int(meta.get("h") or 0)
    if nat_w > 0 and nat_h > 0:
        if len(data) < (nat_w * nat_h * MIN_BYTES_PER_PIXEL):
            logger.warning(
                "Discarding a %d-byte capture of a %dx%d image: too little "
                "detail to be real artwork",
                len(data), nat_w, nat_h,
            )
            return False

    try:
        from PIL import Image  # noqa: PLC0415 - optional, never required
    except Exception:
        return True

    import io  # noqa: PLC0415
    try:
        with Image.open(io.BytesIO(data)) as im:
            im = im.convert("RGB")
            # One cheap downscale is enough: uniform colour survives it, detail
            # does not, and a full-resolution pass would be wasteful here.
            small = im.resize((32, 32))
            # Pillow renamed this accessor; support both so the check does not
            # start emitting a DeprecationWarning on newer installs.
            read = getattr(small, "get_flattened_data", None) or small.getdata
            pixels = list(read())
    except Exception as exc:
        logger.warning("Could not inspect captured pixels: %s", exc)
        return True

    unique = len(set(pixels))
    if unique <= 2:
        logger.warning(
            "Discarding a capture that is a flat fill (%d distinct colours in a "
            "32x32 downscale) — this is page background, not artwork",
            unique,
        )
        return False
    return True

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
        return json.loads(STRATEGY_FILE.read_text(encoding="utf-8-sig"))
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
        "role", "Growth & Automation Lead for BrowserClaw Automation"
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
        data = json.loads(STATE_FILE.read_text(encoding="utf-8-sig"))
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


async def _wait_for_prompt_editor(engine: CDPEngine, timeout_sec: float = 30.0) -> Optional[str]:
    """Return Gemini's prompt editor selector once it is genuinely usable.

    Gemini renders client-side, so a cold tab has no prompt box for a second or
    two. The `PROMPT_READY` condition re-probes every 250ms and returns the
    instant a visible, non-disabled editor exists, so a warm tab costs one round
    trip and a cold tab costs exactly as long as it actually needs. The old 1s
    poll had a floor of a full second and still raced a slow cold start.
    """
    from core.conditions import PromptReady

    wait = await engine.wait_until(
        "PROMPT_READY", timeout_sec=timeout_sec,
    )
    if not wait.get("satisfied"):
        logger.warning("Gemini prompt editor not ready within %.0fs", timeout_sec)
        return None
    # The probe returns the winning selector, so read it back to log which one
    # matched and to keep the caller's contract (a selector string) intact.
    found = await engine.eval_js(PromptReady().probe_js())
    if isinstance(found, str) and found:
        logger.info("Gemini prompt editor ready after %.0fms: %s",
                    wait.get("elapsed_ms") or 0, found)
        return found
    for sel in PROMPT_SELECTORS:
        if await engine.eval_js(f"!!document.querySelector({json.dumps(sel)})"):
            return sel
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
    # Paste rather than type: the banner prompt is long and newline-heavy, and
    # per-character key events silently drop parts of it, which reached Gemini
    # truncated and made it render nothing at all.
    entered = await engine.paste_text(target_sel, prompt)
    if not entered:
        entered = await engine.type_text(target_sel, prompt, human_delay_ms=15)
    if not entered:
        return None

    # Pause before submitting. Gemini treats a paste followed by an instant
    # Enter as a paste-and-go, and the composer occasionally swallows it; a
    # short settle also matches how a person would behave here.
    await asyncio.sleep(2.5)

    if await engine.press_key("Enter"):
        await asyncio.sleep(0.5)
        return image_count

    send_sel = await _wait_for_send_button(engine)
    if send_sel and await engine.click_js(send_sel):
        return image_count
    if send_sel and await engine.click(send_sel):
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


# Gemini serves the rendered picture as a blob: URL inside a <button>, so the
# file has to be pulled out of the page rather than scraped from an <img src>
# on a normal web host. Fetching the blob and base64-encoding the raw bytes
# keeps the original encoding; re-drawing it onto a canvas would recompress it
# and can fail outright on a tainted canvas.
_FIND_BANNER_JS = """
(() => {
  const MIN = 256;
  const seen = [];
  const walk = (root, depth) => {
    if (depth > 12) return;
    let nodes;
    try { nodes = root.querySelectorAll('*'); } catch (_) { return; }
    for (const n of nodes) {
      if (n.tagName === 'IMG') {
        const w = n.naturalWidth || 0, h = n.naturalHeight || 0;
        if (w >= MIN && h >= MIN) {
          seen.push({url: n.currentSrc || n.src || '', w: w, h: h});
        }
      }
      if (n.shadowRoot) walk(n.shadowRoot, depth + 1);
    }
  };
  walk(document, 0);
  if (seen.length <= __BEFORE__) return '';
  const pick = seen[seen.length - 1];
  if (!pick.url) return '';
  return JSON.stringify(pick);
})()
"""

# Pre-flight harvest: a generated picture that is ALREADY on screen, left over
# from a render that landed after the previous cycle gave up on it. Without this
# the cycle stack a new prompt on top of a perfectly good image, which is how a
# single banner request became two, then a loop.
#
# Identification cannot be size alone: the same tab carries a 22px sparkle logo
# and a 28px account avatar. A live probe of a real Gemini tab showed the
# distinguishing marks of the generated picture are a blob: src (avatars come
# from lh3.googleusercontent.com) and an alt text naming the generation, on an
# <img> that is both laid out and fully decoded. Requiring a blob: src is the
# strong signal; the alt test is accepted as well so a future Gemini that
# switches to a CDN-hosted result is still caught.
_HARVEST_EXISTING_JS = """
(() => {
  const MIN_W = 200, MIN_H = 100, MIN_NAT = 256;
  const cands = Array.from(document.querySelectorAll('img')).filter(i => {
    const r = i.getBoundingClientRect();
    const nat = i.naturalWidth || 0, natH = i.naturalHeight || 0;
    if (!(r.width > MIN_W && r.height > MIN_H)) return false;
    if (!(i.complete && nat > 0 && nat >= MIN_NAT && natH >= MIN_NAT)) return false;
    const src = i.currentSrc || i.src || '';
    const alt = (i.alt || '').toLowerCase();
    return src.startsWith('blob:') || /generat/i.test(alt);
  });
  if (!cands.length) return '';
  const pick = cands[cands.length - 1];
  const r = pick.getBoundingClientRect();
  return JSON.stringify({
    url: pick.currentSrc || pick.src || '',
    w: pick.naturalWidth, h: pick.naturalHeight,
    x: r.left, y: r.top, rw: Math.round(r.width), rh: Math.round(r.height)
  });
})()
"""


async def _harvest_existing_banner(engine: CDPEngine) -> Optional[Tuple[bytes, Dict[str, Any]]]:
    """Capture a banner that Gemini already rendered, without prompting again.

    Returns (bytes, meta) when a complete generated image is on screen, else
    None. This runs before the prompt is submitted, so a render that arrived
    late is used as-is and the cycle spends no second prompt on a duplicate.
    """
    found = await engine.eval_js(_HARVEST_EXISTING_JS, timeout_sec=20.0)
    if not isinstance(found, str) or not found.strip():
        return None
    try:
        meta = json.loads(found)
    except json.JSONDecodeError:
        return None
    if not meta.get("url"):
        return None

    BANNER_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    # Preferred path: read the original bytes out of the blob. The blob is
    # same-origin to the Gemini page, so fetch() can read it without tainting a
    # canvas, and it is completely independent of what the compositor happens to
    # have painted — which is what made the screenshot path below return a flat
    # grey rectangle even though the image was fully decoded on screen.
    url = str(meta.get("url") or "")
    if url.startswith("blob:"):
        try:
            raw = await engine.eval_js(
                _FETCH_B64_JS.replace("__URL__", json.dumps(url)),
                timeout_sec=25.0, await_promise=True,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Harvest blob fetch raised: %s", exc)
            raw = None
        if isinstance(raw, str) and raw.strip().startswith("{"):
            try:
                envelope = json.loads(raw)
            except json.JSONDecodeError:
                envelope = {}
            if envelope.get("error"):
                logger.warning("Harvest blob fetch got HTTP %s",
                               envelope.get("status", "???"))
                raw = ""
            else:
                raw = envelope.get("b64", "")
        if isinstance(raw, str) and len(raw) > 256:
            try:
                data = _b64_to_bytes(raw)
            except Exception as exc:
                logger.warning("Harvest base64 decode failed: %s", exc)
                data = b""
            if data and _looks_like_real_image(data, meta):
                logger.info("Reusing the banner already on screen (%d bytes, %sx%s)",
                            len(data), meta.get("w"), meta.get("h"))
                return data, dict(meta, source="preflight-harvest-blob")

    # Fallback: clip the painted image. capture_bbox_screenshot() resolves its
    # rectangle from a condition or a selector, never from a raw rect, so the
    # exact blob URL this probe returned becomes the selector. Targeting the
    # specific image matters: the same tab holds an older generation, and
    # clipping the wrong one would publish stale artwork.
    clip_path = BANNER_ARCHIVE_DIR / "harvest_capture.png"
    # A just-foregrounded tab has not necessarily repainted yet, and a clip taken
    # against a stale surface comes back as flat background. Give the compositor
    # a moment before asking it for pixels.
    await asyncio.sleep(1.0)
    selector = "img[src=" + json.dumps(url) + "]"
    captured = await engine.capture_bbox_screenshot(str(clip_path),
                                                    selector=selector)
    if not captured:
        # The src attribute can differ from currentSrc after a lazy re-resolve,
        # in which case fall back to the newest fully decoded image.
        captured = await engine.capture_bbox_screenshot(
            str(clip_path), condition="IMAGE_RENDERED", args={"before": 0})
    if not captured:
        return None
    try:
        data = Path(captured).read_bytes()
    except Exception as exc:
        logger.warning("Could not read harvest capture: %s", exc)
        return None
    if not data:
        return None
    if not _looks_like_real_image(data, meta):
        logger.warning("Harvest clip was not usable artwork; no banner recovered")
        return None
    logger.info("Reusing the banner already on screen via clip (%d bytes, %sx%s)",
                len(data), meta.get("w"), meta.get("h"))
    return data, dict(meta, source="preflight-harvest",
                       file=Path(captured).name)


# Gemini renders each picture inside a card that carries its own download
# control, so the control for the newest image is found by looking inside that
# image's own card rather than by a fixed selector. The accessible name is what
# identifies it ("Download full size image"), and the icon wrapper is unwrapped
# because the real clickable node is the native button nested inside it.
_FIND_DOWNLOAD_JS = """
(() => {
  const MIN = 256;
  const imgs = Array.from(document.querySelectorAll('img')).filter(
    i => (i.naturalWidth || 0) >= MIN && (i.naturalHeight || 0) >= MIN);
  if (imgs.length <= __BEFORE__) return '';
  const img = imgs[imgs.length - 1];

  let card = img;
  for (let i = 0; i < 6 && card.parentElement; i++) {
    card = card.parentElement;
    const name = (card.getAttribute && (
      card.getAttribute('aria-label') || card.getAttribute('data-test-id') || '')) || '';
    if (/download|save|export/i.test(name)) break;
  }
  const scope = [card, img.closest('[data-test-id]'), document].filter(Boolean);

  const wanted = /download|save|full|export/i;
  for (const s of scope) {
    const nodes = Array.from(s.querySelectorAll('*')).filter(n => {
      const label = [
        n.getAttribute && (n.getAttribute('aria-label') || n.getAttribute('title') ||
                           n.getAttribute('data-test-id') || n.getAttribute('data-tooltip')),
        n.innerText || ''
      ].filter(Boolean).join(' ');
      if (!wanted.test(label)) return false;
      if (!(n.offsetWidth || n.offsetHeight)) return false;
      return n.tagName === 'BUTTON' || n.tagName === 'A' || n.tagName.includes('-');
    });
    if (nodes.length) {
      // Prefer the innermost real <button>: the icon wrapper is a custom
      // element whose own click handler may not be the one that downloads.
      const native = nodes.filter(n => n.tagName === 'BUTTON');
      const target = (native.length ? native : nodes)[(native.length ? native : nodes).length - 1];
      target.setAttribute('data-BrowserClaw-download', '1');
      return JSON.stringify({
        found: true,
        tag: target.tagName,
        label: (target.getAttribute('aria-label') || target.getAttribute('data-test-id') || '').slice(0, 70),
        scope: s === document ? 'document' : (s.tagName || 'node'),
      });
    }
  }
  return JSON.stringify({found: false});
})()
"""


async def _click_download_control(engine: CDPEngine, before_count: int,
                                  timeout_sec: float = 90.0
                                  ) -> Optional[Dict[str, Any]]:
    """Wait for the newest banner's download control, then click it."""
    finder = _FIND_DOWNLOAD_JS.replace("__BEFORE__", str(int(before_count)))
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        result = await engine.eval_js(finder, timeout_sec=20.0)
        if isinstance(result, str) and result.strip():
            try:
                info = json.loads(result)
            except json.JSONDecodeError:
                info = {}
            if info.get("found"):
                # The hover-revealed download control only exists in the
                # foreground, so re-focus before clicking it.
                await engine.bring_to_front()
                clicked = await engine.click_js("[data-BrowserClaw-download]")
                info["clicked"] = bool(clicked)
                logger.info(
                    "Banner download control found: <%s> %r (clicked=%s)",
                    info.get("tag"), info.get("label"), clicked,
                )
                return info
        await asyncio.sleep(2.0)
    logger.error("No download control appeared within %.0fs", timeout_sec)
    return None

_FETCH_B64_JS = """
(async () => {
  const response = await fetch(__URL__);
  if (!response.ok) return JSON.stringify({status: response.status, error: 1});
  const buffer = new Uint8Array(await response.arrayBuffer());
  if (!buffer.length) return JSON.stringify({status: response.status, error: 1});
  let binary = '';
  const step = 0x8000;
  for (let i = 0; i < buffer.length; i += step) {
    binary += String.fromCharCode.apply(null, buffer.subarray(i, i + step));
  }
  return JSON.stringify({status: response.status, b64: btoa(binary)});
})()
"""


def _b64_to_bytes(encoded: str) -> bytes:
    return base64.b64decode(encoded, validate=True)


def _sniff_extension(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp"
    return ".bin"


def _write_current_banner(data: bytes) -> Path:
    """Save the banner under its real extension and return the path.

    Gemini's own download hands back JPEG while the canvas fallback yields PNG,
    so the file is named after the bytes it actually holds. Writing JPEG data
    into a .png name would hand the platforms a file whose extension lies about
    its content, and the live attach step uploads that name to the composer.
    """
    BANNER_FILE.parent.mkdir(parents=True, exist_ok=True)
    ext = _sniff_extension(data)
    path = BANNER_FILE.with_suffix(ext)
    path.write_bytes(data)
    # Drop the previous cycle's file so only the live banner is on disk.
    for stale in BANNER_FILE.parent.glob("current_cycle_banner.*"):
        if stale != path:
            try:
                stale.unlink()
            except OSError:
                pass
    return path


async def _set_download_dir(engine: CDPEngine, path: Path) -> bool:
    """Point Chrome's downloads at `path` so the file lands where we want it."""
    try:
        await engine.session._send_cmd("Browser.setDownloadBehavior", {
            "behavior": "allow",
            "downloadPath": str(path),
            "eventsEnabled": True,
        })
        return True
    except Exception as exc:
        logger.warning("Could not set download directory: %s", exc)
        return False


def _wait_for_downloaded_file(folder: Path, seen: Dict[str, float],
                               timeout_sec: float = 60.0) -> Optional[Path]:
    """Wait for a completed download, ignoring Chrome's partial files."""
    deadline = time.monotonic() + timeout_sec
    partial = (".crdownload", ".tmp", ".part")
    while time.monotonic() < deadline:
        if folder.is_dir():
            for item in folder.iterdir():
                if not item.is_file() or item.suffix.lower() in partial:
                    continue
                mtime = item.stat().st_mtime
                previous = seen.get(item.name)
                if previous is None or mtime > previous + 0.001:
                    if mtime < time.time() - 1:
                        return item
        time.sleep(1.0)
    return None


async def _download_via_button(engine: CDPEngine, before_count: int,
                               dest: Path,
                               timeout_sec: float = 60.0) -> Optional[Path]:
    """Click Gemini's own download control and return the saved file.

    This is the full-resolution original rather than the inline preview blob,
    and it is the path Gemini's own UI uses, so it survives the preview being
    served as a scaled or re-encoded blob.
    """
    dest.mkdir(parents=True, exist_ok=True)
    seen = {}
    if dest.is_dir():
        seen = {p.name: p.stat().st_mtime for p in dest.iterdir() if p.is_file()}

    # Must happen before the click: once the download starts it is already
    # being written to whatever path was configured at that moment.
    if not await _set_download_dir(engine, dest):
        return None
    # The control lookup shares the caller's budget: waiting 90s for a
    # download button that is never going to appear is the single biggest way
    # this stage used to blow past its allowance.
    if not await _click_download_control(
        engine, before_count, timeout_sec=min(15.0, timeout_sec)
    ):
        return None
    found = _wait_for_downloaded_file(dest, seen, timeout_sec)
    if found is None:
        logger.error("Download was clicked but no file appeared in %s", dest)
    return found


async def _download_banner_image(engine: CDPEngine, before_count: int,
                                 timeout_sec: float = BANNER_RENDER_CEILING_SEC,
                                 fetch_budget_sec: float = BANNER_FETCH_BUDGET_SEC
                                 ) -> Optional[Tuple[bytes, Dict[str, Any]]]:
    """Wait for the new banner to render, then download its original bytes.

    Returns (bytes, meta) or None. The button-driven download is tried first
    because it yields the full-size original; the blob fetch is the fallback for
    when no download control shows up.

    `timeout_sec` bounds the RENDER (generous, Gemini is slow) and is enforced by
    the `IMAGE_RENDERED` condition itself. `fetch_budget_sec` bounds the
    EXTRACTION that follows and is deliberately tight: every remaining strategy
    is clamped to whatever is left of it, so a hung download-button wait can no
    longer spend 90s and a blob fetch another 90s before the caller gets an
    answer.
    """
    finder = _FIND_BANNER_JS.replace("__BEFORE__", str(int(before_count)))
    meta: Dict[str, Any] = {}

    # Wait on the state, not on a stopwatch. `IMAGE_RENDERED` re-probes every
    # 250ms and returns the moment a decoded image wider than 200px exists beyond
    # `before_count`, so a 4s generation costs 4s instead of the 6s floor the old
    # 2s-poll loop imposed, and a 90s generation is still caught because the
    # deadline is a ceiling rather than a plan.
    wait = await engine.wait_until(
        "IMAGE_RENDERED",
        timeout_sec=timeout_sec,
        args={"before": int(before_count)},
    )
    if not wait.get("satisfied"):
        # A timeout is a diagnosis, so say WHICH one. "Nothing is coming" and
        # "it landed just after we stopped looking" need opposite responses, and
        # conflating them is what made a working generation look like a Gemini
        # failure in the log. The second case is recoverable: the image stays on
        # screen and the next cycle's pre-flight harvest collects it.
        late = await engine.eval_js(_HARVEST_EXISTING_JS, timeout_sec=10.0)
        if isinstance(late, str) and late.strip():
            logger.warning(
                "Banner image is on screen but arrived after the %.0fs ceiling; "
                "leaving it for the next cycle's pre-flight harvest (%d polls)",
                timeout_sec, int(wait.get("polls") or 0),
            )
        else:
            logger.error(
                "No new banner image rendered within %.0fs and none is on "
                "screen now (%d polls)",
                timeout_sec, int(wait.get("polls") or 0),
            )
        return None
    logger.info("Banner rendered after %.1fs (%d polls)",
                (wait.get("elapsed_ms") or 0) / 1000.0, int(wait.get("polls") or 0))

    # Reuse the richer finder for provenance metadata (dimensions, source URL).
    # This is a single cheap probe now that we already know the image is there,
    # so it no longer has to poll or carry the deadline.
    found = await engine.eval_js(finder, timeout_sec=20.0)
    if isinstance(found, str) and found.strip():
        try:
            meta = json.loads(found)
        except json.JSONDecodeError:
            meta = {}

    logger.info("Banner image found: %sx%s from %s",
                meta.get("w"), meta.get("h"), str(meta.get("url"))[:70])

    # From here on the pixels exist, so start the extraction clock.
    fetch_deadline = time.monotonic() + fetch_budget_sec

    def _left(default: float) -> float:
        return max(1.0, min(default, fetch_deadline - time.monotonic()))

    # Fastest and least fragile path first: the image is already painted, so a
    # clipped CDP screenshot of its bounding box is one round trip with no blob
    # URL, no download button, and no file-system round trip. Every one of those
    # is a way for this step to fail for a reason that has nothing to do with the
    # image existing, which is exactly what made this the flakiest part of the
    # cycle. The two extraction paths below remain as fallbacks for the case
    # where the visible render is a scaled preview.
    clip_path = BANNER_ARCHIVE_DIR / "clip_capture.png"
    try:
        captured = await engine.capture_bbox_screenshot(
            str(clip_path),
            condition="IMAGE_RENDERED",
            args={"before": int(before_count)},
        )
    except Exception as exc:
        logger.warning("Bbox capture raised: %s", exc)
        captured = None
    if captured:
        try:
            data = Path(captured).read_bytes()
        except Exception as exc:
            logger.warning("Could not read bbox capture: %s", exc)
            data = b""
        if data and _looks_like_real_image(data, meta):
            logger.info("Banner captured via bbox screenshot (%d bytes)", len(data))
            return data, dict(meta, source="bbox-capture",
                               file=Path(captured).name)
        if data:
            # Fall through instead of returning: a blank clip must never become
            # the banner, and the strategies below fetch the original bytes.
            logger.warning(
                "Bbox screenshot was not usable artwork (%d bytes); trying the "
                "next extraction path", len(data),
            )

    download_dir = BANNER_ARCHIVE_DIR / "downloads"
    try:
        saved = await _download_via_button(
            engine, before_count, download_dir, timeout_sec=_left(20.0)
        )
    except Exception as exc:
        logger.warning("Download-button path failed: %s", exc)
        saved = None

    if saved is not None:
        try:
            data = saved.read_bytes()
        except Exception as exc:
            logger.warning("Could not read downloaded file: %s", exc)
            data = b""
        if data:
            meta = dict(meta, source="download-button", file=saved.name)
            return data, meta

    url = str(meta.get("url") or "")
    if url and time.monotonic() < fetch_deadline:
        try:
            raw = await engine.eval_js(
                _FETCH_B64_JS.replace("__URL__", json.dumps(url)),
                timeout_sec=_left(20.0), await_promise=True,
            )
        except Exception as exc:
            logger.warning("Banner blob fetch raised: %s", exc)
            raw = None
        # A 5xx from Gemini's blob store is the common outage: the image is
        # rendered in the DOM but its bytes are gone. Say so plainly instead of
        # letting it look like a generic timeout.
        if isinstance(raw, str) and raw.strip().startswith("{"):
            try:
                envelope = json.loads(raw)
            except json.JSONDecodeError:
                envelope = {}
            if envelope.get("error"):
                logger.warning(
                    "Gemini served HTTP %s for the banner image — "
                    "skipping this cycle's artwork",
                    envelope.get("status", "???"),
                )
                meta = dict(meta, source="http-error", http_status=envelope.get("status"))
                return None
            raw = envelope.get("b64", "")
        if isinstance(raw, str) and len(raw) > 256:
            try:
                data = _b64_to_bytes(raw)
                if data:
                    return data, dict(meta, source="blob-fetch")
            except Exception as exc:
                logger.warning("Direct banner download failed (%s), "
                               "falling back to canvas", exc)

    if time.monotonic() >= fetch_deadline:
        logger.warning(
            "Banner extraction exceeded its %.0fs budget — "
            "falling back to text-only", fetch_budget_sec,
        )
        return None

    encoded = await _wait_for_banner_data(
        engine, before_count, timeout_sec=_left(20.0)
    )
    if encoded:
        try:
            return _b64_to_bytes(encoded), dict(meta, source="canvas")
        except Exception as exc:
            logger.warning("Canvas fallback produced undecodable data: %s", exc)
            return None
    return None


def _archive_banner(data: bytes, meta: Dict[str, Any]) -> str:
    """Keep a timestamped copy of every banner that the cycle produced.

    `current_cycle_banner.png` is the file the live contracts attach, and it is
    overwritten each cycle. The archive keeps one file per cycle so the images
    can be reviewed later instead of only the most recent one existing.
    """
    BANNER_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    ext = _sniff_extension(data)
    path = BANNER_ARCHIVE_DIR / f"banner_{stamp}{ext}"
    counter = 1
    while path.exists():
        path = BANNER_ARCHIVE_DIR / f"banner_{stamp}_{counter}{ext}"
        counter += 1
    path.write_bytes(data)
    logger.info("Banner archived to %s (%d bytes, %sx%s)", path, len(data),
                meta.get("w"), meta.get("h"))
    return str(path)


def fallback_banner_path() -> str:
    """Return the checked-in default banner, or "" for text-only publishing.

    This is the whole point of the degradation path: a cycle with no artwork is
    still a cycle that reaches the feed, so a missing default must resolve to
    text-only rather than an error.
    """
    try:
        if DEFAULT_BANNER_FILE.is_file():
            return str(DEFAULT_BANNER_FILE.resolve())
    except OSError as exc:
        logger.warning("Could not stat the default banner: %s", exc)
    return ""


async def generate_cycle_banner(strategy: Optional[Dict[str, Any]] = None) -> str:
    """Generate the shared cycle image, degrading to default artwork or "".

    Returns the path of a usable banner file, or "" when the cycle should run
    text-only. It NEVER returns None and never raises: an image is enrichment,
    and a Gemini outage must cost the artwork, not the post.
    """
    strategy = strategy if strategy is not None else load_strategy()
    # Only the fields that actually steer the artwork are sent. Dumping the
    # whole strategy JSON produced a ~1.8k char prompt whose newlines and
    # punctuation made the composer the single largest source of prompt loss.
    brief = " ".join(
        str(strategy.get(key, "")).strip()
        for key in ("project_name", "core_value_proposition", "target_audience")
    ).strip()
    prompt = (
        "Create and render one original 16:9 visual banner image for a social post. "
        "It should communicate a clean, premium feeling of a team freed from "
        "repetitive manual work. Use no logos, no interface screenshots, and no "
        "text or words anywhere in the image. Render the image itself, not a "
        "written description of one."
    )
    if brief:
        prompt += f" Keep the mood aligned with this: {brief}"
    engine = CDPEngine()
    try:
        if not await engine.connect(url_contains=GEMINI_URL_HINT):
            raise RuntimeError("could not attach to Gemini tab")
        # Image generation is the one step that must own the foreground. Chrome
        # throttles a hidden tab, and a backgrounded Gemini render can stall
        # until the wait times out with no image at all.
        await engine.bring_to_front()
        # Reuse a banner that is already on screen before asking for a second
        # one. A render that finishes after its cycle's ceiling is not garbage,
        # it is the cycle's own image, and re-prompting over it is what turned
        # one banner request into a stack of prompts with none of them saved.
        try:
            reused = await _harvest_existing_banner(engine)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Pre-flight banner harvest failed: %s", exc)
            reused = None
        if reused:
            image_bytes, meta = reused
            path = _write_current_banner(image_bytes)
            logger.info("Cycle banner saved to %s (%d bytes, reused from screen)",
                        path, len(image_bytes))
            _archive_banner(image_bytes, meta)
            return str(path)
        selector = "model-response img, [data-test-id='model-response'] img, main img"
        before_count = await _submit_fresh_prompt(engine, prompt, selector)
        if before_count is None:
            raise RuntimeError("could not submit the banner prompt")
        # Re-assert the foreground: starting a new chat can hand focus back to
        # the previously focused tab.
        await engine.bring_to_front()
        found = await _download_banner_image(engine, before_count)
        if not found:
            raise RuntimeError("Gemini did not render an extractable image")
        image_bytes, meta = found
        if not image_bytes:
            raise RuntimeError("banner download produced no bytes")
        path = _write_current_banner(image_bytes)
        logger.info("Cycle banner saved to %s (%d bytes)", path,
                    len(image_bytes))
        _archive_banner(image_bytes, meta)
        return str(path)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning("Cycle banner generation failed (%s) — degrading", exc)
        default = fallback_banner_path()
        if default:
            logger.warning("Using the default banner at %s", default)
        else:
            logger.warning(
                "No default banner on disk — publishing this cycle text-only"
            )
        return default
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
