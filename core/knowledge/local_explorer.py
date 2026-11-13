"""Deterministic local exploration for UI element resolution.

Implements RULE 3: query DOM via direct JS, pick largest viewport bbox,
click via real CDP mouse events, record anchor on success, LOCAL_SKIP + 15s
backoff on failure. Zero LLM calls.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from core.knowledge.platform_signatures import (
    INTENT_TEXTBOX,
    INTENT_PUBLISH_BUTTON,
    INTENT_COMMENT_BUTTON,
    LOCAL_BACKOFF_SEC,
    LOCAL_SKIP_REASON,
    build_probe_js,
    build_postclick_verify_js,
    RESCUE_INTENTS,
)
from core.knowledge.anchors import AnchorCache, record_working_anchor, best_selector

logger = logging.getLogger("BrowserClaw.local_explorer")


@dataclass
class LocalOutcome:
    """Result of a local exploration attempt."""
    status: str  # "RESOLVED" | "LOCAL_SKIP"
    intent: str
    selector: str = ""
    label: str = ""
    x: float = 0.0
    y: float = 0.0
    reason: str = ""
    cached: bool = False

    @property
    def ok(self) -> bool:
        return self.status == "RESOLVED"

    @property
    def skip(self) -> bool:
        return self.status == "LOCAL_SKIP"


async def explore_once(
    cdp: Any,
    intent: str,
    platform: str = "",
    use_anchor: bool = True,
    cache: Optional[AnchorCache] = None,
) -> LocalOutcome:
    """Single deterministic exploration attempt for `intent`.

    1. Try cached anchor first (if use_anchor).
    2. Query DOM via JS for candidates matching intent.
    3. Rank candidates by viewport area (largest first), hittability required.
    4. Try each candidate in order: real CDP mouse click, fallback JS click.
    5. Post-click verify per intent type.
    6. On success: record anchor, return RESOLVED.
    7. On all candidates exhausted: return LOCAL_SKIP.
    """
    from core.knowledge.anchors import AnchorCache
    intent = intent.upper()
    cache = cache or AnchorCache()

    # 1. Try cached anchor first (fast path)
    if use_anchor:
        cached_sel = cache.best_selector(intent, platform)
        if cached_sel:
            # Verify the cached selector still resolves to a hittable element
            probe = await _probe_cached(cdp, cached_sel, intent)
            if probe:
                logger.info("[LOCAL] cached anchor for %s on %s: %s",
                            intent, platform or "any", cached_sel)
                return LocalOutcome(
                    status="RESOLVED", intent=intent,
                    selector=cached_sel, label=probe.get("label", ""),
                    x=probe.get("x", 0), y=probe.get("y", 0),
                    reason="cached anchor verified", cached=True,
                )

    # 2. Query DOM for fresh candidates
    probe_js = build_probe_js(intent, platform)
    candidates: List[Dict]
    try:
        candidates = await cdp.eval_js(probe_js, timeout_sec=8.0)
    except Exception as exc:
        logger.warning("[LOCAL] probe failed for %s: %s", intent, exc)
        return LocalOutcome(
            status="LOCAL_SKIP", intent=intent,
            reason=f"probe error: {exc}",
        )

    if not isinstance(candidates, list) or not candidates:
        logger.info("[LOCAL_SKIP: Element not ready] intent=%s platform=%s reason=no_candidates",
                    intent, platform)
        return LocalOutcome(
            status="LOCAL_SKIP", intent=intent,
            reason="no hittable candidates in viewport",
        )

    # 3. Candidates already sorted by area desc from JS; try each
    for cand in candidates:
        selector = cand.get("selector", "")
        label = cand.get("label", "")
        cx = float(cand.get("x", 0))
        cy = float(cand.get("y", 0))
        if not selector:
            continue

        logger.debug("[LOCAL] trying candidate: %s at (%.0f, %.0f) area=%.0f label=%r",
                     selector, cx, cy, cand.get("area", 0), label)

        # 4. Click via real CDP mouse events (fallback to JS click)
        click_ok = await _click_point(cdp, cx, cy, selector)
        if not click_ok:
            logger.debug("[LOCAL] click dispatch failed for %s", selector)
            continue

        # 5. Post-click verify
        verify_js = build_postclick_verify_js(intent, selector)
        verified = False
        try:
            verified = bool(await cdp.eval_js(verify_js, timeout_sec=5.0))
        except Exception:
            pass

        if not verified:
            logger.debug("[LOCAL] post-click verify failed for %s", selector)
            continue

        # 6. Success: record anchor and return
        cache.record_working_anchor(intent, selector, platform)
        logger.info("[LOCAL] resolved %s on %s -> %s (area=%.0f)",
                    intent, platform or "any", selector, cand.get("area", 0))
        return LocalOutcome(
            status="RESOLVED", intent=intent,
            selector=selector, label=label, x=cx, y=cy,
            reason="clicked and verified",
        )

    # 7. All candidates exhausted
    logger.info("[LOCAL_SKIP: Element not ready] intent=%s platform=%s reason=all_candidates_failed",
                intent, platform)
    return LocalOutcome(
        status="LOCAL_SKIP", intent=intent,
        reason="all candidates failed click/verify",
    )


async def explore(
    cdp: Any,
    intent: str,
    platform: str = "",
    attempts: int = 2,
    backoff_sec: float = LOCAL_BACKOFF_SEC,
    sleep_fn: Optional[callable] = None,
    cache: Optional[AnchorCache] = None,
) -> LocalOutcome:
    """Deterministic exploration with bounded retries and backoff.

    Args:
        attempts: number of exploration rounds (default 2). Each round
            queries the DOM fresh (layout may have changed).
        backoff_sec: seconds to wait between rounds (default 15.0 from RULE 3).
        sleep_fn: optional async sleep override for tests (e.g. instant mock).
    """
    from core.knowledge.anchors import AnchorCache
    cache = cache or AnchorCache()
    if sleep_fn is None:
        sleep_fn = asyncio.sleep

    for attempt in range(attempts):
        outcome = await explore_once(cdp, intent, platform, use_anchor=(attempt == 0), cache=cache)
        if outcome.ok:
            return outcome
        if attempt < attempts - 1:
            logger.info("[LOCAL] backing off %.1fs before retry %d/%d for %s",
                        backoff_sec, attempt + 2, attempts, intent)
            await sleep_fn(backoff_sec)
    return outcome  # last LOCAL_SKIP


async def _probe_cached(cdp: Any, selector: str, intent: str) -> Optional[Dict]:
    """Verify a cached selector still points to a hittable element."""
    try:
        # Check existence, hittability, and in-viewport
        probe_js = (
            "(() => { const el = document.querySelector(" + json.dumps(selector) + "); "
            "if (!el) return null; "
            "const r = el.getBoundingClientRect(); "
            "if (r.width < 2 || r.height < 2) return null; "
            "const cx = r.left + r.width/2, cy = r.top + r.height/2; "
            "const hit = document.elementFromPoint(cx, cy); "
            "if (!hit || !(hit === el || el.contains(hit) || hit.contains(el))) return null; "
            "return {x: cx, y: cy, label: ((el.innerText || el.getAttribute('aria-label') || '').slice(0, 60))}; })()"
        )
        result = await cdp.eval_js(probe_js, timeout_sec=5.0)
        if isinstance(result, dict) and "x" in result:
            return result
    except Exception:
        pass
    return None


async def _click_point(cdp: Any, x: float, y: float, selector: str) -> bool:
    """Dispatch a real CDP mouse click at (x, y), fallback to JS click."""
    try:
        for method, params in [
            ("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y}),
            ("Input.dispatchMouseEvent",
             {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1}),
            ("Input.dispatchMouseEvent",
             {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1}),
        ]:
            await cdp.session._send_cmd(method, params)
        return True
    except Exception as exc:
        logger.warning("[LOCAL] native click on %s failed (%s); using JS click",
                       selector, exc)
        try:
            return bool(await cdp.eval_js(
                "(() => { const el = document.elementFromPoint("
                + json.dumps(x) + ", " + json.dumps(y) + "); "
                "if (!el) return false; el.click(); return true; })()",
                timeout_sec=5.0,
            ))
        except Exception:
            return False

# Need json for _probe_cached
import json