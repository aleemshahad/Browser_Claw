"""BrowserClaw V0.7 — Element Detector

Finds the mission target element in the REAL browser DOM and measures its
state. This replaces the weak global `[data-BrowserClaw-target]` checks in the
original adapter with a per-element, evidence-based scan.

Every feature the state encoder consumes has a documented source:
  - text_similarity    -> best fuzzy match of target text on candidate elements
  - aria_similarity    -> best fuzzy match of target ARIA label on candidates
  - element_count      -> number of candidates matching text OR aria
  - element_visible    -> candidate is shown, inside the viewport, not occluded
  - element_exists     -> at least one candidate exists in the DOM
  - element_type_match -> candidate tag matches the expected tag
  - page_loaded        -> document.readyState == complete and no loading overlay
  - page_changed       -> DOM MutationObserver flag on the test page
  - scroll_position    -> scrollY / (docHeight - winHeight)

NOTE: visibility measures the VIEWPORT (geometry + a hit-test against any
covering overlay), while clickability measures interactability (pointer
events, disabled, occlusion) independently of the scroll position. This
matches the frozen V0.6 brain's training semantics, where an element below
the fold is "clickable but not visible".
"""

import json
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional


@dataclass
class ElementEvidence:
    """Measured evidence about the mission target element."""
    target_text: str = ""
    target_aria: str = ""
    target_tag: str = ""
    best_text: str = ""
    best_aria: str = ""
    top_tags: List[str] = field(default_factory=list)
    candidate_count: int = 0
    text_match_count: int = 0
    aria_match_count: int = 0
    text_similarity: float = 0.0
    aria_similarity: float = 0.0
    element_visible: bool = False
    element_clickable: bool = False
    element_exists: bool = False
    element_type_match: float = 0.0            # 1.0 match, 0.5 no expectation, 0.0 mismatch
    page_loaded: bool = True
    page_changed: bool = False
    scroll_position: float = 0.0
    stale_error: bool = False
    not_clickable: bool = False
    raw_candidates: List[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["raw_candidates"] = self.raw_candidates[:5]
        return d


# JS embedded in the detector. Scans candidate elements and extracts the
# measurable properties used below. Returns JSON-serializable primitives.
# NOTE: written as plain statements (NOT an IIFE starting with "(function")
# because DrissionPage's run_js treats leading function expressions as
# definitions to call-with-args instead of expressions to evaluate.
_SCAN_JS_TEMPLATE = """
var targetText = __TT__;
var targetAria = __ARIA__;
var selectors = 'button, a, input, select, textarea, [role="button"]';
var els = document.querySelectorAll(selectors);
var out = [];
var vw = window.innerWidth, vh = window.innerHeight;
for (var i = 0; i < els.length; i++) {
    var el = els[i];
    var text = (el.innerText || el.value || '').replace(/\\s+/g, ' ').trim();
    var aria = (el.getAttribute('aria-label') || '').trim();
    if (targetText || targetAria) {
        var textHit = !targetText || text.toLowerCase().indexOf(targetText.toLowerCase()) !== -1;
        var ariaHit = !targetAria || aria.toLowerCase().indexOf(targetAria.toLowerCase()) !== -1;
        var hit = (targetText && textHit) || (targetAria && ariaHit);
        if (!hit) { continue; }
    }
    if (!targetText && !targetAria && !text) { continue; }
    var tag = (el.tagName || '').toLowerCase();
    var rect = el.getBoundingClientRect();
    var cs = window.getComputedStyle(el);
    var shown = rect.width > 0 && rect.height > 0 &&
        cs.display !== 'none' && cs.visibility !== 'hidden';
    var insideView = rect.top >= 0 && rect.left >= 0 &&
        rect.bottom <= vh && rect.right <= vw;
    var occluded = false;
    if (shown && insideView) {
        var cx = rect.left + Math.max(1, rect.width / 2);
        var cy = rect.top + Math.max(1, rect.height / 2);
        var topel = document.elementFromPoint(cx, cy);
        if (topel && topel !== el && !el.contains(topel)) { occluded = true; }
    }
    var visible = shown && insideView && !occluded;
    var clickable = shown && el.offsetParent !== null &&
        cs.pointerEvents !== 'none' && el.disabled !== true && !occluded;
    out.push({
        tag: tag,
        text: text.substring(0, 150),
        aria: aria.substring(0, 150),
        visible: visible,
        clickable: clickable,
        occluded: occluded,
        inDom: true
    });
}
var overlays = document.querySelectorAll('.loading-overlay');
var loading = false;
for (var j = 0; j < overlays.length; j++) {
    if (overlays[j].className.indexOf('hidden') === -1) { loading = true; }
}
var scrollY = window.scrollY || 0;
var docH = document.body.scrollHeight || 0;
var winH = window.innerHeight || 1;
var maxScroll = Math.max(1, docH - winH);
return {
    readyState: document.readyState,
    loading: loading,
    pageChanged: !!window.__nexus_page_changed,
    staleError: !!window.__nexus_stale,
    scrollPosition: Math.min(1.0, Math.max(0.0, scrollY / maxScroll)),
    candidates: out
};
"""


def _ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


class ElementDetector:
    """Measures target element state from the real DOM via a WebDriver."""

    def __init__(self, page):
        self.page = page
        self._pinned = None          # DrissionPage element held to detect staleness
        self._pinned_selector = None

    # --- scanning -------------------------------------------------------
    def scan(self, target_text: str = "", target_aria: str = "",
             target_tag: str = "") -> ElementEvidence:
        """Scan the DOM and produce ElementEvidence for the target."""
        js = (_SCAN_JS_TEMPLATE
              .replace("__TT__", json.dumps(target_text))
              .replace("__ARIA__", json.dumps(target_aria)))
        try:
            raw = self.page.run_js(js)
        except Exception:
            raw = None

        ev = ElementEvidence(
            target_text=target_text,
            target_aria=target_aria,
            target_tag=(target_tag or "").lower(),
        )
        candidates = (raw or {}).get("candidates", [])
        ev.raw_candidates = candidates
        ev.candidate_count = len(candidates)

        if raw:
            ev.page_loaded = (raw.get("readyState") == "complete" and not raw.get("loading"))
            ev.page_changed = bool(raw.get("pageChanged"))
            ev.stale_error = ev.stale_error or bool(raw.get("staleError"))
            ev.scroll_position = float(raw.get("scrollPosition") or 0.0)

        best_text_score, best_aria_score = 0.0, 0.0
        for c in candidates:
            s = _ratio(target_text, c.get("text", ""))
            a = _ratio(c.get("aria", ""), target_aria)
            if s > best_text_score:
                best_text_score = s
                ev.best_text = c.get("text", "")
            if a > best_aria_score:
                best_aria_score = a
                ev.best_aria = c.get("aria", "")
            if target_text and s >= 0.85:
                ev.text_match_count += 1
            if target_aria and a >= 0.85:
                ev.aria_match_count += 1
            if (target_text and s >= 0.85) or (target_aria and a >= 0.85):
                if c.get("visible"):
                    ev.element_visible = True
                if c.get("clickable"):
                    ev.element_clickable = True

        ev.text_similarity = round(best_text_score, 4)
        ev.aria_similarity = round(best_aria_score, 4)
        ev.element_exists = ev.candidate_count > 0

        if target_tag:
            ev.element_type_match = 1.0 if any(
                c.get("tag") == target_tag.lower() for c in candidates) else 0.0
            ev.top_tags = sorted({c.get("tag", "") for c in candidates})
        else:
            ev.element_type_match = 0.5
        ev.not_clickable = ev.element_exists and not ev.element_clickable
        return ev

    # --- staleness ------------------------------------------------------
    def pin(self, page, selector: str):
        """Hold a reference to an element so its staleness can be detected."""
        try:
            ele = page.ele(selector) if page else None
            self._pinned = ele
            self._pinned_selector = selector
        except Exception:
            self._pinned = None
            self._pinned_selector = selector

    def pin_element(self, ele):
        """Hold a DrissionPage element reference for staleness detection."""
        self._pinned = ele
        self._pinned_selector = getattr(ele, "location", None)

    def is_pinned_stale(self) -> bool:
        if self._pinned is None:
            return False
        try:
            return bool(getattr(self._pinned, "stale", False))
        except Exception:
            return False

    def clear_pin(self):
        self._pinned = None
        self._pinned_selector = None