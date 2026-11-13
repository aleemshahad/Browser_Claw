"""Autonomous CDP platform audit: session check, one-click onboarding, anchor mapping.

Attaches to the EXISTING Chrome instance on the debugger port (default 9222).
It never launches a browser, never uses Selenium, and drives every platform
through ONE reusable tab so a 4GB machine only pays for a single page.

Per platform the audit does three things:

1. Session audit.  A DOM probe classifies the session as AUTHENTICATED,
   ANON, or UNKNOWN using per-platform signed-in markers and login-form
   markers.  Nothing is clicked unless the probe says the session is not
   authenticated.
2. One-click onboarding (best effort).  When a session is ANON the auditor
   looks for a visible "Continue with Google" / "Sign in with Google" trigger
   (in-page button, [role=button], anchor, or a Google iframe rect clicked by
   coordinates), clicks it exactly once, follows a popup/same-tab redirect to
   accounts.google.com, picks the default account, and re-probes.  It never
   types a password and never solves an SMS/2FA challenge: those cases are
   logged as [MANUAL_AUTH_REQUIRED: <platform>] and the sweep moves on.
3. Anchor mapping.  When a session is AUTHENTICATED one JS evaluation maps
   the five operator-requested anchors (post_box_trigger, text_input,
   media_upload_btn, submit_button, group_search_input) using exact
   platform selectors first and the offline keyword vocabulary from
   core.knowledge.platform_signatures as the universal fallback.  Working
   selectors are persisted to config/ui_anchors_cache.json through the
   existing AnchorCache (so the local explorer picks them up too), and the
   authentication outcome is persisted to config/platform_status.json.

Run it with::

    python -m core.audit
    python -m core.audit --platforms facebook,x --no-onboard
"""

import argparse
import asyncio
import json
import logging
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from browser.cdp_engine import (
    CDPEngine,
    close_tab,
    find_page_target,
    list_page_targets,
    open_tab,
)
from core.knowledge.anchors import AnchorCache, DEFAULT_CACHE_PATH
from core.knowledge.platform_signatures import (
    PUBLISH_DISQUALIFIERS,
    PUBLISH_KEYWORDS,
    TEXTBOX_QUERY,
    TRIGGER_DISQUALIFIERS,
    TRIGGER_KEYWORDS,
)

logger = logging.getLogger("BrowserClaw.audit")

STATUS_PATH = Path("config/platform_status.json")

# Audit vocabulary: the five anchors the operator asked for, and the cache
# intent each one is recorded under. TEXTBOX / PUBLISH_BUTTON aliases are also
# written so core.knowledge.local_explorer's best_selector() picks these up.
ANCHOR_INTENTS: Dict[str, str] = {
    "post_box_trigger": "POST_BOX_TRIGGER",
    "text_input": "TEXTBOX",
    "media_upload_btn": "MEDIA_UPLOAD_BTN",
    "submit_button": "PUBLISH_BUTTON",
    "group_search_input": "GROUP_SEARCH_INPUT",
}
ALIAS_INTENTS: Dict[str, str] = {
    "text_input": "TEXT_INPUT",
    "submit_button": "SUBMIT_BUTTON",
}

# Known test-artifact selectors that older exploratory runs left in the real
# cache file.  The audit prunes them so the permanent cache holds only real
# selectors.
TEST_JUNK_SELECTORS = frozenset(
    {"small-btn", "bad-btn", "good-btn", "large-btn", "btn"})

# Ordered sweep. One tab visits these sequentially.
PLATFORMS: Dict[str, str] = {
    "facebook": "https://web.facebook.com/",
    "linkedin": "https://www.linkedin.com/feed/",
    "x": "https://x.com/home",
    "reddit": "https://www.reddit.com/",
    "medium": "https://medium.com/",
    "quora": "https://www.quora.com/",
}

# Per-platform DOM markers. auth_markers must be present for AUTHENTICATED;
# login_markers (visible only) force ANON. Exact anchor selectors are tried
# before the universal keyword fallback.
PLATFORM_SPECS: Dict[str, Dict[str, Any]] = {
    "facebook": {
        "auth_markers": [
            '[role="navigation"] [aria-label*="Your profile" i]',
            '[aria-label*="What\'s on your mind" i]',
            '[aria-label="Create a post"]',
            'a[aria-label="Home"][href="/"]',
        ],
        "login_markers": [
            'input[name="pass"]',
            '#login_form input[type="password"]',
            'input[type="password"]',
        ],
        "anchors": {
            "post_box_trigger": [
                '[aria-label^="Create a post"]',
                'div[role="button"][tabindex="0"]',
            ],
            "text_input": [
                'div[role="dialog"] [role="textbox"][contenteditable="true"]',
                'div[role="textbox"][contenteditable="true"]',
                'div[contenteditable="true"]',
            ],
            "media_upload_btn": ['input[type="file"][accept*="image" i]'],
            "submit_button": [
                'div[role="dialog"] div[aria-label="Post"][role="button"]',
                'div[role="dialog"] [aria-label="Post"]',
                'div[aria-label="Post"][role="button"]',
            ],
            "group_search_input": [
                'input[aria-label*="Search Facebook" i]',
                'input[placeholder*="Search Facebook" i]',
            ],
        },
    },
    "linkedin": {
        "auth_markers": [
            "#global-nav",
            ".global-nav__me",
            "img.global-nav__me-photo",
            'button[aria-label*="Me, add profile" i]',
        ],
        "login_markers": [
            'input[name="session_key"]',
            'input[type="password"]',
        ],
        "anchors": {
            "post_box_trigger": [
                'button.share-box-feed-entry__trigger',
                'button[aria-label*="Start a post" i]',
                'button[aria-label*="Share" i]',
            ],
            "text_input": [
                'div[role="dialog"] .ql-editor[contenteditable="true"]',
                'div[role="dialog"] [role="textbox"]',
            ],
            "media_upload_btn": [
                'input[type="file"][accept*="image" i]',
                'button[aria-label*="Add a photo" i]',
            ],
            "submit_button": [
                'div[role="dialog"] button[aria-label="Post"]',
                'button[aria-label="Post"]',
            ],
            "group_search_input": [
                'input[type="search"][aria-label*="Search" i]',
                'main input[type="search"]',
            ],
        },
    },
    "x": {
        "auth_markers": [
            '[data-testid="SideNav_NewTweet_Button"]',
            '[data-testid="AppTabBar_Home_Link"]',
            'a[data-testid="AppTabBar_Profile_Link"]',
        ],
        "login_markers": [
            'input[autocomplete="currentpassword"]',
            'input[type="password"]',
        ],
        "anchors": {
            "post_box_trigger": [
                '[data-testid="SideNav_NewTweet_Button"]',
                'a[data-testid="tweetTextarea_0"]',
            ],
            "text_input": [
                '[data-testid="tweetTextarea_0"]',
                'div[role="dialog"] [contenteditable="true"]',
            ],
            "media_upload_btn": [
                '[data-testid="fileInput"]',
                'input[type="file"][accept*="image" i]',
            ],
            "submit_button": [
                '[data-testid="tweetButton"]',
                '[data-testid="tweetButtonInline"]',
            ],
            "group_search_input": [
                'input[data-testid="SearchBox_Search_Input"]',
            ],
        },
    },
    "reddit": {
        "auth_markers": [
            '[data-testid="header-user-menu"]',
            'faceplate-tracker[noun="profile"]',
            'a[href*="/user/"][data-testid="user-drawer"]',
        ],
        "login_markers": [
            'button[data-testid="login-button"]',
            'a[href*="/login"]',
            'button[aria-label*="Log In" i]',
            'input[type="password"]',
        ],
        "anchors": {
            "post_box_trigger": [
                'button[data-testid="create-post-button-id"]',
                'a[href="/submit"]',
                'button[aria-label*="Create Post" i]',
            ],
            "media_upload_btn": ['input[type="file"]'],
            "group_search_input": [
                'input[type="search"][placeholder*="search" i]',
                'input[data-testid="search-input"]',
            ],
        },
    },
    "medium": {
        "auth_markers": [
            'a[href="/new-story"]',
            'a[href="/me/lists"]',
            '[data-testid="header-user-icon"]',
            'button[aria-label*="profile" i]',
        ],
        "login_markers": [
            'a[href*="/m/signin"]',
            'button[data-testid="header-signin-button"]',
            'input[type="password"]',
        ],
        "anchors": {
            "post_box_trigger": [
                'a[href="/new-story"]',
                'a[href="/new"]',
                'button[aria-label*="Write" i]',
            ],
            "media_upload_btn": ['input[type="file"]'],
            "group_search_input": [
                'input[type="search"]',
                'input[placeholder*="Search" i]',
            ],
        },
    },
    "quora": {
        "auth_markers": [
            'input[type="text"][placeholder*="Search Quora" i]',
            '[role="navigation"] img[src*="quora" i]',
            'img[src*="graph.facebook" i]',
        ],
        "login_markers": [
            'input[name="email"]',
            'input[type="password"]',
        ],
        "anchors": {
            "post_box_trigger": [
                '.q-box[role="button"]',
                'button[aria-label*="Create" i]',
            ],
            "media_upload_btn": ['input[type="file"]'],
            "group_search_input": [
                'input[type="text"][placeholder*="Search" i]',
            ],
        },
    },
}

GOOGLE_TRIGGER_HINTS: List[str] = [
    "continue with google", "sign in with google", "log in with google",
    "login with google", "google",
]

ONBOARDING_DISMISS_LABELS: List[str] = [
    "continue", "done", "skip", "not now", "start exploring",
    "accept all cookies", "allow all cookies", "i agree", "got it",
]

OAUTH_CONSENT_LABELS: List[str] = ("continue", "allow", "accept", "yes")

# Manual-intervention markers the operator is told about verbatim.
MANUAL_PREFIX = "[MANUAL_AUTH_REQUIRED"


# ---------------------------------------------------------------------------
# Pure JS builders (unit-testable without a browser)
# ---------------------------------------------------------------------------

def build_auth_probe_js(platform: str) -> str:
    """Return JS that classifies the current page's auth state.

    Evaluates to {status: "AUTHENTICATED"|"ANON"|"UNKNOWN",
                  evidence: str, url: str}.
    A visible login form always wins: some logged-in pages keep a hidden
    password node around for a dormant login dialog.
    """
    spec = PLATFORM_SPECS[platform]
    auth_js = json.dumps(list(spec["auth_markers"]))
    login_js = json.dumps(list(spec["login_markers"]))
    return (
        "(() => { "
        "const auth = " + auth_js + "; "
        "const login = " + login_js + "; "
        "const vis = (sel) => { "
        "  try { const el = document.querySelector(sel); "
        "  if (!el) return null; "
        "  const r = el.getBoundingClientRect(); "
        "  if (r.width < 1 || r.height < 1) return null; "
        "  return sel; } catch (e) { return null; } }; "
        "for (const sel of login) { const hit = vis(sel); "
        "  if (hit) return {status: 'ANON', evidence: 'login form: ' + hit, "
        "                   url: location.href}; } "
        "for (const sel of auth) { const hit = vis(sel); "
        "  if (hit) return {status: 'AUTHENTICATED', "
        "                   evidence: 'marker: ' + hit, url: location.href}; } "
        "return {status: 'UNKNOWN', evidence: 'no marker, no login form', "
        "        url: location.href}; "
        "})()"
    )


def build_google_trigger_js() -> str:
    """Return JS that finds a Google sign-in trigger (button/anchor/iframe).

    Evaluates to {x, y, label} for the best visible, hittable candidate, or
    null.  Cross-origin Google Identity iframes cannot be inspected from the
    page context, but an Input event at their viewport coordinates still
    lands inside them, so the iframe rect itself is the click target.
    """
    hints = json.dumps(GOOGLE_TRIGGER_HINTS)
    return (
        "(() => { "
        "const hints = " + hints + "; "
        "const visRect = (el) => { const r = el.getBoundingClientRect(); "
        "  if (r.width < 8 || r.height < 8) return null; "
        "  if (r.bottom < 0 || r.right < 0 || r.top > window.innerHeight "
        "      || r.left > window.innerWidth) return null; return r; }; "
        "const hit = (r) => { const el = document.elementFromPoint("
        "  r.left + r.width / 2, r.top + r.height / 2); return !!el; }; "
        "const nodes = Array.from(document.querySelectorAll("
        "  'button, a, [role=\"button\"], input[type=\"button\"]')); "
        "for (const el of nodes) { "
        "  const text = ((el.innerText || '') + ' ' + "
        "    (el.getAttribute('aria-label') || '')).toLowerCase().trim(); "
        "  if (!text || !hints.some(h => text.includes(h))) continue; "
        "  const r = visRect(el); if (!r) continue; "
        "  if (!hit(r)) continue; "
        "  el.scrollIntoView({block: 'center'}); "
        "  const rr = el.getBoundingClientRect(); "
        "  return {x: rr.left + rr.width / 2, y: rr.top + rr.height / 2, "
        "          label: text.slice(0, 60)}; "
        "} "
        "const frames = Array.from(document.querySelectorAll('iframe')); "
        "for (const f of frames) { "
        "  const src = (f.getAttribute('src') || '').toLowerCase(); "
        "  if (!src.includes('accounts.google.com') "
        "      && !src.includes('google.com/o/oauth')) continue; "
        "  const r = visRect(f); if (!r) continue; "
        "  return {x: r.left + r.width / 2, y: r.top + r.height / 2, "
        "          label: 'google-iframe'}; "
        "} "
        "return null; "
        "})()"
    )


def build_account_chooser_js() -> str:
    """Return JS for the accounts.google.com chooser page.

    Evaluates to {x, y, label} of the first account row, {password: true}
    when a password challenge is showing (never touched), or null.
    """
    return (
        "(() => { "
        "if (document.querySelector('input[type=\"password\"]')) "
        "  return {password: true}; "
        "const rows = Array.from(document.querySelectorAll("
        "  'div[data-identifier], li[data-identifier], "
        "   div[role=\"link\"][data-id]')); "
        "for (const el of rows) { "
        "  const r = el.getBoundingClientRect(); "
        "  if (r.width < 8 || r.height < 8) continue; "
        "  el.scrollIntoView({block: 'center'}); "
        "  const rr = el.getBoundingClientRect(); "
        "  return {x: rr.left + rr.width / 2, y: rr.top + rr.height / 2, "
        "          label: (el.getAttribute('data-identifier') || "
        "                  'account-row').slice(0, 60)}; "
        "} "
        "return null; "
        "})()"
    )


def build_label_click_js(labels: List[str]) -> str:
    """Return JS that finds the best visible button/anchor matching `labels`.

    Evaluates to {x, y, label} or null.  Used for OAuth consent 'Continue'
    and for dismissing fresh-account onboarding popups.
    """
    return (
        "(() => { "
        "const want = " + json.dumps([s.lower() for s in labels]) + "; "
        "const nodes = Array.from(document.querySelectorAll("
        "  'button, a, [role=\"button\"]')); "
        "let best = null, bestArea = Infinity; "
        "for (const el of nodes) { "
        "  const t = (el.innerText || el.getAttribute('aria-label') || '')"
        ".toLowerCase().trim(); "
        "  if (!t || !want.some(w => t === w)) continue; "
        "  const b = el.closest('button') || el; "
        "  if (b.disabled || b.getAttribute('aria-disabled') === 'true') "
        "    continue; "
        "  const r = b.getBoundingClientRect(); "
        "  if (r.width < 8 || r.height < 8) continue; "
        "  if (r.bottom < 0 || r.top > window.innerHeight || r.right < 0 "
        "      || r.left > window.innerWidth) continue; "
        "  const area = r.width * r.height; "
        "  if (area < bestArea) { bestArea = area; best = {el: b, r: r}; } "
        "} "
        "if (!best) return null; "
        "best.el.scrollIntoView({block: 'center'}); "
        "const rr = best.el.getBoundingClientRect(); "
        "return {x: rr.left + rr.width / 2, y: rr.top + rr.height / 2, "
        "        label: (best.el.innerText || '').trim().slice(0, 60)}; "
        "})()"
    )


def build_anchor_probe_js(platform: str) -> str:
    """Return JS that maps the five operator-requested anchors in one eval.

    Evaluates to {role: {found, selector, label, tag, source}} where source is
    "exact" (platform selector table) or "keyword" (offline vocabulary).
    """
    spec = PLATFORM_SPECS[platform].get("anchors", {})
    path_of = (
        "const pathOf = (n) => { "
        "  let p = [], d = 0; "
        "  while (n && n.nodeType === 1 && d < 5) { "
        "    let s = n.tagName.toLowerCase(); "
        "    const tid = n.getAttribute && n.getAttribute('data-testid'); "
        "    if (tid) { p.unshift(s + '[data-testid=\"' + tid + '\"]'); break; } "
        "    const role = n.getAttribute && n.getAttribute('role'); "
        "    if (role) s += '[role=\"' + role + '\"]'; "
        "    const al = n.getAttribute && n.getAttribute('aria-label'); "
        "    if (al && al.length < 60) s += '[aria-label=\"' + al + '\"]'; "
        "    const nm = n.getAttribute && n.getAttribute('name'); "
        "    if (nm && nm.length < 40) s += '[name=\"' + nm + '\"]'; "
        "    p.unshift(s); n = n.parentElement; d++; "
        "  } "
        "  return p.join(' > '); "
        "};"
    )
    return (
        "(() => { try { " + path_of + " "
        "const exact = " + json.dumps(spec) + "; "
        "const triggerWords = " + json.dumps(list(TRIGGER_KEYWORDS)) + "; "
        "const triggerBanned = " + json.dumps(list(TRIGGER_DISQUALIFIERS)) + "; "
        "const publishWords = " + json.dumps(list(PUBLISH_KEYWORDS)) + "; "
        "const publishBanned = " + json.dumps(list(PUBLISH_DISQUALIFIERS)) + "; "
        "const boxQuery = " + json.dumps(TEXTBOX_QUERY) + "; "
        "const visible = (el) => { const r = el.getBoundingClientRect(); "
        "  return r.width >= 2 && r.height >= 2 "
        "    && !(r.bottom < 0 || r.right < 0 "
        "         || r.top > window.innerHeight || r.left > window.innerWidth); }; "
        "const hittable = (el) => { const r = el.getBoundingClientRect(); "
        "  const hit = document.elementFromPoint("
        "    r.left + r.width / 2, r.top + r.height / 2); "
        "  return !!(hit && (hit === el || el.contains(hit) || hit.contains(el))); }; "
        "const pack = (el, source) => { if (!el) return {found: false}; "
        "  const r = el.getBoundingClientRect(); "
        "  return {found: true, selector: pathOf(el), "
        "          label: ((el.innerText || el.getAttribute('aria-label') || '')"
        ".replace(/\\s+/g, ' ').trim().slice(0, 60)), "
        "          tag: el.tagName.toLowerCase(), area: r.width * r.height, "
        "          source: source}; }; "
        "const tryExact = (role, requireVisible) => { "
        "  const sels = exact[role] || []; "
        "  for (const sel of sels) { "
        "    let el = null; "
        "    try { el = document.querySelector(sel); } catch (e) {} "
        "    if (!el) continue; "
        "    if (requireVisible && !visible(el)) continue; "
        "    if (requireVisible && !hittable(el)) continue; "
        "    return el; "
        "  } "
        "  return null; "
        "}; "
        "const scan = (selectors, words, banned, minArea) => { "
        "  const nodes = Array.from(document.querySelectorAll(selectors)); "
        "  let best = null, bestArea = 0; "
        "  for (const el of nodes) { "
        "    if (!visible(el)) continue; "
        "    const r = el.getBoundingClientRect(); "
        "    const area = r.width * r.height; "
        "    if (area < minArea || area <= bestArea) continue; "
        "    const text = ((el.innerText || '') + ' ' + "
        "      (el.getAttribute('aria-label') || '') + ' ' + "
        "      (el.getAttribute('data-testid') || '')).toLowerCase(); "
        "    if (banned.length && banned.some(b => text.includes(b))) continue; "
        "    if (!words.some(w => text.includes(w))) continue; "
        "    if (!hittable(el)) continue; "
        "    best = el; bestArea = area; "
        "  } "
        "  return best; "
        "}; "
        "const out = {}; "
        "out.post_box_trigger = pack(tryExact('post_box_trigger', true) "
        "  || scan('[role=\"button\"], button, a', triggerWords, "
        "          triggerBanned, 50), "
        "  tryExact('post_box_trigger', true) ? 'exact' : 'keyword'); "
        "out.text_input = pack(tryExact('text_input', true) "
        "  || scan(boxQuery, [], [], 50), "
        "  tryExact('text_input', true) ? 'exact' : 'keyword'); "
        "/* File inputs are usually display:none but are the real upload "
        "surface, so visibility is not required for this one. */ "
        "let upload = null, uploadSource = 'none'; "
        "upload = tryExact('media_upload_btn', false); "
        "if (upload) uploadSource = 'exact'; "
        "if (!upload) { "
        "  try { upload = document.querySelector('input[type=\"file\"]'); } "
        "  catch (e) {} "
        "  if (upload) uploadSource = 'keyword'; "
        "} "
        "if (!upload) { "
        "  upload = scan('[role=\"button\"], button', "
        "    ['photo', 'media', 'image', 'upload', 'attach', 'camera'], "
        "    [], 20); "
        "  if (upload) uploadSource = 'keyword'; "
        "} "
        "out.media_upload_btn = pack(upload, uploadSource); "
        "out.submit_button = pack(tryExact('submit_button', true) "
        "  || scan('[role=\"button\"], button', publishWords, publishBanned, 20), "
        "  tryExact('submit_button', true) ? 'exact' : 'keyword'); "
        "out.group_search_input = pack(tryExact('group_search_input', true) "
        "  || scan('input[type=\"search\"], input[placeholder*=\"search\" i], "
        "          input[aria-label*=\"search\" i]', [], [], 50), "
        "  tryExact('group_search_input', true) ? 'exact' : 'keyword'); "
        "return out; "
        "} catch (e) { return {error: String(e)}; } })()"
    )


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def load_status(path: Path = STATUS_PATH) -> Dict[str, Any]:
    """Load config/platform_status.json fail-soft (missing/corrupt -> {})."""
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("platform_status unreadable (%s); starting empty", exc)
        return {}


def save_status(data: Dict[str, Any], path: Path = STATUS_PATH) -> bool:
    """Atomically persist platform status, BOM-free UTF-8."""
    p = Path(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=p.parent, delete=False,
            suffix=".tmp",
        ) as tmp:
            json.dump(data, tmp, indent=2, ensure_ascii=False)
            tmp.write("\n")
            tmp_name = tmp.name
        os.replace(tmp_name, p)
        return True
    except OSError as exc:
        logger.error("Failed to save platform status: %s", exc)
        return False


def prune_test_junk(cache: AnchorCache) -> int:
    """Drop known test-artifact selectors from the permanent cache.

    An older exploratory run wrote selectors like "bad-btn" into the real
    config file.  A permanent cache that the runner trusts must not contain
    them.  Returns the number of entries removed.
    """
    removed = 0
    changed = False
    for intent, entries in list(cache._data.items()):
        kept = [e for e in entries
                if e.get("selector") not in TEST_JUNK_SELECTORS]
        if len(kept) != len(entries):
            removed += len(entries) - len(kept)
            cache._data[intent] = kept
            changed = True
    if changed:
        cache._save_atomic()
        logger.info("Pruned %d test-artifact anchor entries", removed)
    return removed


def record_anchor(cache: AnchorCache, intent: str, selector: str,
                  platform: str) -> bool:
    """Record a selector unless the cache already holds it for this platform."""
    if not selector:
        return False
    if cache.best_selector(intent, platform) == selector:
        return False
    return cache.record_working_anchor(intent, selector, platform)


# ---------------------------------------------------------------------------
# The auditor
# ---------------------------------------------------------------------------

class PlatformAuditor:
    """Drives the session-audit -> onboarding -> anchor-map loop per platform.

    `cdp` is a connected CDPEngine attached to the ONE reusable tab.  The
    auditor navigates that tab between platforms; it never opens a second
    content tab.  The only extra target it may touch is a Google OAuth popup
    that its own click created, and that popup is closed again.
    """

    def __init__(self, cdp: CDPEngine, cache: Optional[AnchorCache] = None,
                 status_path: Path = STATUS_PATH, onboard: bool = True,
                 popup_wait_sec: float = 15.0, poll_sec: float = 2.0,
                 policy: Any = None):
        self.cdp = cdp
        self.cache = cache if cache is not None else AnchorCache(DEFAULT_CACHE_PATH)
        self.status_path = Path(status_path)
        self.onboard = onboard
        self.popup_wait_sec = popup_wait_sec
        # Poll cadence for OAuth/onboarding waits. Tests shrink this to ~0.
        self.poll_sec = poll_sec
        # Policy for the one reversible click this module makes (opening the
        # composer to map its scoped anchors). None means permissive-by-
        # default Policy(); run_audit() threads the real control-file policy.
        self.policy = policy
        self.status: Dict[str, Any] = load_status(self.status_path)

    # -- low-level helpers -------------------------------------------------

    async def _click_xy(self, point: Dict[str, Any], label: str) -> bool:
        """Click viewport coordinates with real CDP mouse events."""
        try:
            x, y = point["x"], point["y"]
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
                await self.cdp.session._send_cmd(method, params)
            logger.info("Clicked %s at (%d, %d)", label, int(x), int(y))
            return True
        except Exception as exc:
            logger.warning("Coordinate click failed (%s): %s", label, exc)
            return False

    async def _probe_auth(self, platform: str) -> Dict[str, Any]:
        result = await self.cdp.eval_js(
            build_auth_probe_js(platform), timeout_sec=10.0)
        if not isinstance(result, dict):
            return {"status": "UNKNOWN", "evidence": "probe returned nothing",
                    "url": ""}
        return result

    # -- onboarding ---------------------------------------------------------

    async def _handle_google_page(self, platform: str) -> bool:
        """Handle an accounts.google.com page on the attached session.

        Picks the default account row when the chooser is showing.  Returns
        True when a password/2FA challenge was hit (caller logs the manual
        marker), False otherwise.
        """
        for _ in range(4):
            await asyncio.sleep(self.poll_sec)
            info = await self.cdp.eval_js(
                "({url: location.href, host: location.host})",
                timeout_sec=8.0)
            host = str((info or {}).get("host", ""))
            if "accounts.google.com" not in host:
                return False
            result = await self.cdp.eval_js(
                build_account_chooser_js(), timeout_sec=8.0)
            if isinstance(result, dict) and result.get("password"):
                logger.warning("%s: Google password challenge; never typing "
                               "credentials", platform)
                return True
            if isinstance(result, dict) and "x" in result:
                if not await self._click_xy(result, f"google-account:{result.get('label', '')}"):
                    return True
                await asyncio.sleep(self.poll_sec)
                continue
            consent = await self.cdp.eval_js(
                build_label_click_js(list(OAUTH_CONSENT_LABELS)),
                timeout_sec=8.0)
            if isinstance(consent, dict) and "x" in consent:
                logger.info("OAuth consent click: %s", consent.get("label"))
                await self._click_xy(consent, "oauth-consent")
                await asyncio.sleep(self.poll_sec)
        return False

    async def _follow_oauth(self, platform: str,
                            before_ids: List[str]) -> Optional[str]:
        """Wait for and drive the Google popup the sign-in click created.

        Returns "manual_required" on password/2FA, "handled" when the popup
        was processed, or None when no popup appeared (same-tab flow).
        """
        deadline = time.monotonic() + self.popup_wait_sec
        popup = None
        while time.monotonic() < deadline:
            await asyncio.sleep(min(self.poll_sec, 1.0))
            for t in list_page_targets():
                tid = t.get("id", "")
                if tid and tid not in before_ids:
                    url = str(t.get("url", "")).lower()
                    if "google" in url or "oauth" in url:
                        popup = t
                        break
            if popup:
                break
        if not popup:
            return None
        logger.info("Google OAuth popup opened: %s",
                    str(popup.get("url", ""))[:80])
        main_engine = self.cdp
        fresh: Optional[CDPEngine] = None
        try:
            fresh = CDPEngine(host=main_engine.host, port=main_engine.port)
            if not await fresh.connect(target=popup):
                return "handled"
            self.cdp = fresh
            manual = await self._handle_google_page(platform)
            return "manual_required" if manual else "handled"
        finally:
            # Restore the main tab session and close the popup we created.
            self.cdp = main_engine
            if fresh is not None and fresh is not main_engine:
                try:
                    await fresh.close()
                except Exception:
                    pass
            close_tab(popup.get("id", ""))

    async def _dismiss_onboarding(self) -> None:
        """Best-effort dismissal of fresh-account popups (max 3 clicks)."""
        for _ in range(3):
            point = await self.cdp.eval_js(
                build_label_click_js(ONBOARDING_DISMISS_LABELS),
                timeout_sec=8.0)
            if not isinstance(point, dict) or "x" not in point:
                return
            logger.info("Dismissing onboarding popup: %s",
                        point.get("label", ""))
            if not await self._click_xy(point, "onboard-dismiss"):
                return
            await asyncio.sleep(self.poll_sec)

    async def _attempt_onboarding(self, platform: str) -> str:
        """One-click Google sign-in attempt.  Returns the auth_method label."""
        before_ids = [t.get("id", "") for t in list_page_targets()]
        try:
            await self.cdp.bring_to_front()
        except Exception:
            pass
        # SSO buttons render late and often sit below the fold on login
        # pages. Scroll once, then retry the trigger probe a few times.
        await self.cdp.eval_js(
            "window.scrollTo(0, document.body.scrollHeight)", timeout_sec=5.0)
        point = None
        for attempt in range(3):
            point = await self.cdp.eval_js(build_google_trigger_js(),
                                           timeout_sec=8.0)
            if isinstance(point, dict) and "x" in point:
                break
            await asyncio.sleep(self.poll_sec)
        if not isinstance(point, dict) or "x" not in point:
            logger.info("%s: no visible Google sign-in trigger found", platform)
            return "none"
        if not await self._click_xy(point, f"google-trigger:{point.get('label', '')}"):
            return "none"
        # Same-tab redirect (some platforms navigate instead of popping up).
        # True here means a password/2FA challenge appeared on the main tab.
        same_tab_manual = await self._handle_google_page(platform)
        outcome = await self._follow_oauth(platform, before_ids)
        await asyncio.sleep(self.poll_sec)
        probe = await self._probe_auth(platform)
        if probe.get("status") == "AUTHENTICATED":
            await self._dismiss_onboarding()
            return "google_oauth"
        if same_tab_manual or outcome == "manual_required":
            return "manual_required"
        return "none"

    # -- anchor mapping -----------------------------------------------------

    async def _probe_anchors(self, platform: str) -> Dict[str, Any]:
        """One DOM evaluation of the five anchors. Returns role -> entry."""
        result = await self.cdp.eval_js(
            build_anchor_probe_js(platform), timeout_sec=15.0)
        if isinstance(result, dict) and result.get("error"):
            logger.error("%s anchor probe raised in-page: %s",
                         platform, result["error"])
            return {}
        if not isinstance(result, dict):
            logger.warning("%s anchor probe returned no data "
                           "(renderer busy or eval failed)", platform)
            return {}
        mapped: Dict[str, Any] = {}
        for role in ANCHOR_INTENTS:
            entry = result.get(role) or {}
            selector = str(entry.get("selector", "") or "")
            found = bool(entry.get("found")) and bool(selector)
            mapped[role] = {
                "found": found,
                "selector": selector,
                "label": entry.get("label", ""),
                "source": entry.get("source", ""),
            }
        return mapped

    async def _map_anchors(self, platform: str) -> Dict[str, Any]:
        """Map anchors at rest, then (if needed) with the composer open.

        text_input / submit_button / and on some platforms media only exist
        inside the open composer. When the at-rest pass misses text_input but
        found the composer trigger, the trigger is clicked (reversible, gated
        by policy like every other click in this project), the composer-state
        anchors are captured, and Escape closes the composer again. Nothing
        is typed and nothing is published.
        """
        merged = await self._probe_anchors(platform)
        if not merged.get("text_input", {}).get("found"):
            trigger = (merged.get("post_box_trigger") or {}).get("selector")
            if trigger:
                decision = self.policy.decide("ENSURE_COMPOSER") \
                    if self.policy is not None else None
                if decision is None or decision.decision == "ALLOW":
                    merged = await self._map_with_composer_open(
                        platform, trigger, merged)
                else:
                    logger.info("%s: policy %s — not opening the composer "
                                "for anchor mapping", platform,
                                decision.reason)
        for role, intent in ANCHOR_INTENTS.items():
            entry = merged.get(role) or {}
            if entry.get("found"):
                record_anchor(self.cache, intent, entry["selector"], platform)
                alias = ALIAS_INTENTS.get(role)
                if alias:
                    record_anchor(self.cache, alias, entry["selector"],
                                  platform)
                logger.info("%s anchor %s -> %s (%s)", platform, role,
                            entry["selector"][:80], entry.get("source", ""))
            else:
                logger.warning("%s anchor %s: not found on page", platform,
                               role)
        return merged

    async def _map_with_composer_open(self, platform: str, trigger: str,
                                      rest: Dict[str, Any]) -> Dict[str, Any]:
        """Click the cached composer trigger, re-probe, then press Escape."""
        if not await self.cdp.click(trigger):
            logger.warning("%s: could not click composer trigger %s",
                           platform, trigger[:60])
            return rest
        opened: Dict[str, Any] = {}
        # Facebook's trigger navigates to the full-page /post/create composer,
        # which can take longer than a dialog to render its textbox.
        attempts = max(3, int(12.0 / max(self.poll_sec, 0.25)))
        for _ in range(attempts):
            await asyncio.sleep(self.poll_sec)
            opened = await self._probe_anchors(platform)
            if opened.get("text_input", {}).get("found"):
                break
        if opened.get("text_input", {}).get("found"):
            logger.info("%s: composer opened — mapping composer-scoped "
                        "anchors", platform)
            for role in ("text_input", "media_upload_btn", "submit_button"):
                if opened.get(role, {}).get("found"):
                    rest[role] = opened[role]
        else:
            logger.warning("%s: composer did not open for anchor mapping",
                           platform)
        try:
            await self.cdp.press_key("Escape")
        except Exception as exc:
            logger.warning("%s: could not close composer with Escape: %s",
                           platform, exc)
        await asyncio.sleep(self.poll_sec)
        return rest

    # -- per-platform driver -------------------------------------------------

    async def _reset_tab(self) -> None:
        """Abort whatever is loading by navigating straight to about:blank.

        CDPEngine.navigate() polls for body content, which about:blank never
        produces, so the raw Page.navigate command is used here on purpose:
        its whole job is to stop the previous load as fast as possible.
        """
        try:
            await self.cdp.session._send_cmd("Page.navigate",
                                             {"url": "about:blank"})
        except Exception as exc:
            logger.debug("about:blank reset did not return cleanly: %s", exc)
        await asyncio.sleep(self.poll_sec)

    async def audit_platform(self, platform: str, url: str) -> Dict[str, Any]:
        logger.info("=== AUDIT %s (%s) ===", platform, url)
        domain = url.split("/")[2]
        current = await self.cdp.get_page_url()
        if domain in str(current):
            logger.info("%s: tab already on %s — probing without a reload",
                        platform, domain)
        else:
            # One reset + navigate, then a second full attempt: a renderer
            # left busy by the previous platform sometimes needs the abort
            # twice before a heavy page like facebook.com gets a clean start.
            loaded = False
            for attempt in range(2):
                await self._reset_tab()
                try:
                    await self.cdp.bring_to_front()
                except Exception:
                    pass
                loaded = await self.cdp.navigate(url, wait_sec=2.0,
                                                 load_timeout=60.0)
                if loaded:
                    break
                logger.warning("%s: navigation attempt %d failed; retrying",
                               platform, attempt + 1)
            if not loaded:
                record = {"platform": platform,
                          "auth_status": "UNREACHABLE",
                          "auth_method": "none", "anchors_mapped": False,
                          "evidence": "navigation failed"}
                self._persist(platform, record)
                return record
        probe = await self._probe_auth(platform)
        # Settle window: SPAs render their real chrome (login forms, signed-in
        # markers) a beat after the body text appears. UNKNOWN gets one
        # re-probe before any onboarding decision is made.
        if probe.get("status") == "UNKNOWN":
            await asyncio.sleep(self.poll_sec * 2)
            probe = await self._probe_auth(platform)
        status = probe.get("status", "UNKNOWN")
        evidence = probe.get("evidence", "")
        logger.info("%s auth probe: %s (%s)", platform, status, evidence)
        auth_method = "existing_session"
        if status != "AUTHENTICATED" and self.onboard:
            auth_method = await self._attempt_onboarding(platform)
            probe = await self._probe_auth(platform)
            status = probe.get("status", "UNKNOWN")
            evidence = probe.get("evidence", "")
            logger.info("%s post-onboard probe: %s (%s) method=%s",
                        platform, status, evidence, auth_method)
        anchors: Dict[str, Any] = {}
        if status == "AUTHENTICATED":
            anchors = await self._map_anchors(platform)
        record = {
            "platform": platform,
            "auth_status": status,
            "auth_method": auth_method,
            "anchors_mapped": bool(anchors) and any(
                a.get("found") for a in anchors.values()),
            "evidence": evidence,
            "url": probe.get("url", url),
            "anchors": anchors,
            "audited_at": datetime.now(timezone.utc).isoformat(),
        }
        if auth_method == "manual_required":
            logger.warning("%s: %s]", MANUAL_PREFIX, platform)
        if status != "AUTHENTICATED":
            logger.warning("%s: anchors not mapped (session not "
                           "authenticated)", platform)
        self._persist(platform, record)
        return record

    def _persist(self, platform: str, record: Dict[str, Any]) -> None:
        self.status[platform] = record
        self.status["_meta"] = {
            "last_audit": datetime.now(timezone.utc).isoformat(),
            "source": "core.audit",
            "chrome": f"{self.cdp.host}:{self.cdp.port}",
        }
        save_status(self.status, self.status_path)

    # -- sweep driver ---------------------------------------------------------

    async def run(self, platforms: Optional[List[str]] = None) -> Dict[str, Any]:
        names = platforms or list(PLATFORMS.keys())
        results: Dict[str, Any] = {}
        prune_test_junk(self.cache)
        for name in names:
            if name not in PLATFORMS:
                logger.warning("Unknown platform %r — skipping", name)
                continue
            try:
                results[name] = await self.audit_platform(name, PLATFORMS[name])
            except Exception as exc:
                logger.error("%s audit crashed: %s", name, exc)
                record = {"platform": name, "auth_status": "ERROR",
                          "auth_method": "none", "anchors_mapped": False,
                          "evidence": str(exc)[:200]}
                self._persist(name, record)
                results[name] = record
            await asyncio.sleep(1.0)
        self._print_summary(results)
        return results

    @staticmethod
    def _print_summary(results: Dict[str, Any]) -> None:
        logger.info("=== AUDIT SUMMARY ===")
        for name, rec in results.items():
            anchors = rec.get("anchors") or {}
            found = sum(1 for a in anchors.values() if a.get("found"))
            logger.info(
                "%-9s %-14s method=%-16s anchors=%d/%d  %s",
                name, rec.get("auth_status", "?"),
                rec.get("auth_method", "?"), found,
                len(ANCHOR_INTENTS), rec.get("evidence", "")[:60],
            )


# ---------------------------------------------------------------------------
# Tab acquisition (reuse first; open at most one tab, and only if none exists)
# ---------------------------------------------------------------------------

def acquire_social_tab(platforms: Optional[Dict[str, str]] = None) -> Optional[Dict[str, Any]]:
    """Return an existing page tab suitable for the audit sweep.

    Prefers a tab already on one of the target platforms (that is the
    reusable social tab from a v09 run), then any non-Gemini page tab, and
    only opens a fresh tab when the browser has nothing at all to reuse.
    """
    plat = platforms or PLATFORMS
    targets = list_page_targets()
    for needle in plat.values():
        host = needle.split("/")[2]
        for t in targets:
            if host in str(t.get("url", "")):
                return t
    for t in targets:
        url = str(t.get("url", "")).lower()
        if "gemini.google.com" in url or "chrome://" in url:
            continue
        if t.get("ws_url"):
            return t
    if targets:
        # Reuse the first real page tab rather than growing the tab count.
        for t in targets:
            if t.get("ws_url"):
                return t
    logger.warning("No reusable tab found — opening one for %s",
                   next(iter(plat.values())))
    url = next(iter(plat.values()))
    if open_tab(url):
        for t in list_page_targets():
            if url.split("/")[2] in str(t.get("url", "")):
                return t
    return None


async def run_audit(platforms: Optional[List[str]] = None,
                    onboard: bool = True,
                    status_path: Path = STATUS_PATH,
                    cache_path: Path = DEFAULT_CACHE_PATH) -> Dict[str, Any]:
    """Entry point: attach to one existing tab and sweep the platforms."""
    target = acquire_social_tab()
    if not target:
        raise RuntimeError(
            "No CDP page tab available on this Chrome instance; "
            "cannot audit without a tab to drive.")
    cdp = CDPEngine()
    if not await cdp.connect(target=target):
        raise RuntimeError("Could not attach CDP session to the reusable tab")
    try:
        # The composer-open click is REVERSIBLE; use the real control-file
        # policy when it loads, else a permissive default Policy.
        policy = None
        try:
            from core.control_loader import load_browserclaw_control
            from core.policy import policy_from_control
            policy = policy_from_control(load_browserclaw_control())
        except Exception as exc:
            logger.warning("Could not load control policy (%s); using "
                           "default Policy for the audit", exc)
        auditor = PlatformAuditor(
            cdp, cache=AnchorCache(Path(cache_path)),
            status_path=Path(status_path), onboard=onboard, policy=policy)
        return await auditor.run(platforms)
    finally:
        await cdp.close()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m core.audit",
        description="Audit platform sessions and map UI anchors over CDP "
                    "using the existing Chrome instance only.")
    parser.add_argument(
        "--platforms", default="",
        help="Comma-separated subset (default: all of "
             + ",".join(PLATFORMS) + ")")
    parser.add_argument(
        "--no-onboard", action="store_true",
        help="Skip the Google one-click sign-in attempt; audit only")
    parser.add_argument(
        "--status-path", default=str(STATUS_PATH),
        help="Where to write the platform status JSON")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    wanted = [p.strip().lower() for p in args.platforms.split(",") if p.strip()]
    try:
        results = asyncio.run(run_audit(
            platforms=wanted or None,
            onboard=not args.no_onboard,
            status_path=Path(args.status_path),
        ))
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 2
    failed = [n for n, r in results.items()
              if r.get("auth_status") not in ("AUTHENTICATED",)]
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
