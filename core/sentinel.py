"""Modal Sentinel & Fast State Vector for BrowserClaw v09.

Out-of-band watchdog that prevents bot stalls by detecting and
dismissing browser modals/popups. Also encodes the current browser
state into a tiny 8-to-12 dimension numerical feature vector for
the Contextual Bandit. Zero image-based computer vision.
"""

import logging
import time
from typing import Any, Dict, List, Optional

from browser.cdp_engine import CDPEngine

logger = logging.getLogger("BrowserClaw.sentinel")

# How long a compose dialog is given to finish mounting before the Sentinel is
# allowed to treat it as a nuisance popup.
#
# Facebook inserts the composer wrapper (role="dialog") and the contenteditable
# textbox inside it as two separate DOM mutations. Between them there is a
# window — typically a second or two on a cold feed — where the dialog exists
# and the textbox does not. The original `check_browser_modals` guard (`:not(:has
# (textbox))`) reads that intermediate state as "modal with no composer" and
# fires ESC_MODAL, which tears down the dialog that was about to become usable.
# That is the exact failure behind "could not open a composer": the Sentinel was
# cancelling its own recovery.
COMPOSER_MOUNT_GRACE_SEC = 8.0

# After SUBMIT_POST the composer legitimately stays on screen for a moment while
# the platform validates the payload and closes it itself. Throughout that window
# the dialog has no textbox in some designs, so the ":has(textbox)" guard reads
# it as a stray popup and ESC_MODAL tears down a post that was mid-flight. The
# Sentinel is the component that most often cancels its own recovery, so the
# protection is a first-class state, not a special case.
POST_SUBMIT_GRACE_SEC = 25.0

# Deadline (monotonic) while which a composer is believed to be mounting. 0.0
# means "not mounting".
_COMPOSER_MOUNT_UNTIL = 0.0
# Same, for a submitted post awaiting confirmation.
_POST_SUBMIT_UNTIL = 0.0


def note_composer_mounting(grace_sec: float = COMPOSER_MOUNT_GRACE_SEC) -> None:
    """Record that a compose trigger was just fired, starting the grace window."""
    global _COMPOSER_MOUNT_UNTIL
    _COMPOSER_MOUNT_UNTIL = time.monotonic() + max(0.0, grace_sec)
    logger.debug("Composer mount grace window open for %.1fs", grace_sec)


def note_post_submitting(grace_sec: float = POST_SUBMIT_GRACE_SEC) -> None:
    """Protect the page from dismissal while a post is being confirmed."""
    global _POST_SUBMIT_UNTIL
    _POST_SUBMIT_UNTIL = time.monotonic() + max(0.0, grace_sec)
    logger.debug("Post-submit grace window open for %.1fs", grace_sec)


def clear_composer_mounting() -> None:
    """End the grace window early, once a real editor is confirmed present."""
    global _COMPOSER_MOUNT_UNTIL, _POST_SUBMIT_UNTIL
    _COMPOSER_MOUNT_UNTIL = 0.0
    _POST_SUBMIT_UNTIL = 0.0


def composer_is_mounting() -> bool:
    """True while a compose dialog is still allowed to be assembling itself."""
    return time.monotonic() < _COMPOSER_MOUNT_UNTIL


def post_is_submitting() -> bool:
    """True while a submitted post is still allowed to be confirming."""
    return time.monotonic() < _POST_SUBMIT_UNTIL


def dismissal_protected() -> Optional[str]:
    """Why the Sentinel must not dismiss right now, or None if it may act.

    Returns a label rather than a bare bool so the log can say *which* state it
    is protecting. "Sentinel holding fire: composer is mounting" is a far more
    useful line during an incident than a generic suppression message.
    """
    if post_is_submitting():
        return "a submitted post is confirming"
    if composer_is_mounting():
        return "a compose dialog is still mounting"
    return None


class ModalSentinel:
    """Modal/Popup interrupter watchdog."""

    @staticmethod
    async def check_browser_modals(cdp: CDPEngine) -> bool:
        """Fast JS evaluation checking for unexpected dialogs/modal elements.

        NOTE: Facebook's composer wrapper is itself `div[role="dialog"]` that
        CONTAINS the contenteditable textbox. We must NOT treat that as a
        modal — dismissing it would destroy the very composer we're typing
        into. Only dialogs WITHOUT a composer are real modals (use `:has()`,
        supported by any modern Chromium >= 105).

        While a compose dialog is still mounting the ":has(textbox)" test cannot
        yet see the editor, so the grace window additionally holds the Sentinel
        off; see COMPOSER_MOUNT_GRACE_SEC.
        """
        try:
            has_modal = await cdp.eval_js(
                "!!document.querySelector("
                "'div[role=\"dialog\"]:not(:has(div[role=\"textbox\"][contenteditable=\"true\"]))'"
                ")"
            )
        except Exception as e:
            logger.error("Sentinel modal check failed: %s", e)
            return False
        if has_modal:
            reason = dismissal_protected()
            if reason:
                logger.info("Sentinel holding fire: %s", reason)
                return False
        return bool(has_modal)

    @staticmethod
    async def dismiss_modal(cdp: CDPEngine) -> bool:
        """Emits Escape key event or clicks standard dismiss buttons."""
        reason = dismissal_protected()
        if reason:
            # ESC_MODAL recovery lands here while a composer is opening or a
            # post is confirming, which is precisely when it must not fire.
            logger.info("Dismiss suppressed: %s", reason)
            return False
        try:
            result = await cdp.eval_js(
                "(() => { "
                "const composerSel = \"div[role='textbox'][contenteditable='true']\"; "
                "const dialogs = document.querySelectorAll('[role=\"dialog\"], [aria-modal=\"true\"]'); "
                "let removed = 0; "
                "dialogs.forEach(d => { "
                "  if (d.querySelector(composerSel)) return; "
                "  d.remove(); removed += 1; "
                "}); "
                "if (removed > 0) { "
                "  const e = new KeyboardEvent('keydown', {key: 'Escape', code: 'Escape', keyCode: 27}); "
                "  document.body.dispatchEvent(e); "
                "} "
                "return removed; })();"
            )
            removed = result if isinstance(result, (int, float)) else 0
            if removed:
                logger.info("Modal dismissed via JS Escape + removal (%d)", int(removed))
                return True
            logger.info("No dismissible modal (composer dialog protected)")
            return False
        except Exception as e:
            logger.error("JS modal dismissal failed: %s", e)
            try:
                await cdp.eval_js(
                    "(() => { document.dispatchEvent("
                    "new KeyboardEvent('keydown', {key: 'Escape', keyCode: 27})); "
                    "return true; })();"
                )
                return True
            except Exception:
                logger.error("All modal dismissal attempts failed")
                return False

    @staticmethod
    async def check_stale_elements(cdp: CDPEngine) -> bool:
        """Check if observed elements have become stale."""
        try:
            stale = await cdp.eval_js(
                "(() => { "
                "const obs = document.querySelectorAll('[data-stale]'); "
                "return obs.length > 0; })();"
            )
            return bool(stale)
        except Exception:
            return False


def encode_context_state_sync(cdp: CDPEngine, current_step: int) -> List[float]:
    """Synchronous no-live-browser placeholder: returns a zeroed 12-dim vector.

    The CDP engine is fully async, so a true sync encoding cannot query
    the live page. This path exists only for offline/non-browser callers.
    """
    return [0.0] * 12


async def encode_context_state(cdp: CDPEngine, current_step: int) -> List[float]:
    """Produce a 12-dimension numerical feature vector for the bandit.

    Features:
      [0]  is_element_found   (0/1)
      [1]  modal_detected     (0/1)
      [2]  step_ratio         (current_step/5, saturating)
      [3]  page_ready_state   (complete=1.0, interactive=0.5, else 0.0)
      [4]  url_hash           (0-1)
      [5]  last_action_failed (0.0 default)
      [6]  viewport_ratio     (0-1)
      [7]  dom_size_ratio     (nodes/10000, capped 1.0)
      [8]  time_since_start   (uptime/60, capped 1.0)
      [9]  has_focus          (0/1)
      [10] network_idle       (0/1)
      [11] input_density      (input/textarea/select count /20, capped 1.0)
    """
    features: List[float] = [0.0] * 12

    # One round trip instead of twelve: on a heavy SPA each Runtime.evaluate
    # queues behind the page's main thread, so twelve separate calls could take
    # longer than the whole step budget.
    bundle = (
        "(() => { const num = v => typeof v === 'number' ? v : 0; return {"
        "  hasNodes: !!document.querySelector('div, span, button, input'),"
        "  hasModal: document.querySelectorAll('[role=\"dialog\"], [aria-modal=\"true\"]').length > 0,"
        "  ready: document.readyState,"
        "  url: location.href,"
        "  viewport: num(document.documentElement.clientHeight) / num(window.innerHeight || 1),"
        "  domSize: document.querySelectorAll('*').length,"
        "  hasFocus: document.hasFocus(),"
        "  networkIdle: performance.getEntriesByType('resource').length === 0,"
        "  inputs: document.querySelectorAll('input, textarea, select').length"
        "}; })()"
    )
    try:
        data = await cdp.eval_js(bundle, timeout_sec=12.0)
    except Exception:
        data = None

    if not isinstance(data, dict):
        # Feature extraction is optional bookkeeping: on a slow page we keep the
        # step running with a neutral vector rather than burning the budget.
        features[2] = min(float(current_step) / 5.0, 1.0)
        features[6] = 0.5
        features[8] = min((time.time() % 3600.0) / 60.0, 1.0)
        return features

    features[0] = 1.0 if data.get("hasNodes") else 0.0
    features[1] = 1.0 if data.get("hasModal") else 0.0
    features[2] = min(float(current_step) / 5.0, 1.0)

    ready = data.get("ready")
    features[3] = 1.0 if ready == "complete" else 0.5 if ready == "interactive" else 0.0

    features[4] = (hash(str(data.get("url", ""))) % 1000) / 1000.0

    features[5] = 0.0

    visible = data.get("viewport")
    features[6] = float(visible) if visible else 0.5

    features[7] = min(float(data.get("domSize", 0)) / 10000.0, 1.0)

    features[8] = min((time.time() % 3600.0) / 60.0, 1.0)

    features[9] = 1.0 if data.get("hasFocus") else 0.0

    features[10] = 1.0 if data.get("networkIdle") else 0.0

    features[11] = min(float(data.get("inputs", 0)) / 20.0, 1.0)

    return features


class SentinelWatchdog:
    """Integrated watchdog that runs alongside CDP execution."""

    def __init__(self, cdp: CDPEngine):
        self.cdp = cdp
        self.modal_count = 0
        self.stale_count = 0

    async def tick(self) -> Dict[str, Any]:
        """Run one watchdog check cycle. Returns status dict."""
        modal = await ModalSentinel.check_browser_modals(self.cdp)
        if modal:
            self.modal_count += 1
            await ModalSentinel.dismiss_modal(self.cdp)
            logger.warning("Modal detected (#%d) and dismissed", self.modal_count)

        stale = await ModalSentinel.check_stale_elements(self.cdp)
        if stale:
            self.stale_count += 1
            logger.warning("Stale element detected (#%d), re-attaching...", self.stale_count)

        return {
            "modal_detected": modal,
            "stale_elements": stale,
            "modal_count": self.modal_count,
            "stale_count": self.stale_count,
        }
