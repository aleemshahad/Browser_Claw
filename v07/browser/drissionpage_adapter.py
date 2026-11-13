'''BrowserClaw V0.7 — DrissionPage Browser Adapter

First concrete adapter implementing BrowserAdapter.
Uses DrissionPage's ChromiumPage for real browser control.

This adapter handles:
- Connecting to Chromium
- Navigating to URLs
- Observing page state
- Executing the 5 brain actions
- Verifying results

No website-specific logic lives here.
Target element info comes from ActionContext.
'''

import time
import logging
from typing import Optional, Dict
import numpy as np

from .adapter import (
    BrowserAdapter, BrowserState, ActionContext,
    ExecutionResult, VerificationResult,
    ActionResult, VerificationStatus
)

logger = logging.getLogger('BrowserClaw.v07.browser')

_AUTOMATION_PORT = 9338

# V0.6 action indices
WAIT = 0
SEARCH_TEXT = 1
SEARCH_ARIA = 2
SCROLL = 3
REFIND_ELEMENT = 4

ACTION_NAMES = ["WAIT", "SEARCH_TEXT", "SEARCH_ARIA", "SCROLL", "REFIND_ELEMENT"]

# The generic interactive-element universe. Must match the detector's candidate
# selector (v07/browser/element_detector.py) exactly: the adapter's coarse
# element checks and the detector's evidence scan observe the SAME candidate
# set. Target-specific evidence always comes from ElementDetector.scan().
_CANDIDATE_SELECTOR = 'button, a, input, select, textarea, [role="button"]'


class DrissionPageAdapter(BrowserAdapter):
    """DrissionPage-based browser adapter.

    Connects to a Chromium instance and translates brain actions
    into DrissionPage API calls.
    """

    def __init__(self, headless: bool = True, browser_path: str = None,
                 timeout_sec: float = 10.0, max_scroll_timeout: float = 5.0):
        self.headless = headless
        self.browser_path = browser_path
        self.timeout_sec = timeout_sec
        self.max_scroll_timeout = max_scroll_timeout
        self._page = None
        self._connected = False
        self._last_execution_result: Optional[ExecutionResult] = None
        self._last_action: int = -1
        self._stale_error_flag = False
        self._page_changed_flag = False
        self._retry_count = 0
        self._consecutive_failures = 0
        self._start_time = 0.0
        self._found_element = None

    def connect(self) -> bool:
        """Connect to Chromium via DrissionPage.

        A fixed, isolated local port is ALWAYS used so a headless instance can
        never silently attach to an existing debugging session on port 9222.
        """
        try:
            from DrissionPage import ChromiumPage, ChromiumOptions

            co = ChromiumOptions()
            if self.headless:
                co.headless()
            if self.browser_path:
                co.set_browser_path(self.browser_path)
            co.set_timeouts(self.timeout_sec)
            co.set_local_port(_AUTOMATION_PORT)
            self._page = ChromiumPage(co)
            self._connected = True
            self._start_time = time.time()
            logger.info("Connected to Chromium (headless=%s)", self.headless)
            return True
        except Exception as e:
            logger.error("Failed to connect to Chromium: %s", e)
            self._connected = False
            return False

    def attach_page(self, page) -> bool:
        """Attach an already-launched ChromiumPage (used by BrowserManager)."""
        self._page = page
        self._connected = True
        self._start_time = time.time()
        logger.info("Attached to existing ChromiumPage")
        return True

    @property
    def page(self):
        """Expose the raw DrissionPage ChromiumPage (may be None)."""
        return self._page

    def navigate(self, url: str) -> bool:
        """Navigate to a URL."""
        if not self._connected:
            logger.error("Not connected to browser")
            return False
        try:
            self._page.get(url)
            self._reset_episode_state()
            logger.info("Navigated to %s", url)
            return True
        except Exception as e:
            logger.error("Navigation failed: %s", e)
            return False

    def observe_state(self) -> BrowserState:
        """Observe current browser state."""
        state = BrowserState()
        if not self._connected:
            return state

        try:
            state.url = self._page.url or ""
            state.title = self._page.title or ""

            # Page load status
            state.page_loaded = self._check_page_loaded()
            state.page_load_progress = 1.0 if state.page_loaded else 0.0

            # Scroll position
            state.scroll_position = self._get_scroll_position()
            state.page_height = self._page.run_js('return document.body.scrollHeight') or 0
            state.viewport_height = self._page.run_js('return window.innerHeight') or 0

            # Element info (from ActionContext — will be set before observe)
            # The caller should set these via set_search_context
            state.element_visible = self._check_element_visibility()
            state.element_exists = self._element_exists()
            state.element_clickable = self._check_clickable()
            state.element_count = self._count_matching_elements()

            # Error flags
            state.stale_error_occurred = self._stale_error_flag
            state.page_changed = self._page_changed_flag
            state.not_clickable = state.element_exists and not state.element_clickable

            # Episode counters
            state.retry_count = self._retry_count
            state.time_elapsed = time.time() - self._start_time
            state.consecutive_failures = self._consecutive_failures

        except Exception as e:
            logger.warning("Error observing state: %s", e)

        return state

    def execute_action(self, action: int, context: ActionContext = None) -> ExecutionResult:
        """Execute a brain action in the real browser."""
        self._last_action = action
        action_name = ACTION_NAMES[action] if 0 <= action < 5 else f"UNKNOWN({action})"
        t0 = time.perf_counter()

        try:
            if action == WAIT:
                result = self._execute_wait(context)
            elif action == SEARCH_TEXT:
                result = self._execute_search_text(context)
            elif action == SEARCH_ARIA:
                result = self._execute_search_aria(context)
            elif action == SCROLL:
                result = self._execute_scroll(context)
            elif action == REFIND_ELEMENT:
                result = self._execute_refind(context)
            else:
                result = ExecutionResult(
                    action=action, status=ActionResult.ERROR,
                    error_message=f"Unknown action: {action}"
                )

        except Exception as e:
            elapsed = (time.perf_counter() - t0) * 1000
            logger.error("Action %s failed: %s", action_name, e)
            self._stale_error_flag = 'stale' in str(e).lower()
            self._consecutive_failures += 1
            result = ExecutionResult(
                action=action, status=ActionResult.ERROR,
                execution_time_ms=elapsed,
                error_message=str(e)
            )

        result.execution_time_ms = (time.perf_counter() - t0) * 1000
        self._last_execution_result = result

        if result.status in (ActionResult.SUCCESS, ActionResult.PARTIAL):
            self._consecutive_failures = 0
        elif result.status in (ActionResult.FAILURE, ActionResult.ERROR, ActionResult.TIMEOUT):
            self._consecutive_failures += 1

        logger.info("Executed %s -> %s (%.1fms)",
                    action_name, result.status.value, result.execution_time_ms)
        return result

    def verify_result(self, context: ActionContext = None) -> VerificationResult:
        """Verify if the action achieved the intended goal.

        Distinguishes 'action executed successfully' from
        'action achieved the goal' (element found, page loaded, etc.)
        """
        details = {}

        if self._last_action == WAIT:
            # Goal: page should be more loaded
            loaded = self._check_page_loaded()
            details['page_loaded'] = loaded
            if loaded:
                return VerificationResult(
                    status=VerificationStatus.GOAL_ACHIEVED,
                    goal_met=True, details=details
                )
            return VerificationResult(
                status=VerificationStatus.PARTIAL_PROGRESS,
                goal_met=False, details=details
            )

        elif self._last_action in (SEARCH_TEXT, SEARCH_ARIA):
            # Goal: target element should be found and interactable
            visible = self._check_element_visibility()
            exists = self._element_exists()
            clickable = self._check_clickable()
            details['element_visible'] = visible
            details['element_exists'] = exists
            details['element_clickable'] = clickable

            if visible and clickable:
                self._found_element = True
                return VerificationResult(
                    status=VerificationStatus.GOAL_ACHIEVED,
                    goal_met=True, details=details
                )
            elif exists and not visible:
                return VerificationResult(
                    status=VerificationStatus.PARTIAL_PROGRESS,
                    goal_met=False,
                    details={**details, 'reason': 'element exists but not visible'}
                )
            elif not exists:
                return VerificationResult(
                    status=VerificationStatus.GOAL_NOT_ACHIEVED,
                    goal_met=False,
                    details={**details, 'reason': 'element not found'}
                )
            return VerificationResult(
                status=VerificationStatus.UNKNOWN,
                goal_met=False, details=details
            )

        elif self._last_action == SCROLL:
            # Goal: scroll position should change, element may become visible
            scroll = self._get_scroll_position()
            details['scroll_position'] = scroll
            visible = self._check_element_visibility()
            details['element_now_visible'] = visible

            if visible:
                return VerificationResult(
                    status=VerificationStatus.GOAL_ACHIEVED,
                    goal_met=True, details=details
                )
            return VerificationResult(
                status=VerificationStatus.PARTIAL_PROGRESS,
                goal_met=False,
                details={**details, 'reason': 'scrolled but element not yet visible'}
            )

        elif self._last_action == REFIND_ELEMENT:
            # Goal: stale error cleared, element can be found again
            details['stale_cleared'] = not self._stale_error_flag
            exists = self._element_exists()
            details['element_exists'] = exists

            if exists and not self._stale_error_flag:
                return VerificationResult(
                    status=VerificationStatus.GOAL_ACHIEVED,
                    goal_met=True, details=details
                )
            return VerificationResult(
                status=VerificationStatus.PARTIAL_PROGRESS,
                goal_met=False, details=details
            )

        return VerificationResult(
            status=VerificationStatus.UNKNOWN,
            goal_met=False, details={}
        )

    def close(self):
        """Close browser and clean up."""
        if self._page:
            try:
                self._page.quit()
            except Exception as e:
                logger.warning("Error closing browser: %s", e)
        self._page = None
        self._connected = False
        logger.info("Browser closed")

    @property
    def is_connected(self) -> bool:
        return self._connected and self._page is not None

    def _reset_episode_state(self):
        """Reset episode-level counters for a new navigation."""
        self._start_time = time.time()
        self._retry_count = 0
        self._consecutive_failures = 0
        self._stale_error_flag = False
        self._page_changed_flag = False
        self._found_element = False
        self._last_action = -1
        self._last_execution_result = None

    # --- Action Implementations ---

    def _execute_wait(self, context: ActionContext) -> ExecutionResult:
        """Wait for the page to load or settle."""
        wait_time = min(2.0, max(0.5, self.timeout_sec * 0.2))
        time.sleep(wait_time)
        self._retry_count += 1

        loaded = self._check_page_loaded()
        if loaded:
            return ExecutionResult(
                action=WAIT, status=ActionResult.SUCCESS,
                details={'wait_sec': wait_time, 'page_loaded': True}
            )
        return ExecutionResult(
            action=WAIT, status=ActionResult.PARTIAL,
            details={'wait_sec': wait_time, 'page_loaded': False}
        )

    def _execute_search_text(self, context: ActionContext) -> ExecutionResult:
        """Search for element by text content."""
        if not context or not context.target_text:
            return ExecutionResult(
                action=SEARCH_TEXT, status=ActionResult.ERROR,
                error_message="No target_text in context"
            )

        self._retry_count += 1
        try:
            # Use DrissionPage's text search
            elements = self._page.eles(f'text:{context.target_text}')
            if elements:
                elem = elements[0]
                # Check if it matches expected tag
                if context.target_tag and elem.tag != context.target_tag.lower():
                    return ExecutionResult(
                        action=SEARCH_TEXT, status=ActionResult.PARTIAL,
                        details={'found': True, 'count': len(elements),
                                 'tag_mismatch': True, 'found_tag': elem.tag}
                    )
                return ExecutionResult(
                    action=SEARCH_TEXT, status=ActionResult.SUCCESS,
                    details={'found': True, 'count': len(elements),
                             'tag': elem.tag}
                )
            return ExecutionResult(
                action=SEARCH_TEXT, status=ActionResult.FAILURE,
                details={'found': False, 'count': 0}
            )
        except Exception as e:
            return ExecutionResult(
                action=SEARCH_TEXT, status=ActionResult.ERROR,
                error_message=str(e)
            )

    def _execute_search_aria(self, context: ActionContext) -> ExecutionResult:
        """Search for element by ARIA label."""
        if not context or not context.target_aria_label:
            return ExecutionResult(
                action=SEARCH_ARIA, status=ActionResult.ERROR,
                error_message="No target_aria_label in context"
            )

        self._retry_count += 1
        try:
            # Search by ARIA label attribute
            elements = self._page.eles(
                f'@aria-label={context.target_aria_label}'
            )
            if not elements:
                # Try partial match
                elements = self._page.eles(f'text:{context.target_aria_label}')

            if elements:
                return ExecutionResult(
                    action=SEARCH_ARIA, status=ActionResult.SUCCESS,
                    details={'found': True, 'count': len(elements)}
                )
            return ExecutionResult(
                action=SEARCH_ARIA, status=ActionResult.FAILURE,
                details={'found': False, 'count': 0}
            )
        except Exception as e:
            return ExecutionResult(
                action=SEARCH_ARIA, status=ActionResult.ERROR,
                error_message=str(e)
            )

    def _execute_scroll(self, context: ActionContext) -> ExecutionResult:
        """Scroll the page down by one viewport height."""
        self._retry_count += 1
        try:
            old_scroll = self._get_scroll_position()
            self._page.scroll.down(300)
            time.sleep(0.3)  # Let scroll settle
            new_scroll = self._get_scroll_position()

            scrolled = new_scroll > old_scroll
            return ExecutionResult(
                action=SCROLL,
                status=ActionResult.SUCCESS if scrolled else ActionResult.PARTIAL,
                details={'old_scroll': old_scroll, 'new_scroll': new_scroll,
                         'scrolled': scrolled}
            )
        except Exception as e:
            return ExecutionResult(
                action=SCROLL, status=ActionResult.ERROR,
                error_message=str(e)
            )

    def _execute_refind(self, context: ActionContext) -> ExecutionResult:
        """Re-find element after stale error (refresh DOM reference)."""
        self._retry_count += 1
        self._stale_error_flag = False
        # A successful re-find resets the stale/mutation flags on the page so
        # the next detector scan reports a clean DOM.
        try:
            self._page.run_js("window.__nexus_stale=false;"
                              "window.__nexus_page_changed=false;")
        except Exception:
            pass

        try:
            # Force a fresh DOM query
            if context and context.target_text:
                elements = self._page.eles(f'text:{context.target_text}')
            elif context and context.target_aria_label:
                elements = self._page.eles(f'@aria-label={context.target_aria_label}')
            elif context and context.target_selector:
                elements = self._page.eles(context.target_selector)
            else:
                return ExecutionResult(
                    action=REFIND_ELEMENT, status=ActionResult.ERROR,
                    error_message="No search criteria in context"
                )

            if elements:
                return ExecutionResult(
                    action=REFIND_ELEMENT, status=ActionResult.SUCCESS,
                    details={'refound': True, 'count': len(elements)}
                )
            return ExecutionResult(
                action=REFIND_ELEMENT, status=ActionResult.PARTIAL,
                details={'refound': False, 'stale_cleared': True}
            )
        except Exception as e:
            return ExecutionResult(
                action=REFIND_ELEMENT, status=ActionResult.ERROR,
                error_message=str(e)
            )

    # --- Browser State Helpers ---

    def _check_page_loaded(self) -> bool:
        """Check if page has finished loading."""
        try:
            ready = self._page.run_js('return document.readyState')
            return ready == 'complete'
        except Exception:
            return False

    def _get_scroll_position(self) -> float:
        """Get normalized scroll position [0, 1]."""
        try:
            scroll_y = self._page.run_js('return window.scrollY') or 0
            doc_height = self._page.run_js('return document.body.scrollHeight') or 1
            win_height = self._page.run_js('return window.innerHeight') or 1
            max_scroll = max(1, doc_height - win_height)
            return min(1.0, max(0.0, scroll_y / max_scroll))
        except Exception:
            return 0.0

    def _element_exists(self) -> bool:
        """Check if target element exists in DOM."""
        # This is checked via the last search result
        if self._last_execution_result:
            return self._last_execution_result.details.get('found', False)
        return False

    def _check_element_visibility(self) -> bool:
        """Check if a generic interactive candidate is visible in the viewport.

        Conservative coarse check over the shared candidate set; fine-grained
        per-target evidence is produced by ElementDetector.scan().
        """
        try:
            result = self._page.run_js(
                'var sel = %r; '
                'var els = document.querySelectorAll(sel); '
                'for (var i = 0; i < els.length; i++) { '
                '  var r = els[i].getBoundingClientRect(); '
                '  if (r.top >= 0 && r.left >= 0 && '
                '      r.bottom <= window.innerHeight && '
                '      r.right <= window.innerWidth) { '
                '    return true; } } return false;' % _CANDIDATE_SELECTOR
            )
            return bool(result)
        except Exception:
            return False

    def _check_clickable(self) -> bool:
        """Check if the first generic interactive candidate is clickable."""
        try:
            result = self._page.run_js(
                'var sel = %r; '
                'var els = document.querySelectorAll(sel); '
                'if (els.length === 0) return false; '
                'var el = els[0]; '
                'return el.offsetParent !== null && '
                '  getComputedStyle(el).pointerEvents !== "none" && '
                '  el.disabled !== true;' % _CANDIDATE_SELECTOR
            )
            return bool(result)
        except Exception:
            return False

    def _count_matching_elements(self) -> int:
        """Count generic interactive candidates in the DOM."""
        try:
            result = self._page.run_js(
                'var sel = %r; '
                'return document.querySelectorAll(sel).length;' % _CANDIDATE_SELECTOR
            )
            return int(result) if result else 0
        except Exception:
            return 0
