"""BrowserClaw V0.7 — Browser Manager (Selenium-backed).

Owns the Chrome lifecycle: launch, navigate, close.
Uses the Selenium-based ChromeManager singleton for all browser operations.
Keeps a thin compatibility wrapper so existing v07 call sites continue to work.
"""

import logging
import os
import time
from typing import Optional

from browser.chrome_manager import ChromeManager

logger = logging.getLogger("BrowserClaw.v07.browser")

# Default profile — overridable via config/default_config.json browser section.
_DEFAULT_PROFILE = r"E:\Social_media_Automation\chrome_profile"


class BrowserManager:
    """Launch / navigate / close a real Chrome session via Selenium."""

    def __init__(self, headless: bool = False, timeout_sec: float = 30.0):
        self.headless = headless
        self.timeout_sec = timeout_sec
        self._manager = ChromeManager()
        self._adapter = None   # kept for backward compat with v07 callers
        self.startup_time_ms: Optional[float] = None
        self.launch_error: Optional[str] = None

    # ------------------------------------------------------------------
    # Launch — attempts normal launch, then debugger attach fallback
    # ------------------------------------------------------------------

    def launch(self):
        """Launch Chrome. Returns self for chaining."""
        t0 = time.perf_counter()
        ok = self._manager.launch()
        if not ok:
            self.launch_error = self._manager.last_error
            logger.error("BrowserManager.launch failed: %s", self.launch_error)
            return self

        # Attach a thin adapter shim so v07 code that references manager.adapter still works.
        self._adapter = _SeleniumAdapterShim(self._manager)
        self.startup_time_ms = (time.perf_counter() - t0) * 1000.0
        logger.info("Browser launched in %.1f ms (headless=%s)",
                    self.startup_time_ms, self.headless)
        return self

    # ------------------------------------------------------------------
    # Navigation & helpers
    # ------------------------------------------------------------------

    def navigate(self, url: str) -> bool:
        result = self._manager.get(url)
        return bool(result.get("ok"))

    def get_driver(self):
        """Return the underlying WebDriver (for advanced v07 usage)."""
        return self._manager.get_driver()

    def close(self):
        self._manager.close()

    def __enter__(self):
        self.launch()
        return self

    def __exit__(self, *exc):
        self.close()


class _SeleniumAdapterShim:
    """Thin shim so existing v07 code that does manager.adapter.navigate(...) keeps working."""

    def __init__(self, manager: ChromeManager):
        self._m = manager
        self._connected = True
        self.page = None  # legacy attribute expected by some v07 callers

    @property
    def is_connected(self) -> bool:
        return self._connected and self._m.is_running()

    def navigate(self, url: str) -> bool:
        return bool(self._m.get(url).get("ok"))

    def close(self):
        self._m.close()
        self._connected = False

    def execute_js(self, script: str, *args):
        return self._m.execute_js(script, *args)

    def find_element(self, by: str, value: str):
        return self._m.find_element(by, value)

    def find_elements(self, by: str, value: str):
        return self._m.find_elements(by, value)
