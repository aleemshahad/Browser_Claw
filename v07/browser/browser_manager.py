"""NEXUS V0.7 — Browser Manager

Owns the DrissionPage/Chromium lifecycle and measures startup latency.

Keeps the real-browser launch in one place so tests and examples do not
duplicate the (non-obvious) options needed to connect reliably:
  - explicit Chrome/Edge browser path
  - fixed local remote-debugging port
  - headless / windowed switch
"""

import logging
import os
import time
from typing import Optional

from .drissionpage_adapter import DrissionPageAdapter

logger = logging.getLogger("nexus.v07.browser")

# Candidate browser executables, resolved only when the user does not pass one.
_BROWSER_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]

_DEFAULT_PORT = 9338


def _detect_browser_path() -> Optional[str]:
    for p in _BROWSER_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


class BrowserManager:
    """Launch / navigate / close a real Chromium session via DrissionPage."""

    def __init__(self, browser_path: Optional[str] = None,
                 headless: bool = True, timeout_sec: float = 10.0,
                 port: int = _DEFAULT_PORT):
        if port == 9222:
            raise ValueError(
                "Port 9222 is reserved for a manual debugging session; "
                "headless automation must use its own isolated port."
            )
        self.browser_path = browser_path or _detect_browser_path()
        self.headless = headless
        self.timeout_sec = timeout_sec
        self.port = port
        self.adapter: Optional[DrissionPageAdapter] = None
        self.startup_time_ms: Optional[float] = None
        self.launch_error: Optional[str] = None

    def launch(self) -> DrissionPageAdapter:
        """Launch the browser and return the connected adapter.

        Raises RuntimeError if no browser can be started. A single retry is
        attempted when a previous Chrome session is still releasing the fixed
        CDP port (common when tests relaunch frequently).
        """
        if not self.browser_path:
            raise RuntimeError(
                "No Chrome/Edge executable found. Pass --browser-path or install Chrome."
            )
        t0 = time.perf_counter()
        for attempt in (1, 2):
            try:
                adapter = self._launch_once()
                self.adapter = adapter
                self.startup_time_ms = (time.perf_counter() - t0) * 1000.0
                logger.info("Browser launched in %.1f ms (headless=%s)",
                            self.startup_time_ms, self.headless)
                return adapter
            except Exception as e:
                self.launch_error = str(e)
                if attempt == 1 and ("port" in str(e).lower()):
                    time.sleep(1.5)
                    continue
                raise RuntimeError(f"Failed to launch browser: {e}") from e

    def _launch_once(self) -> DrissionPageAdapter:
        try:
            adapter = DrissionPageAdapter(
                headless=self.headless,
                browser_path=self.browser_path,
                timeout_sec=self.timeout_sec,
            )
            # Force a fixed CDP port - connection is unreliable otherwise.
            from DrissionPage import ChromiumOptions, ChromiumPage

            co = ChromiumOptions()
            co.set_browser_path(self.browser_path)
            if self.headless:
                co.headless()
            co.set_local_port(self.port)
            co.set_timeouts(self.timeout_sec)
            co.set_argument("--window-size", "1280,1000")
            page = ChromiumPage(addr_or_opts=co)
            adapter.attach_page(page)
            return adapter
        except Exception as e:
            raise RuntimeError(e) from e

    def navigate(self, url: str) -> bool:
        if not self.adapter:
            raise RuntimeError("Browser not launched.")
        return self.adapter.navigate(url)

    def close(self):
        if self.adapter:
            try:
                self.adapter.close()
            finally:
                self.adapter = None

    def __enter__(self):
        self.launch()
        return self

    def __exit__(self, *exc):
        self.close()