"""Selenium-based ChromeManager singleton for BrowserClaw.

Launches / attaches to a real Chrome/Edge instance using a user profile.
Implements the same attach-first + anti-detection pattern as the working
Social_media_Automation/browser_manager.py.

Lazy-imports Selenium and webdriver-manager so idle RAM stays low on
Core 2 Quad / 4 GB RAM targets.
"""

import logging
import os
import socket
import threading
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger("BrowserClaw.browser")

_DEFAULT_PROFILE_PATH = r"E:\Social_media_Automation\chrome_profile"
_DEFAULT_DEBUGGER_PORT = 9222
_ANTIDETECT_CDP = (
    "Object.defineProperty(navigator, 'webdriver', {get: () => undefined}); "
    "window.chrome = window.chrome || {}; "
    "Object.defineProperty(navigator, 'plugins', {get: () => [1,2,3]}); "
    "Object.defineProperty(navigator, 'languages', {get: () => ['en-US','en']});"
)


def _resolve_config_path() -> str:
    """Return path to default_config.json so we can read browser config."""
    candidates = [
        os.path.join(os.environ.get("NEXUS_ROOT", ""), "config", "default_config.json"),
        os.path.join(os.getcwd(), "config", "default_config.json"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return ""


class ChromeManager:
    """Singleton manager wrapping a single Selenium WebDriver instance."""

    _instance = None
    _init_lock = threading.Lock()
    _initialized = False

    def __new__(cls):
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if ChromeManager._initialized:
            return
        ChromeManager._initialized = True

        self._lock = threading.RLock()
        self._driver = None
        self._profile_path: str = _DEFAULT_PROFILE_PATH
        self._browser_binary: str = ""
        self._headless: bool = False
        self._start_maximized: bool = True
        self._page_load_timeout: float = 30.0
        self._implicit_wait: float = 5.0
        self._debugger_port: int = _DEFAULT_DEBUGGER_PORT
        self._last_error: Optional[str] = None
        self._load_config()

    # ------------------------------------------------------------------
    # Config loading
    # ------------------------------------------------------------------

    def _load_config(self) -> None:
        config_path = _resolve_config_path()
        if not config_path:
            return
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = __import__("json").load(f)
        except Exception as exc:
            logger.warning("Failed to read browser config: %s", exc)
            return
        browser_cfg = cfg.get("browser", {})
        self._profile_path = browser_cfg.get("chrome_profile_path") or self._profile_path
        self._browser_binary = browser_cfg.get("chrome_binary") or self._browser_binary
        self._headless = bool(browser_cfg.get("headless", False))
        self._start_maximized = bool(browser_cfg.get("start_maximized", True))
        self._page_load_timeout = float(browser_cfg.get("page_load_timeout", 30.0))
        self._implicit_wait = float(browser_cfg.get("implicit_wait", 5.0))
        debug_port = browser_cfg.get("debugger_port")
        if debug_port:
            self._debugger_port = int(debug_port)

    # ------------------------------------------------------------------
    # Port check
    # ------------------------------------------------------------------

    def is_debugger_port_open(self, port: Optional[int] = None) -> bool:
        """Return True if the remote-debugging port is already accepting connections."""
        p = port or self._debugger_port
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(2)
            return s.connect_ex(("127.0.0.1", p)) == 0

    # ------------------------------------------------------------------
    # Launch helpers
    # ------------------------------------------------------------------

    def _import_selenium(self):
        try:
            import selenium
            return selenium
        except ImportError as exc:
            raise ImportError(
                "selenium is required for ChromeManager. Install with: pip install selenium"
            ) from exc

    @staticmethod
    def _clean_option(value: str) -> str:
        """Reject malformed option values before Selenium receives them."""
        cleaned = str(value).replace("\x00", "").strip()
        if not cleaned:
            raise ValueError("Chrome option cannot be empty")
        return cleaned

    def _launch_with_options(self, options) -> Any:
        """Create a Chrome WebDriver using selenium-manager auto-discovery."""
        selenium = self._import_selenium()
        from selenium.webdriver.chrome.service import Service
        service = Service()
        try:
            driver = selenium.webdriver.Chrome(service=service, options=options)
        except Exception:
            driver = selenium.webdriver.Chrome(options=options)
        return driver

    def _attach(self) -> bool:
        """Attempt to attach to an existing Chrome on the debugger port."""
        with self._lock:
            if self._driver is not None:
                return True
        try:
            selenium = self._import_selenium()
            from selenium.webdriver.chrome.options import Options
            options = Options()
            # Minimal options for attachment — extra flags can cause Parse Capability errors
            debugger_address = self._clean_option(f"127.0.0.1:{self._debugger_port}")
            options.add_experimental_option("debuggerAddress", debugger_address)
            # An existing browser already has a driver endpoint. Do not invoke
            # webdriver-manager or start another instance during attach.
            driver = self._launch_with_options(options)
            driver.switch_to.new_window("tab")
            self._apply_antidetect(driver)
            self._driver = driver
            self._implicit_wait_setup(driver)
            logger.info("Attached to existing Chrome on debugger port %d", self._debugger_port)
            return True
        except Exception as exc:
            logger.warning("Attach to debugger port %d failed: %s", self._debugger_port, exc)
            self._last_error = str(exc)
            return False

    def _launch_new(self) -> bool:
        """Launch a fresh Chrome instance with the configured profile."""
        with self._lock:
            if self._driver is not None:
                return True
        try:
            selenium = self._import_selenium()
            from selenium.webdriver.chrome.options import Options
            options = Options()

            # Binary override
            if self._browser_binary:
                binary = self._clean_option(self._browser_binary)
                if os.path.isfile(binary):
                    options.binary_location = binary

            # Profile
            effective_profile = self._profile_path
            if not os.path.isdir(effective_profile):
                os.makedirs(effective_profile, exist_ok=True)
            options.add_argument(self._clean_option(f"--user-data-dir={effective_profile}"))
            options.add_argument("--profile-directory=Default")

            # Debug port so we can attach later
            options.add_argument(self._clean_option(f"--remote-debugging-port={self._debugger_port}"))

            # UI args
            if self._headless:
                options.add_argument("--headless=new")
            else:
                options.add_argument("--no-first-run")
                options.add_argument("--no-default-browser-check")
                options.add_argument("--disable-infobars")
                options.add_argument("--disable-notifications")
                options.add_argument("--disable-dev-shm-usage")
                options.add_argument("--disable-gpu")
                options.add_argument("--disable-software-rasterizer")
                if self._start_maximized:
                    options.add_argument("--start-maximized")
                else:
                    options.add_argument("--window-size=1280,1000")

            # Stability & anti-detection
            options.add_argument("--no-sandbox")
            options.add_argument("--disable-background-timer-throttling")
            options.add_argument("--disable-backgrounding-occluded-windows")
            options.add_argument("--disable-renderer-backgrounding")
            options.add_argument("--disable-extensions")
            options.add_argument("--disable-plugins")
            options.add_argument("--disable-ipc-flooding-protection")
            options.add_argument("--disable-features=TranslateUI")
            options.add_argument("--log-level=3")
            options.add_argument("--silent")
            options.add_argument("--disable-logging")

            # Hide automation indicators
            options.add_experimental_option("excludeSwitches", ["enable-automation", "enable-logging"])
            options.add_experimental_option("useAutomationExtension", False)

            driver = self._launch_with_options(options)
            time.sleep(2)  # Let Chrome settle
            self._apply_antidetect(driver)
            self._implicit_wait_setup(driver)
            self._driver = driver
            logger.info("Launched new Chrome — headless=%s profile=%s", self._headless, effective_profile)
            return True
        except Exception as exc:
            self._last_error = str(exc)
            logger.error("Chrome launch failed: %s", exc)
            return False

    def _apply_antidetect(self, driver) -> None:
        """Inject CDP script to hide webdriver indicators."""
        try:
            driver.execute_cdp_cmd(
                "Page.addScriptToEvaluateOnNewDocument",
                {"source": _ANTIDETECT_CDP},
            )
        except Exception as exc:
            logger.debug("Antidetect CDP injection skipped: %s", exc)

    def _implicit_wait_setup(self, driver) -> None:
        driver.implicitly_wait(self._implicit_wait)
        driver.set_page_load_timeout(self._page_load_timeout)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def launch(self) -> bool:
        """Launch (or attach to) Chrome. Returns True on success.

        Priority:
          1. Already attached -> return True
          2. Debugger port open -> attach
          3. Launch new instance
        """
        with self._lock:
            if self._driver is not None:
                return True
        # Strategy: try attach first (matching Social_media_Automation pattern)
        if self.is_debugger_port_open():
            logger.info("Debugger port %d is open — attempting attach ...", self._debugger_port)
            if self._attach():
                return True
            attach_error = self._last_error or "attach returned False without an exception"
            remediation = (
                f"Chrome is listening on debugger port {self._debugger_port}, but attach failed; "
                f"not launching a second profile. Start Chrome with --remote-debugging-port="
                f"{self._debugger_port} or close the existing instance and retry."
            )
            logger.error("%s Attach error: %s", remediation, attach_error)
            self._last_error = f"{remediation} Attach error: {attach_error}"
            return False
        return self._launch_new()

    def close(self) -> None:
        """NO-OP: Never quit the browser on element errors or timeouts.
        
        Per directive: Keep Chrome on port 9222 permanently open.
        Only call quit() if explicitly requested via close_forced().
        """
        pass  # Browser stays permanently open on port 9222

    def close_forced(self) -> None:
        """Explicitly quit the browser ONLY when intentionally shutting down."""
        with self._lock:
            if self._driver is None:
                return
            try:
                self._driver.quit()
            except Exception as exc:
                logger.warning("Error closing browser: %s", exc)
            finally:
                self._driver = None

    def is_running(self) -> bool:
        with self._lock:
            if self._driver is None:
                return False
            try:
                self._driver.execute_script("return 1")
                return True
            except Exception:
                return False

    # ------------------------------------------------------------------
    # Driver access
    # ------------------------------------------------------------------

    def get_driver(self):
        """Return the WebDriver instance, launching first if needed."""
        with self._lock:
            if self._driver is None:
                launched = self.launch()
                if not launched:
                    raise RuntimeError(
                        f"Browser not running and launch failed. "
                        f"Last error: {self._last_error}. "
                        f"Start Chrome manually with --remote-debugging-port={self._debugger_port}"
                    )
        return self._driver

    # ------------------------------------------------------------------
    # Convenience methods
    # ------------------------------------------------------------------

    def get(self, url: str) -> Dict[str, Any]:
        try:
            driver = self.get_driver()
            driver.get(url)
            return {"ok": True, "url": driver.current_url}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def new_tab(self, url: Optional[str] = None) -> Dict[str, Any]:
        try:
            driver = self.get_driver()
            driver.execute_script("window.open(arguments[0], '_blank');", url or "")
            driver.switch_to.window(driver.window_handles[-1])
            if url:
                driver.get(url)
            return {"ok": True, "handle": driver.current_window_handle}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def execute_js(self, script: str, *args) -> Any:
        try:
            driver = self.get_driver()
            return driver.execute_script(script, *args)
        except Exception as exc:
            logger.warning("execute_js failed: %s", exc)
            return None

    def take_screenshot(self, path: str) -> Dict[str, Any]:
        try:
            driver = self.get_driver()
            driver.save_screenshot(path)
            sz = os.path.getsize(path) if os.path.exists(path) else 0
            return {"ok": True, "path": path, "size_bytes": sz}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def find_element(self, by: str, value: str):
        driver = self.get_driver()
        from selenium.webdriver.common.by import By
        by_map = {
            "id": By.ID, "xpath": By.XPATH, "css": By.CSS_SELECTOR,
            "class": By.CLASS_NAME, "name": By.NAME,
            "tag": By.TAG_NAME, "link_text": By.LINK_TEXT,
            "partial_link": By.PARTIAL_LINK_TEXT,
        }
        selenium_by = by_map.get(by.lower(), By.CSS_SELECTOR)
        return driver.find_element(selenium_by, value)

    def find_elements(self, by: str, value: str) -> List[Any]:
        driver = self.get_driver()
        from selenium.webdriver.common.by import By
        by_map = {
            "id": By.ID, "xpath": By.XPATH, "css": By.CSS_SELECTOR,
            "class": By.CLASS_NAME, "name": By.NAME,
            "tag": By.TAG_NAME, "link_text": By.LINK_TEXT,
            "partial_link": By.PARTIAL_LINK_TEXT,
        }
        selenium_by = by_map.get(by.lower(), By.CSS_SELECTOR)
        return driver.find_elements(selenium_by, value)

    def click(self, by: str, value: str, timeout_sec: float = 10.0) -> Dict[str, Any]:
        try:
            driver = self.get_driver()
            from selenium.webdriver.common.by import By
            from selenium.webdriver.support.ui import WebDriverWait
            from selenium.webdriver.support import expected_conditions as EC
            by_map = {"id": By.ID, "xpath": By.XPATH, "css": By.CSS_SELECTOR,
                      "class": By.CLASS_NAME, "name": By.NAME, "tag": By.TAG_NAME}
            selenium_by = by_map.get(by.lower(), By.CSS_SELECTOR)
            el = WebDriverWait(driver, timeout_sec).until(EC.element_to_be_clickable((selenium_by, value)))
            el.click()
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def send_keys(self, by: str, value: str, text: str, clear_first: bool = True) -> Dict[str, Any]:
        try:
            driver = self.get_driver()
            from selenium.webdriver.common.by import By
            from selenium.webdriver.support.ui import WebDriverWait
            from selenium.webdriver.support import expected_conditions as EC
            by_map = {"id": By.ID, "xpath": By.XPATH, "css": By.CSS_SELECTOR,
                      "class": By.CLASS_NAME, "name": By.NAME, "tag": By.TAG_NAME}
            selenium_by = by_map.get(by.lower(), By.CSS_SELECTOR)
            el = WebDriverWait(driver, 10.0).until(EC.presence_of_element_located((selenium_by, value)))
            if clear_first:
                el.clear()
            el.send_keys(text)
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def go_back(self) -> Dict[str, Any]:
        try:
            self.get_driver().back()
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def go_forward(self) -> Dict[str, Any]:
        try:
            self.get_driver().forward()
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def refresh(self) -> Dict[str, Any]:
        try:
            self.get_driver().refresh()
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def get_page_source(self) -> str:
        return self.get_driver().page_source

    def get_title(self) -> str:
        return self.get_driver().title

    def get_current_url(self) -> str:
        return self.get_driver().current_url

    def switch_to_window(self, handle: str) -> Dict[str, Any]:
        try:
            self.get_driver().switch_to.window(handle)
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def close_window(self) -> Dict[str, Any]:
        """NO-OP: Never close browser windows on errors.
        
        Per directive: Keep Chrome on port 9222 permanently open.
        The browser must stay on the current page and trigger healing.
        """
        return {"ok": True}

    def switch_to_new_tab(self) -> Dict[str, Any]:
        """Open a new tab without closing anything."""
        try:
            driver = self.get_driver()
            driver.execute_script("window.open('', '_blank');")
            return {"ok": True, "handle": driver.window_handles[-1]}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @property
    def profile_path(self) -> str:
        return self._profile_path

    @profile_path.setter
    def profile_path(self, value: str) -> None:
        self._profile_path = value

    @property
    def debugger_port(self) -> int:
        return self._debugger_port

    @debugger_port.setter
    def debugger_port(self, value: int) -> None:
        self._debugger_port = value

    @property
    def page_load_timeout(self) -> float:
        return self._page_load_timeout

    @page_load_timeout.setter
    def page_load_timeout(self, value: float) -> None:
        self._page_load_timeout = float(value)

    def __del__(self):
        """NO-OP: Never quit on destruction. Browser stays open."""
        pass
