"""Social media autopilot module.

Attaches to or launches Chrome via Selenium ChromeManager, navigates to
start_url, logs title/URL. Respects dry_run flag (no publishing actions).
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("nexus.autopilot.social")


class SocialMediaAutopilot:
    """Performs one safe observation cycle through the configured browser."""

    def __init__(self, settings: Dict[str, Any], max_retries: int = 3):
        self._settings = settings
        self._max_retries = max_retries
        self._retry_count = 0
        self._paused = False
        self._pause_reported = False
        self._last_result: Optional[Dict[str, Any]] = None

    @property
    def last_result(self) -> Optional[Dict[str, Any]]:
        return self._last_result

    def tick(self) -> Dict[str, Any]:
        if self._paused:
            if not self._pause_reported:
                print(
                    "[NEXUS] Social autopilot paused after repeated browser failures; "
                    "start Chrome with --remote-debugging-port=9222."
                )
                self._pause_reported = True
            return {"ok": False, "error": "module paused after max retries", "module": "social_media_autopilot"}

        start_url = self._settings.get("start_url", "").strip()
        if not start_url:
            logger.info("Social autopilot: no start_url configured — idle tick")
            self._last_result = {"ok": True, "note": "no start_url, idle"}
            return self._last_result

        try:
            from browser.chrome_manager import ChromeManager
            cm = ChromeManager()
            launched = cm.launch()
            if not launched:
                err = f"Chrome launch failed: {cm.last_error}"
                logger.warning(err)
                self._retry_count += 1
                if self._retry_count >= self._max_retries:
                    self._paused = True
                self._last_result = {"ok": False, "error": err, "module": "social_media_autopilot"}
                return self._last_result

            self._retry_count = 0
            nav = cm.get(start_url)
            if not nav.get("ok"):
                err = f"Navigation failed: {nav.get('error', 'unknown')}"
                logger.warning("Social autopilot navigate error: %s", err)
                self._retry_count += 1
                if self._retry_count >= self._max_retries:
                    self._paused = True
                self._last_result = {"ok": False, "error": err, "module": "social_media_autopilot"}
                return self._last_result

            title = cm.get_title()
            url = cm.get_current_url()
            dry_run = bool(self._settings.get("dry_run", True))
            platforms: List[str] = self._settings.get("platforms", [])

            msg_parts = [f"Social autopilot OK — title='{title}' url='{url}'"]
            if platforms:
                msg_parts.append(f"platforms={platforms}")
            if dry_run:
                msg_parts.append("(dry_run=true — no publish actions taken)")
            logger.info(" ".join(msg_parts))

            self._last_result = {
                "ok": True,
                "title": title,
                "url": url,
                "platforms": platforms,
                "dry_run": dry_run,
                "module": "social_media_autopilot",
            }
            return self._last_result

        except Exception as exc:
            logger.error("Social autopilot tick exception: %s", exc, exc_info=True)
            self._retry_count += 1
            if self._retry_count >= self._max_retries:
                self._paused = True
            self._last_result = {"ok": False, "error": str(exc), "module": "social_media_autopilot"}
            return self._last_result

    def reset_retry(self) -> None:
        self._retry_count = 0
        self._paused = False
        self._pause_reported = False


class LocalReposManager:
    """Checks health of configured local repo roots via SystemOSWorker."""

    def __init__(self, roots: Optional[List[str]] = None, max_retries: int = 3):
        self._roots = list(roots) if roots else []
        self._max_retries = max_retries
        self._retry_count = 0
        self._last_result: Optional[Dict[str, Any]] = None

    @property
    def last_result(self) -> Optional[Dict[str, Any]]:
        return self._last_result

    def tick(self) -> Dict[str, Any]:
        if self._retry_count >= self._max_retries:
            logger.warning("Local repos manager exceeded max retries — skipping")
            self._retry_count = 0
            return {"ok": False, "error": "max retries exceeded", "module": "local_repos_manager"}

        try:
            from workers.system_os_worker import SystemOSWorker
            repo_root = str(Path(__file__).resolve().parents[2])
            targets = self._roots if self._roots else [repo_root]
            wos = SystemOSWorker(allowed_roots=targets)

            results: List[Dict[str, Any]] = []
            for root in targets:
                lst = wos.list_dir(root)
                if lst.get("ok"):
                    count = len(lst.get("entries", []))
                    results.append({"root": root, "ok": True, "entry_count": count})
                    logger.info("LocalReposManager OK — root='%s' entries=%d", root, count)
                else:
                    results.append({"root": root, "ok": False, "error": lst.get("error", "unknown")})
                    logger.warning("LocalReposManager failed for '%s': %s", root, lst.get("error"))

            all_ok = all(r["ok"] for r in results)
            if not all_ok:
                self._retry_count += 1
            else:
                self._retry_count = 0
            self._last_result = {"ok": all_ok, "checks": results, "module": "local_repos_manager"}
            return self._last_result

        except Exception as exc:
            logger.error("LocalReposManager tick exception: %s", exc, exc_info=True)
            self._retry_count += 1
            self._last_result = {"ok": False, "error": str(exc), "module": "local_repos_manager"}
            return self._last_result

    def reset_retry(self) -> None:
        self._retry_count = 0


class TradingMt5Watchdog:
    """Placeholder watchdog — harmless when enabled, does not import MT5."""

    def __init__(self, max_retries: int = 3):
        self._max_retries = max_retries
        self._warned = False
        self._last_result: Optional[Dict[str, Any]] = None

    @property
    def last_result(self) -> Optional[Dict[str, Any]]:
        return self._last_result

    def tick(self) -> Dict[str, Any]:
        if not self._warned:
            logger.info(
                "TradingMt5Watchdog: enabled but not fully implemented — placeholder mode (no MT5 imports)"
            )
            self._warned = True
        self._last_result = {
            "ok": True,
            "note": "placeholder — MT5 watchdog enabled but not fully implemented",
            "module": "trading_mt5_watchdog",
        }
        return self._last_result
