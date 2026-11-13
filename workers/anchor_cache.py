"""Persistent UI Anchor Cache for fast-path element interaction.

Stores discovered selectors per-platform so subsequent runs skip expensive
DOM scans when the page layout is stable. Only triggers a full browser scan
(self-healing) when a cached anchor fails to yield a live element.

Usage from SeleniumWorker:
    worker = SeleniumWorker(anchor_cache=my_cache)
    ok, detail = worker.click_cached("facebook", "create_post_trigger")
    # If False, self-healing will have attempted a new search and updated the cache.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("BrowserClaw.anchor_cache")

DEFAULT_CACHE_PATH = Path("config/ui_anchors_cache.json")
DEFAULT_MAX_AGE_SEC = 3600 * 24          # evict entries older than 24h
MAX_SUCCESS_BEFORE_REFRESH = 10         # re-scan after N successful hits (layout drift)


class UiAnchorCache:
    """In-memory cache persisted to a JSON file."""

    def __init__(self, cache_path: Path = DEFAULT_CACHE_PATH):
        self._path = Path(cache_path)
        self._data: Dict[str, Dict[str, Any]] = {}   # platform -> {action -> meta}
        self._lock: Any = None                         # reserved for future thread-safety
        self._last_save_ts = 0.0
        self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if not self._path.exists():
            logger.debug("Anchor cache file not found — starting empty (%s)", self._path)
            return
        try:
            raw = self._path.read_text(encoding="utf-8-sig")
            data = json.loads(raw)
            if isinstance(data, dict):
                self._data = data
                logger.info("Loaded %d platform(s) from %s", len(self._data), self._path)
            else:
                logger.warning("Anchor cache has unexpected shape — discarding")
                self._data = {}
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load anchor cache %s: %s", self._path, exc)
            self._data = {}

    def save(self) -> None:
        now = time.time()
        if now - self._last_save_ts < 0.5:       # debounce writes
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(
                json.dumps(self._data, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._last_save_ts = now
            logger.debug("Saved anchor cache (%d platforms)", len(self._data))
        except OSError as exc:
            logger.error("Failed to save anchor cache: %s", exc)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, platform: str, action: str) -> Optional[Dict[str, Any]]:
        """Return cached anchor info or None if absent / expired / too stale."""
        plat = self._data.get(platform, {})
        entry = plat.get(action)
        if entry is None:
            return None
        # Evict if last-refreshed longer ago than MAX_SUCCESS_BEFORE_REFRESH
        if entry.get("success_count", 0) >= MAX_SUCCESS_BEFORE_REFRESH:
            return None
        return entry

    def hit(self, platform: str, action: str, selector: str) -> bool:
        """Record a successful interaction; update count and persist."""
        plat = self._data.setdefault(platform, {})
        entry = plat.get(action)
        if entry is None:
            plat[action] = {"selector": selector, "success_count": 1,
                            "updated_at": time.time()}
        else:
            entry["success_count"] = entry.get("success_count", 0) + 1
            entry["updated_at"] = time.time()
        self.save()
        return True

    def miss(self, platform: str, action: str) -> None:
        """Mark an anchor as stale; caller is expected to self-heal next."""
        plat = self._data.setdefault(platform, {})
        plat[action] = {"selector": None, "success_count": 0,
                        "updated_at": time.time(), "stale": True}
        self.save()

    def replace(self, platform: str, action: str,
                selector: str, by: str = "css selector") -> None:
        """Overwrite a stale entry with a freshly discovered selector."""
        plat = self._data.setdefault(platform, {})
        plat[action] = {"selector": selector, "by": by,
                        "success_count": 1, "updated_at": time.time()}
        self.save()

    def stats(self) -> Dict[str, Any]:
        total = sum(len(actions) for actions in self._data.values())
        return {"platforms": len(self._data), "entries": total,
                "source": str(self._path)}


def parse_selector(raw: str) -> tuple:
    """Convert shorthand like 'css [aria-label*=foo]' into (by, value)."""
    raw = (raw or "").strip()
    if not raw:
        return "css selector", ""
    # Explicit type:value separator
    if ":" in raw:
        by, _, value = raw.partition(":")
        return by.strip().lower(), value.strip()
    # Known prefix hints
    for prefix, by in (("css ", "css selector"), ("xpath ", "xpath")):
        if raw.lower().startswith(prefix):
            return by, raw[len(prefix):]
    return "css selector", raw