"""Persistent UI anchor cache for deterministic local exploration.

Stores working selectors per intent/platform so subsequent runs skip DOM scans
when the page layout is stable. Appends on success, reads most-recent for
fast-path reuse. Pure stdlib, atomic writes, BOM-free UTF-8, fail-soft.
"""

import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("BrowserClaw.anchors")

# Repo-root-relative default path (matches directive: config/ui_anchors_cache.json)
DEFAULT_CACHE_PATH = Path("config/ui_anchors_cache.json")
MAX_ENTRIES_PER_INTENT = 50


class AnchorCache:
    """In-memory cache persisted to JSON file with atomic writes."""

    def __init__(self, cache_path: Path = DEFAULT_CACHE_PATH):
        self._path = Path(cache_path)
        self._data: Dict[str, List[Dict[str, Any]]] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            logger.debug("Anchor cache not found at %s — starting empty", self._path)
            self._data = {}
            return
        try:
            raw = self._path.read_text(encoding="utf-8-sig")
            data = json.loads(raw)
            if isinstance(data, dict):
                # Accept both legacy dict format (platform->action->entry)
                # and the new list-per-intent format (intent->list[entry]).
                # We only write the new format; on read we normalize to lists.
                self._data = self._normalize(data)
                logger.info("Loaded anchor cache with %d intent(s) from %s",
                            len(self._data), self._path)
            else:
                logger.warning("Anchor cache has unexpected shape — starting empty")
                self._data = {}
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load anchor cache %s: %s — starting empty",
                           self._path, exc)
            self._data = {}

    def _normalize(self, data: Dict) -> Dict[str, List[Dict[str, Any]]]:
        """Normalize legacy shapes to the list-per-intent format.

        Legacy (UiAnchorCache): {"facebook": {"create_post": {"selector": ...}}}
        Legacy (skills.handlers): {"facebook_composer": [{"selector": ...}]}
        New format: {"TEXTBOX": [{"selector":..., "platform":..., "at":...}]}
        """
        out: Dict[str, List[Dict[str, Any]]] = {}
        for key, value in data.items():
            if key in ("_meta",):
                continue
            if isinstance(value, list):
                # Already list format (skills.handlers style)
                out[key] = [e for e in value if isinstance(e, dict)]
            elif isinstance(value, dict):
                # Legacy platform->action dict: convert to list entries
                for platform, actions in value.items():
                    if isinstance(actions, dict):
                        for action, entry in actions.items():
                            if isinstance(entry, dict) and entry.get("selector"):
                                out.setdefault(action.upper(), []).append({
                                    "selector": entry["selector"],
                                    "platform": platform,
                                    "at": entry.get("updated_at", time.time()),
                                })
        return out

    def _save_atomic(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            # Write to temp file in same dir, then atomic replace.
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self._path.parent,
                delete=False, suffix=".tmp"
            ) as tmp:
                json.dump(self._data, tmp, indent=2, ensure_ascii=False)
                tmp.write("\n")
                tmp_name = tmp.name
            os.replace(tmp_name, self._path)
            logger.debug("Saved anchor cache (%d intents) to %s",
                         len(self._data), self._path)
        except OSError as exc:
            logger.error("Failed to save anchor cache: %s", exc)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record_working_anchor(self, intent: str, selector: str,
                              platform: str = "") -> bool:
        """Append a working selector for the given intent/platform.

        This is called when the local explorer successfully clicks an element.
        Deduplicates exact (platform, selector) repeats and caps history.
        """
        if not selector:
            return False
        intent = intent.upper()
        entry = {
            "selector": selector,
            "platform": platform or "",
            "at": time.time(),
        }
        lst = self._data.setdefault(intent, [])
        # Dedupe: don't record identical (platform, selector) adjacent
        if lst and lst[-1].get("selector") == selector and lst[-1].get("platform") == (platform or ""):
            return True
        lst.append(entry)
        # Cap history
        if len(lst) > MAX_ENTRIES_PER_INTENT:
            lst[:] = lst[-MAX_ENTRIES_PER_INTENT:]
        self._save_atomic()
        return True

    def best_selector(self, intent: str, platform: str = "") -> Optional[str]:
        """Return the most recent working selector for intent.

        If `platform` is given, first tries to find a platform-specific entry.
        Falls back to the most recent any-platform entry if none found.
        """
        lst = self._data.get(intent.upper(), [])
        if not lst:
            return None
        if platform:
            for entry in reversed(lst):
                if entry.get("platform", "") == platform:
                    return entry.get("selector")
            # No platform-specific entry: fall back to most recent any-platform
            return lst[-1].get("selector")
        return lst[-1].get("selector")

    def clear_intent(self, intent: str) -> None:
        """Remove all entries for an intent (e.g. after a major layout change)."""
        self._data.pop(intent.upper(), None)
        self._save_atomic()

    def stats(self) -> Dict[str, Any]:
        total = sum(len(v) for v in self._data.values())
        return {"intents": len(self._data), "entries": total,
                "source": str(self._path)}


# Module-level default instance for convenience.
_DEFAULT_CACHE: Optional[AnchorCache] = None


def get_cache(cache_path: Path = DEFAULT_CACHE_PATH) -> AnchorCache:
    """Return the default AnchorCache instance (singleton per path)."""
    global _DEFAULT_CACHE
    if _DEFAULT_CACHE is None or _DEFAULT_CACHE._path != Path(cache_path):
        _DEFAULT_CACHE = AnchorCache(cache_path)
    return _DEFAULT_CACHE


def record_working_anchor(intent: str, selector: str, platform: str = "",
                          cache_path: Path = DEFAULT_CACHE_PATH) -> bool:
    """Convenience function: record a working anchor using the default cache."""
    return get_cache(cache_path).record_working_anchor(intent, selector, platform)


def best_selector(intent: str, platform: str = "",
                  cache_path: Path = DEFAULT_CACHE_PATH) -> Optional[str]:
    """Convenience function: get best anchor using the default cache."""
    return get_cache(cache_path).best_selector(intent, platform)


def clear_intent(intent: str, cache_path: Path = DEFAULT_CACHE_PATH) -> None:
    """Convenience function: clear an intent using the default cache."""
    get_cache(cache_path).clear_intent(intent)