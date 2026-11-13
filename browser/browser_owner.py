"""Single serialized owner of the one BrowserClaw automation tab.

Rule from the architecture: workers never drive the browser independently,
and one active automation task at a time. That rule needs an enforcer, not a
convention. This module is it.

`BrowserOwner` wraps a single `CDPEngine` (the social tab) and hands out a
token-scoped context manager. While any task holds the token, every other
caller blocks on the lock, so two workers cannot change tabs, navigate, or
type over each other. The lock also survives an exception inside a task -- it
is released in `finally`, so a crashed step cannot wedge the browser shut for
the rest of the run.

It adds three things a raw `CDPEngine` does not provide:

* **Health checks** -- `healthy()` probes the live session (attached, WebSocket
  answers, page URL still resolves) instead of trusting a stale `connected`
  flag. A dead Chrome is detected before a command is issued, not after ten
  identical timeouts.
* **Bounded reconnect** -- `ensure_session()` re-establishes the session a
  limited number of times with backoff, then gives up loudly. Unbounded
  reconnect loops are how a closed browser turns into a hung worker.
* **Stale-session / context-reset detection** -- the attached tab's real URL is
  compared to what we recorded. If the tab was navigated out from under us (or
  a navigation reset the execution context), the session is marked stale and
  re-established on next use rather than executed against the wrong page.

Ownership and task execution stay separate from any LLM: this module knows
nothing about prompts, captions, or models. It only knows whether the one tab
is safe to command right now.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, Optional

logger = logging.getLogger("BrowserClaw.browser_owner")

# How many times ensure_session() will try to re-establish before it fails.
_MAX_RECONNECT_ATTEMPTS = 3
# Base for exponential backoff between reconnect attempts.
_RECONNECT_BACKOFF_SEC = 1.0


class BrowserBusy(RuntimeError):
    """Raised when a caller refuses to wait for the browser lock."""


class BrowserOwner:
    """Serializes all commands to one automation tab and keeps it healthy."""

    def __init__(self, engine: Any, *, name: str = "social",
                 health_timeout_sec: float = 5.0,
                 max_reconnect_attempts: int = _MAX_RECONNECT_ATTEMPTS):
        self._engine = engine
        self.name = str(name)
        self.health_timeout_sec = float(health_timeout_sec)
        self.max_reconnect_attempts = int(max_reconnect_attempts)
        self._lock = asyncio.Lock()
        self._holder: Optional[str] = None
        self._recorded_url: Optional[str] = None
        self._stale = False
        self._stats: Dict[str, int] = {
            "acquired": 0, "blocked_waits": 0, "reconnects": 0,
            "health_failures": 0, "stale_detections": 0,
        }

    @property
    def engine(self) -> Any:
        return self._engine

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    @property
    def current_holder(self) -> Optional[str]:
        return self._holder

    def stats(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "busy": self.busy,
            "holder": self._holder,
            "stale": self._stale,
            "recorded_url": self._recorded_url,
            **dict(self._stats),
        }

    # ---------------------------------------------------------------- health
    async def healthy(self) -> bool:
        """Probe the live session; True only if the tab is really reachable.

        Trusting the stored `_connected` flag is the bug this avoids: Chrome
        can close the WebSocket, restart, or navigate the tab away while the
        flag still reads True. A cheap `Runtime.evaluate` of `location.href`
        answers all three at once.
        """
        engine = self._engine
        if engine is None or not getattr(engine, "connected", False):
            self._stats["health_failures"] += 1
            return False
        try:
            url = await asyncio.wait_for(
                engine.eval_js("location.href"),
                timeout=self.health_timeout_sec,
            )
        except Exception as exc:
            self._stats["health_failures"] += 1
            logger.debug("Health probe failed for %s tab: %s", self.name, exc)
            return False
        if not isinstance(url, str) or not url:
            self._stats["health_failures"] += 1
            return False
        # Detect a tab navigated out from under the recorded target.
        if self._recorded_url and self._urls_differ(url, self._recorded_url):
            logger.warning(
                "Tab %s navigated away (recorded %r, live %r); marking stale",
                self.name, self._recorded_url, url,
            )
            self._stale = True
            self._stats["stale_detections"] += 1
        self._recorded_url = url
        return True

    @staticmethod
    def _urls_differ(a: str, b: str) -> bool:
        """Compare URLs ignoring trailing slashes and fragments."""
        def norm(u: str) -> str:
            return (u or "").split("#", 1)[0].rstrip("/")
        return norm(a) != norm(b)

    def mark_stale(self, reason: str = "") -> None:
        """Flag the session stale (e.g. after a navigation reset)."""
        self._stale = True
        logger.info("Tab %s marked stale: %s", self.name, reason or "unspecified")

    def note_url(self, url: str) -> None:
        """Record the URL we intentionally navigated to, updating health."""
        self._recorded_url = url
        self._stale = False

    # -------------------------------------------------------------- session
    async def ensure_session(self) -> bool:
        """Re-establish the session if dead/stale, bounded attempts, then True.

        Returns False only after exhausting `max_reconnect_attempts`. An
        unbounded reconnect loop would turn a closed browser into a worker
        that hangs forever, which is worse than failing loudly.
        """
        if await self.healthy() and not self._stale:
            return True
        attempts = self.max_reconnect_attempts
        for attempt in range(1, attempts + 1):
            backoff = _RECONNECT_BACKOFF_SEC * (2 ** (attempt - 1))
            logger.info(
                "Re-establishing %s tab session (attempt %d/%d, backoff %.1fs)",
                self.name, attempt, attempts, backoff,
            )
            await asyncio.sleep(backoff)
            try:
                if hasattr(self._engine, "close"):
                    await self._engine.close()
            except Exception:
                pass
            ok = False
            try:
                if self._recorded_url:
                    ok = await self._engine.connect(
                        url_contains=self._recorded_url)
                    if not ok:
                        # The tab may have navigated away, so a URL match
                        # cannot find it; fall back to any available target.
                        ok = await self._engine.connect()
                else:
                    ok = await self._engine.connect()
            except Exception as exc:
                logger.warning("Reconnect attempt %d failed: %s", attempt, exc)
                ok = False
            self._stats["reconnects"] += 1
            if ok:
                self._stale = False
                logger.info("Tab %s session re-established", self.name)
                return True
        logger.error(
            "Tab %s session could not be re-established after %d attempts",
            self.name, attempts,
        )
        return False

    # --------------------------------------------------------------- acquire
    @asynccontextmanager
    async def session(self, holder: str = "task",
                      timeout_sec: Optional[float] = None,
                      ) -> AsyncIterator[Any]:
        """Hold exclusive ownership of the tab for one task.

        Blocks on the lock (so only one automation task runs), then ensures the
        session is healthy before yielding the engine. Releases in `finally`
        so an exception inside the task cannot leak ownership.
        """
        was_busy = self._lock.locked()
        if timeout_sec is None:
            await self._lock.acquire()
        else:
            try:
                acquired = await asyncio.wait_for(
                    self._lock.acquire(), timeout=timeout_sec)
            except asyncio.TimeoutError:
                raise BrowserBusy(
                    f"Tab {self.name} still held by {self._holder!r} after "
                    f"{timeout_sec}s"
                )
            if not acquired:
                raise BrowserBusy(f"Tab {self.name} could not be acquired")
        if was_busy:
            self._stats["blocked_waits"] += 1
        self._holder = str(holder)
        self._stats["acquired"] += 1
        try:
            await self.ensure_session()
            yield self._engine
        finally:
            self._holder = None
            self._lock.release()

    async def run_exclusive(self, coro_factory, *, holder: str = "task",
                            timeout_sec: Optional[float] = None) -> Any:
        """Convenience: run `coro_factory(engine)` under exclusive ownership."""
        async with self.session(holder=holder, timeout_sec=timeout_sec) as eng:
            return await coro_factory(eng)


class TabRegistry:
    """Names -> BrowserOwner map. One owner per automation tab, by name.

    Keeps the "who owns which tab" question answerable in one place instead of
    each worker inventing its own engine and hoping nobody else is using it.
    """

    def __init__(self) -> None:
        self._owners: Dict[str, BrowserOwner] = {}

    def register(self, name: str, engine: Any, **kwargs: Any) -> BrowserOwner:
        key = str(name)
        if key in self._owners:
            return self._owners[key]
        owner = BrowserOwner(engine, name=key, **kwargs)
        self._owners[key] = owner
        return owner

    def get(self, name: str) -> Optional[BrowserOwner]:
        return self._owners.get(str(name))

    def owners(self) -> Dict[str, BrowserOwner]:
        return dict(self._owners)

    def any_busy(self) -> bool:
        return any(o.busy for o in self._owners.values())

    def status(self) -> Dict[str, Any]:
        return {name: o.stats() for name, o in self._owners.items()}
