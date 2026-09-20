"""Lightweight base agent with start / tick / stop / event-loop lifecycle."""

import logging
import threading
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class BaseAgent:
    """Minimal agent base class. Subclasses override on_start / on_tick / on_stop / handle_event."""

    def __init__(self, name: str, tick_interval: float = 5.0):
        self.name = name
        self.tick_interval = tick_interval
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
        self.on_start()
        self._thread = threading.Thread(
            target=self._tick_loop,
            name=f"agent-{self.name}",
            daemon=True,
        )
        self._thread.start()
        logger.info("Agent %s started", self.name)

    def stop(self) -> None:
        with self._lock:
            self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=self.tick_interval * 3)
        try:
            self.on_stop()
        except Exception as exc:
            logger.warning("Agent %s on_stop raised: %s", self.name, exc)
        logger.info("Agent %s stopped", self.name)

    def is_running(self) -> bool:
        return self._running

    # ------------------------------------------------------------------
    # Event bus dispatch (override handle_event to react)
    # ------------------------------------------------------------------

    def dispatch_event(self, event_bus, event_type, payload: Optional[Dict] = None) -> None:
        """Publish an event through the given bus; safe to call from any thread."""
        payload = payload or {}
        try:
            event_bus.publish(event_type, payload)
        except Exception as exc:
            logger.warning("Event dispatch failed for %s: %s", event_type, exc)

    def handle_event(self, event_type, payload: Dict) -> None:
        """Override in subclass to react to events. Default: no-op."""
        pass

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------

    def on_start(self) -> None:
        """Called once when the agent starts. Override."""
        pass

    def on_tick(self) -> None:
        """Called each tick while running. Override."""
        pass

    def on_stop(self) -> None:
        """Called once when the agent stops. Override."""
        pass

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _tick_loop(self) -> None:
        last_tick = time.time()
        while self._running:
            now = time.time()
            elapsed = now - last_tick
            if elapsed >= self.tick_interval:
                last_tick = now
                try:
                    self.on_tick()
                except Exception as exc:
                    logger.error("Agent %s tick error: %s", self.name, exc, exc_info=True)
            else:
                time.sleep(max(0.05, self.tick_interval - elapsed))
