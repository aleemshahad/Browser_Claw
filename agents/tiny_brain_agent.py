"""TinyBrainAgent — central event-driven decision layer for NEXUS."""

import logging
import os
import time
from typing import Any, Dict, Optional

from agents.base_agent import BaseAgent
from core.state_manager import SystemStateManager, EventType
from core.event_types import TINY_BRAIN_DECISION, TINY_BRAIN_ACTION_RESULT, ESCALATION_REQUIRED, register_tiny_brain_events
from workers.desktop_vision_worker import DesktopVisionWorker
from workers.system_os_worker import SystemOSWorker
from workers.alert_bridge import AlertBridge

logger = logging.getLogger(__name__)

# Known operational modes
MODES = ("IDLE", "SOCIAL_OPS", "DEBUG_ENGINE", "DESKTOP_OPS")


class TinyBrainAgent(BaseAgent):
    """Lightweight FSM agent that orchestrates workers and escalation."""

    def __init__(
        self,
        vision_endpoint: str = "",
        vision_api_key: Optional[str] = None,
        discord_webhook: Optional[str] = None,
        default_mode: str = "IDLE",
        tick_interval: float = 5.0,
    ):
        super().__init__(name="tiny_brain", tick_interval=tick_interval)
        self.vision_endpoint = vision_endpoint
        self.vision_api_key = vision_api_key
        self.discord_webhook = discord_webhook or os.getenv("DISCORD_WEBHOOK_URL", "")
        self._default_mode = default_mode.upper() if default_mode else "IDLE"
        self._state: SystemStateManager = SystemStateManager()
        self._vision: Optional[DesktopVisionWorker] = None
        self._os_worker: Optional[SystemOSWorker] = None
        self._alerts: Optional[AlertBridge] = None
        self._last_tick_ts: float = 0.0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def on_start(self) -> None:
        register_tiny_brain_events(self._state.event_bus)
        self._vision = DesktopVisionWorker(
            vision_endpoint=self.vision_endpoint,
            vision_api_key=self.vision_api_key,
        )
        self._os_worker = SystemOSWorker()
        self._alerts = AlertBridge(discord_webhook_url=self.discord_webhook)
        self._state.set_mode(self._default_mode, step="INIT")
        logger.info("TinyBrainAgent started — mode=%s", self._default_mode)

    def on_stop(self) -> None:
        self._state.set_mode("IDLE", step="STOPPED")
        logger.info("TinyBrainAgent stopped")

    # ------------------------------------------------------------------
    # Tick — deterministic decision cycle
    # ------------------------------------------------------------------

    def on_tick(self) -> None:
        now = time.time()
        self._last_tick_ts = now
        state = self._state
        mode = state.current_mode
        step = state.active_step

        if state.escalation_pending:
            return

        # Publish heartbeat every tick
        state.heartbeat()

        if mode == "IDLE":
            self._tick_idle(state)
        elif mode == "SOCIAL_OPS":
            self._tick_social_ops(state, step)
        elif mode == "DEBUG_ENGINE":
            self._tick_debug_engine(state, step)
        elif mode == "DESKTOP_OPS":
            self._tick_desktop_ops(state, step)
        else:
            logger.warning("TinyBrain unknown mode: %s — resetting to IDLE", mode)
            state.set_mode("IDLE", step="UNKNOWN_MODE_RESET")

    # ------------------------------------------------------------------
    # Mode-specific tick logic
    # ------------------------------------------------------------------

    def _tick_idle(self, state: SystemStateManager) -> None:
        state.set_mode("IDLE", step="WAITING")

    def _tick_social_ops(self, state: SystemStateManager, step: str) -> None:
        action_key = f"SOCIAL_OPS:{step}:status_check"
        if state.should_escalate(action_key):
            self._do_escalate(state, action_key, "Social ops status check exceeded retries")
            return
        try:
            snap = state.get_snapshot()
            state.reset_retry(action_key)
            self.dispatch_event(
                state.event_bus,
                TINY_BRAIN_DECISION,
                {"mode": "SOCIAL_OPS", "step": step, "snapshot": snap},
            )
        except Exception as exc:
            state.increment_retry(action_key)
            logger.warning("Social ops tick failed: %s", exc)

    def _tick_debug_engine(self, state: SystemStateManager, step: str) -> None:
        action_key = f"DEBUG_ENGINE:{step}:diagnose"
        if state.should_escalate(action_key):
            self._do_escalate(state, action_key, "Debug engine diagnose exceeded retries")
            return
        try:
            if self._os_worker:
                diag = self._os_worker.run_cmd("echo NEXUS_DEBUG_OK")
                ok = diag.get("ok", False)
            else:
                ok = False
            if ok:
                state.reset_retry(action_key)
                self.dispatch_event(
                    state.event_bus,
                    TINY_BRAIN_ACTION_RESULT,
                    {"mode": "DEBUG_ENGINE", "step": step, "ok": True, "detail": diag.get("stdout", "")},
                )
            else:
                state.increment_retry(action_key)
                logger.warning("Debug diagnose returned not-ok")
        except Exception as exc:
            state.increment_retry(action_key)
            logger.warning("Debug engine tick error: %s", exc)

    def _tick_desktop_ops(self, state: SystemStateManager, step: str) -> None:
        action_key = f"DESKTOP_OPS:{step}:check"
        if state.should_escalate(action_key):
            self._do_escalate(state, action_key, "Desktop ops check exceeded retries")
            return
        try:
            if self._os_worker:
                result = self._os_worker.list_dir(os.getcwd())
                ok = result.get("ok", False)
            else:
                ok = False
            if ok:
                state.reset_retry(action_key)
                self.dispatch_event(
                    state.event_bus,
                    TINY_BRAIN_ACTION_RESULT,
                    {"mode": "DESKTOP_OPS", "step": step, "ok": True},
                )
            else:
                state.increment_retry(action_key)
        except Exception as exc:
            state.increment_retry(action_key)
            logger.warning("Desktop ops tick error: %s", exc)

    # ------------------------------------------------------------------
    # Event handling
    # ------------------------------------------------------------------

    def handle_event(self, event_type, payload: Dict) -> None:
        if event_type == EventType.SYSTEM_ERROR:
            current = self._state.current_mode
            if current != "DEBUG_ENGINE":
                logger.info("Received SYSTEM_ERROR — switching to DEBUG_ENGINE (was %s)", current)
                self._state.set_mode("DEBUG_ENGINE", step="ERROR_DIAGNOSE")
        elif event_type == EventType.SYSTEM_STATE_CHANGE:
            # Log but don't react further
            pass

    # ------------------------------------------------------------------
    # Escalation helper
    # ------------------------------------------------------------------

    def _do_escalate(self, state: SystemStateManager, action_key: str, reason: str) -> None:
        snapshot_path = None
        if self._vision:
            diag = self._vision.diagnose_error(reason)
            if diag.get("ok"):
                snapshot_path = diag.get("snapshot_path")
        state.mark_escalation(snapshot_path or "", reason)
        if self._alerts:
            self._alerts.escalate(
                title=f"[{state.current_mode}] {action_key}",
                summary=reason,
                snapshot_path=snapshot_path,
                mode=state.current_mode,
            )
        self.dispatch_event(
            state.event_bus,
            ESCALATION_REQUIRED,
            {"action_key": action_key, "reason": reason, "mode": state.current_mode},
        )

    # ------------------------------------------------------------------
    # Exposed helpers (for external callers)
    # ------------------------------------------------------------------

    def switch_mode(self, mode: str, step: str = "NONE") -> None:
        if mode.upper() in MODES:
            self._state.set_mode(mode.upper(), step)
        else:
            logger.warning("TinyBrain: unknown mode requested: %s", mode)

    def get_state_snapshot(self) -> Dict[str, Any]:
        return self._state.get_snapshot()
