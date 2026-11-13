"""System state manager with singleton pattern, FSM phases, and event bus."""

import threading
import time
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class SystemPhase(Enum):
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    ERROR = "ERROR"
    SHUTTING_DOWN = "SHUTTING_DOWN"


class EventType(Enum):
    SYSTEM_STATE_CHANGE = "SYSTEM_STATE_CHANGE"
    SYSTEM_HEARTBEAT = "SYSTEM_HEARTBEAT"
    SYSTEM_ERROR = "SYSTEM_ERROR"
    TASK_STARTED = "TASK_STARTED"
    TASK_COMPLETED = "TASK_COMPLETED"
    TASK_FAILED = "TASK_FAILED"
    ESCALATION_PENDING = "ESCALATION_PENDING"


class EventBus:
    """Lightweight pub/sub event bus using stdlib only."""

    def __init__(self):
        self._listeners: Dict[EventType, List[Callable]] = {
            et: [] for et in EventType
        }
        self._lock = threading.Lock()

    def subscribe(self, event_type: EventType, callback: Callable) -> None:
        with self._lock:
            self._listeners[event_type].append(callback)

    def unsubscribe(self, event_type: EventType, callback: Callable) -> None:
        with self._lock:
            if callback in self._listeners.get(event_type, []):
                self._listeners[event_type].remove(callback)

    def publish(self, event_type: EventType, payload: Optional[Dict] = None) -> None:
        with self._lock:
            callbacks = list(self._listeners.get(event_type, []))
        payload = payload or {}
        for cb in callbacks:
            try:
                cb(event_type, payload)
            except Exception:
                pass


class SystemStateManager:
    """Singleton state manager with thread-safe FSM and escalation tracking."""

    _instance = None
    _init_lock = threading.Lock()
    _initialized = False

    def __new__(cls):
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, fail_safe_limit: Optional[int] = None):
        if SystemStateManager._initialized:
            return
        SystemStateManager._initialized = True

        self._lock = threading.RLock()
        self._phase = SystemPhase.IDLE
        self._current_mode: str = "IDLE"
        self._active_step: str = "NONE"
        self._retry_counters: Dict[str, int] = {}
        self._fail_safe_limit: int = fail_safe_limit if fail_safe_limit is not None else 3
        self._last_snapshot_path: Optional[str] = None
        self._escalation_pending: bool = False
        self._escalation_summary: str = ""
        self._last_heartbeat_ts: float = time.time()
        self._start_ts: float = time.time()

        self.event_bus = EventBus()

        self._risk_metrics = {
            "consecutive_failures": 0,
            "total_actions": 0,
            "total_failures": 0,
            "total_rewards": 0.0,
        }

    # ------------------------------------------------------------------
    # Fail-safe limit (wired from browserclaw_control.json fail_safe.max_retries)
    # ------------------------------------------------------------------

    def set_fail_safe_limit(self, limit: int) -> None:
        """Update the retry threshold after construction (singleton-safe)."""
        with self._lock:
            self._fail_safe_limit = limit

    # ------------------------------------------------------------------
    # Phase / mode
    # ------------------------------------------------------------------

    def set_phase(self, phase: SystemPhase) -> None:
        with self._lock:
            old = self._phase
            self._phase = phase
            self._last_heartbeat_ts = time.time()
        self.event_bus.publish(EventType.SYSTEM_STATE_CHANGE, {
            "old_phase": old.value,
            "new_phase": phase.value,
        })

    def set_mode(self, mode: str, step: str = "NONE") -> None:
        with self._lock:
            self._current_mode = mode
            self._active_step = step
            self._last_heartbeat_ts = time.time()
        self.event_bus.publish(EventType.SYSTEM_STATE_CHANGE, {
            "mode": mode,
            "step": step,
            "phase": self._phase.value,
        })

    # ------------------------------------------------------------------
    # Retry tracking
    # ------------------------------------------------------------------

    def increment_retry(self, action_key: str) -> int:
        with self._lock:
            self._retry_counters[action_key] = self._retry_counters.get(action_key, 0) + 1
            count = self._retry_counters[action_key]
            self._risk_metrics["consecutive_failures"] += 1
            self._risk_metrics["total_failures"] += 1
        return count

    def reset_retry(self, action_key: str) -> None:
        with self._lock:
            self._retry_counters.pop(action_key, None)
            self._risk_metrics["consecutive_failures"] = 0

    def get_retry_count(self, action_key: str) -> int:
        with self._lock:
            return self._retry_counters.get(action_key, 0)

    def should_escalate(self, action_key: str) -> bool:
        with self._lock:
            return self._retry_counters.get(action_key, 0) >= self._fail_safe_limit

    # ------------------------------------------------------------------
    # Escalation
    # ------------------------------------------------------------------

    def mark_escalation(self, snapshot_path: str, summary: str) -> None:
        with self._lock:
            self._last_snapshot_path = snapshot_path
            self._escalation_pending = True
            self._escalation_summary = summary
            self._phase = SystemPhase.PAUSED
            self._last_heartbeat_ts = time.time()
        self.event_bus.publish(EventType.SYSTEM_ERROR, {
            "snapshot_path": snapshot_path,
            "summary": summary,
        })
        self.event_bus.publish(EventType.ESCALATION_PENDING, {
            "snapshot_path": snapshot_path,
            "summary": summary,
            "phase": SystemPhase.PAUSED.value,
        })

    def clear_escalation(self) -> None:
        with self._lock:
            self._escalation_pending = False
            self._escalation_summary = ""
            self._last_snapshot_path = None

    # ------------------------------------------------------------------
    # Heartbeat / metrics
    # ------------------------------------------------------------------

    def heartbeat(self) -> None:
        with self._lock:
            self._last_heartbeat_ts = time.time()
            self._risk_metrics["total_actions"] += 1
        self.event_bus.publish(EventType.SYSTEM_HEARTBEAT, {
            "mode": self._current_mode,
            "step": self._active_step,
            "phase": self._phase.value,
        })

    def record_reward(self, reward: float) -> None:
        with self._lock:
            self._risk_metrics["total_rewards"] += reward

    # ------------------------------------------------------------------
    # Snapshot / state
    # ------------------------------------------------------------------

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "phase": self._phase.value,
                "current_mode": self._current_mode,
                "active_step": self._active_step,
                "consecutive_failures": self._risk_metrics["consecutive_failures"],
                "total_actions": self._risk_metrics["total_actions"],
                "total_failures": self._risk_metrics["total_failures"],
                "total_rewards": self._risk_metrics["total_rewards"],
                "escalation_pending": self._escalation_pending,
                "escalation_summary": self._escalation_summary,
                "last_snapshot_path": self._last_snapshot_path,
                "uptime_sec": round(time.time() - self._start_ts, 2),
                "retry_counters": dict(self._retry_counters),
            }

    def reset(self) -> None:
        with self._lock:
            self._phase = SystemPhase.IDLE
            self._current_mode = "IDLE"
            self._active_step = "NONE"
            self._retry_counters.clear()
            self._last_snapshot_path = None
            self._escalation_pending = False
            self._escalation_summary = ""
            self._last_heartbeat_ts = time.time()
            self._start_ts = time.time()
            self._risk_metrics = {
                "consecutive_failures": 0,
                "total_actions": 0,
                "total_failures": 0,
                "total_rewards": 0.0,
            }

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def current_mode(self) -> str:
        with self._lock:
            return self._current_mode

    @property
    def active_step(self) -> str:
        with self._lock:
            return self._active_step

    @property
    def escalation_pending(self) -> bool:
        with self._lock:
            return self._escalation_pending

    @property
    def last_snapshot_path(self) -> Optional[str]:
        with self._lock:
            return self._last_snapshot_path

    @property
    def phase(self) -> SystemPhase:
        with self._lock:
            return self._phase
