"""MT5 Win32 Watchdog for BrowserClaw v09.

Lightweight non-blocking worker for MetaTrader 5.
Uses Win32 API (win32gui) to verify MT5 terminal window
existence and foreground state. Uses the MetaTrader5
python module for <5ms IPC to pull account equity and
open trade tickets. Dumps state to tmp_snapshots/mt5_state.json.
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import win32gui
import win32process

logger = logging.getLogger("BrowserClaw.mt5")

MT5_WINDOW_CLASS = "MetaQuotes::Terminal"
STATE_FILE = Path("tmp_snapshots/mt5_state.json")

try:
    import MetaTrader5 as mt5
    _HAS_MT5 = True
except ImportError:
    _HAS_MT5 = False
    logger.warning("MetaTrader5 module not available; using Win32-only mode")


class MT5Win32Watchdog:
    """Non-blocking MT5 terminal watchdog."""

    def __init__(self, state_path: str = "tmp_snapshots/mt5_state.json"):
        self.state_path = Path(state_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.last_window_handle: Optional[int] = None
        self.last_foreground_pid: int = 0
        self.equity: Optional[float] = None
        self.account_info: Optional[Dict] = None
        self.open_positions: List[Dict] = []
        self.last_update: float = 0.0
        self._cache_ttl_sec = 5.0

    def is_mt5_running(self) -> bool:
        """Check if MT5 terminal window exists via Win32."""
        hwnd = win32gui.FindWindow(MT5_WINDOW_CLASS, None)
        if hwnd == 0:
            # Try alternative class names
            hwnd = self._find_mt5_window()
        self.last_window_handle = hwnd
        return hwnd != 0

    def _find_mt5_window(self) -> int:
        """Find MT5 window by iterating all top-level windows."""
        hwnd_found = 0

        def _enum_callback(hwnd, results):
            class_name = win32gui.GetClassName(hwnd)
            if "MetaQuotes" in class_name or "Terminal" in class_name:
                results.append(hwnd)
            return True

        results: List[int] = []
        win32gui.EnumWindows(_enum_callback, results)
        return results[0] if results else 0

    def is_foreground(self) -> bool:
        """Check if MT5 window is the foreground window."""
        hwnd = self.last_window_handle or win32gui.FindWindow(MT5_WINDOW_CLASS, None)
        if hwnd == 0:
            return False
        foreground = win32gui.GetForegroundWindow()
        _, foreground_pid = win32process.GetWindowThreadProcessId(foreground)
        _, mt5_pid = win32process.GetWindowThreadProcessId(hwnd)
        self.last_foreground_pid = foreground_pid
        return foreground_pid == mt5_pid

    def pull_account_info(self) -> Optional[Dict]:
        """Pull account equity and basic info via MetaTrader5 IPC (<5ms)."""
        if not _HAS_MT5:
            return None
        try:
            if not mt5.initialize():
                return None
            account = mt5.account_info()
            if account is None:
                return None
            self.account_info = {
                "balance": account.balance,
                "equity": account.equity,
                "profit": account.profit,
                "margin_free": account.margin_free,
                "leverage": account.leverage,
                "currency": account.currency,
                "name": account.name,
                "server": account.server,
            }
            self.equity = account.equity
            return self.account_info
        except Exception as e:
            logger.error("MT5 account info pull failed: %s", e)
            return None
        finally:
            try:
                mt5.shutdown()
            except Exception:
                pass

    def pull_open_positions(self) -> List[Dict]:
        """Pull open trade tickets via MetaTrader5 IPC."""
        if not _HAS_MT5:
            return []
        try:
            if not mt5.initialize():
                return []
            positions = mt5.positions_get()
            result = []
            if positions:
                for pos in positions:
                    result.append({
                        "ticket": pos.ticket,
                        "symbol": pos.symbol,
                        "type": pos.type,
                        "volume": pos.volume,
                        "price_open": pos.price_open,
                        "price_current": pos.price_current,
                        "profit": pos.profit,
                        "sl": pos.sl,
                        "tp": pos.tp,
                    })
            self.open_positions = result
            return result
        except Exception as e:
            logger.error("MT5 positions pull failed: %s", e)
            return []
        finally:
            try:
                mt5.shutdown()
            except Exception:
                pass

    def check(self) -> Dict[str, Any]:
        """Run one full MT5 health check cycle (<5ms target).

        Returns status dict and dumps to tmp_snapshots/mt5_state.json.
        """
        start = time.monotonic()
        window_running = self.is_mt5_running()
        foreground = self.is_foreground()

        # Only pull account info if window is visible and enough time passed
        now = time.monotonic()
        if window_running and (now - self.last_update > self._cache_ttl_sec):
            account = self.pull_account_info()
            positions = self.pull_open_positions()
            self.last_update = now
        else:
            account = self.account_info
            positions = self.open_positions

        elapsed_ms = (time.monotonic() - start) * 1000

        state = {
            "timestamp": time.time(),
            "mt5_window_exists": window_running,
            "mt5_foreground": foreground,
            "account_info": account,
            "open_positions": positions,
            "equity": self.equity,
            "check_elapsed_ms": round(elapsed_ms, 2),
            "has_metatrader5_module": _HAS_MT5,
        }

        self._dump_state(state)
        logger.info("MT5 check: window=%s, foreground=%s, equity=%.2f, elapsed=%.1fms",
                     window_running, foreground, self.equity or 0, elapsed_ms)
        return state

    def _dump_state(self, state: Dict[str, Any]) -> None:
        """Dump state to tmp_snapshots/mt5_state.json."""
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.state_path, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, default=str)
        except Exception as e:
            logger.error("Failed to dump MT5 state: %s", e)

    def get_status(self) -> str:
        """Get a quick human-readable status string."""
        if not self.is_mt5_running():
            return "MT5_NOT_RUNNING"
        if not self.is_foreground():
            return "MT5_RUNNING_NOT_FOREGROUND"
        return f"MT5_RUNNING_FOREGROUND equity={self.equity}"
