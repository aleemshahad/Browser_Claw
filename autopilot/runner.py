"""AutopilotRunner — reads browserclaw_control.json, starts enabled modules, loops.

Primary entry point for BrowserClaw: edit browserclaw_control.json toggles then run
`python main.py`. No interactive prompts.
"""

import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("BrowserClaw.autopilot")


class AutopilotRunner:
    """Drives enabled autopilot modules in a loop governed by browserclaw_control.json."""

    def __init__(self, config: Dict[str, Any]):
        self._cfg = config
        self._running = False
        self._stop_event = threading.Event()

        # Wire fail_safe.max_retries into SystemStateManager singleton
        self._fail_safe_limit: int = int(config.get("fail_safe", {}).get("max_retries", 3))
        self._alert_on_failure: bool = bool(config.get("fail_safe", {}).get("alert_on_failure", True))
        self._pause_on_escalation: bool = bool(config.get("fail_safe", {}).get("pause_on_escalation", True))

        # Resolve Discord webhook from env var named in config
        from core.control_loader import resolve_discord_webhook
        self._discord_webhook = resolve_discord_webhook(config)

        # Apply browser config so ChromeManager uses the control-file paths
        from core.control_loader import apply_browser_config_to_chrome_manager
        apply_browser_config_to_chrome_manager(config)

        # Initialise TinyBrainAgent with resolved webhook
        from agents.tiny_brain_agent import TinyBrainAgent
        self._agent = TinyBrainAgent(
            discord_webhook=self._discord_webhook,
            default_mode="IDLE",
            tick_interval=float(config.get("runtime", {}).get("tick_seconds", 10)),
            config=config,
        )

        # Build module instances keyed by module name
        self._modules: Dict[str, Any] = {}
        from autopilot.modules import MODULE_FACTORIES
        active = config.get("active_modules", {})
        max_retries = self._fail_safe_limit
        social_cfg = config.get("social_settings", {})
        browser_roots = [str(Path(__file__).resolve().parents[2])]
        repos_roots = config.get("repos_roots", browser_roots)

        if active.get("social_media_autopilot"):
            self._modules["social_media_autopilot"] = MODULE_FACTORIES["social_media_autopilot"](
                settings=social_cfg, max_retries=max_retries
            )
        if active.get("trading_mt5_watchdog"):
            self._modules["trading_mt5_watchdog"] = MODULE_FACTORIES["trading_mt5_watchdog"](
                max_retries=max_retries
            )
        if active.get("local_repos_manager"):
            self._modules["local_repos_manager"] = MODULE_FACTORIES["local_repos_manager"](
                roots=repos_roots, max_retries=max_retries
            )
        if active.get("skill_mission_runner"):
            self._modules["skill_mission_runner"] = MODULE_FACTORIES["skill_mission_runner"](
                config=self._cfg, max_retries=max_retries
            )

        self._enabled_count = len(self._modules)
        logger.info("AutopilotRunner initialised — enabled modules: %s", list(self._modules.keys()))

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the autopilot loop. Blocks until stop() is called or SIGINT."""
        self._running = True
        self._agent.start()
        logger.info("BrowserClaw Autopilot started — %d module(s) enabled", self._enabled_count)
        print("BrowserClaw AUTOPILOT RUNNING")
        print(f"  Modules : {list(self._modules.keys())}")
        print(f"  Loop    : {'on' if self._cfg.get('runtime', {}).get('loop', True) else 'off'}")
        print(f"  Tick    : {self._cfg.get('runtime', {}).get('tick_seconds', 10)}s")
        print(f"  Discord : {'enabled' if self._discord_webhook else 'disabled'}")

        try:
            self._run_loop()
        except KeyboardInterrupt:
            logger.info("KeyboardInterrupt received — stopping autopilot")
            print("\n[BrowserClaw] Interrupted by user.")
        finally:
            self.stop()

    def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        try:
            self._agent.stop()
        except Exception as exc:
            logger.warning("Agent stop error: %s", exc)
        logger.info("Autopilot stopped")
        print("[BrowserClaw] Autopilot stopped.")

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def _run_loop(self) -> None:
        tick_sec = float(self._cfg.get("runtime", {}).get("tick_seconds", 10))
        do_loop = bool(self._cfg.get("runtime", {}).get("loop", True))
        iteration = 0

        while self._running:
            iteration += 1
            snap = self._agent.get_state_snapshot()

            if snap.get("escalation_pending") and self._pause_on_escalation:
                logger.info("Escalation pending — autopilot paused (pause_on_escalation=true)")
                print(f"[BrowserClaw] ESCALATION ACTIVE — paused. Summary: {snap.get('escalation_summary', '')}")
                if self._alert_on_failure and self._discord_webhook:
                    self._send_alert("Escalation Paused", snap.get("escalation_summary", "unknown"))
                time.sleep(tick_sec)
                continue

            # Run each enabled module
            for name, mod in self._modules.items():
                result = mod.tick()
                ok = result.get("ok", False)
                if ok:
                    mod.reset_retry()
                    logger.info("[%s] tick OK — %s", name, result.get("note", result.get("url", "")))
                else:
                    err = result.get("error", "unknown")
                    retries = getattr(mod, "_retry_count", 0)
                    logger.warning("[%s] tick FAILED (%d/%d) — %s", name, retries, self._fail_safe_limit, err)
                    if retries >= self._fail_safe_limit and self._alert_on_failure:
                        self._send_alert(f"{name} failed", err)

            # After one full cycle, log summary and wait
            total_actions = snap.get("total_actions", 0)
            phase = snap.get("phase", "IDLE")
            mode = snap.get("current_mode", "IDLE")
            print(f"[BrowserClaw] tick #{iteration} phase={phase} mode={mode} actions={total_actions}")

            if not do_loop:
                break
            self._stop_event.wait(timeout=tick_sec)

    # ------------------------------------------------------------------
    # Alert helper
    # ------------------------------------------------------------------

    def _send_alert(self, title: str, summary: str) -> None:
        if not self._discord_webhook:
            return
        try:
            from workers.alert_bridge import AlertBridge
            bridge = AlertBridge(discord_webhook_url=self._discord_webhook)
            bridge.escalate(title=title, summary=summary, mode="AUTOPILOT")
        except Exception as exc:
            logger.warning("Alert send failed: %s", exc)
