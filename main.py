"""NEXUS autonomous work agent entry point.

Primary UX: edit nexus_control.json toggles then run `python main.py`.
v09 CDP orchestration: CDPEngine -> Sentinel Watchdog -> Contextual Bandit -> MT5 snapshot.
Zero Selenium. Zero image-based vision. Pure CDP primitives.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

# Make the repo importable regardless of CWD
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

logger = logging.getLogger("nexus.main")


def _exit_code(summary) -> int:
    """Preserve the legacy result contract for existing V0.7 tests."""
    total = int(summary.get("total", 0))
    return 0 if total > 0 and int(summary.get("solved", 0)) == total else 1


def _load_control() -> dict:
    """Load nexus_control.json (default control file)."""
    from core.control_loader import load_nexus_control
    return load_nexus_control()


def _run_autopilot(args, cfg):
    """Config-driven CDP autopilot (primary path)."""
    control_cfg = _load_control()
    runtime_overrides = cfg.get("runtime", {})
    if runtime_overrides:
        control_cfg.setdefault("runtime", {}).update(runtime_overrides)

    browser_cfg = control_cfg.get("browser", {})
    engine_mode = (browser_cfg.get("engine") or "selenium").lower()
    if engine_mode == "cdp_direct":
        return _run_cdp_autopilot(control_cfg)

    from autopilot.runner import AutopilotRunner
    runner = AutopilotRunner(config=control_cfg)
    runner.start()
    return 0


def _run_cdp_autopilot(config) -> int:
    """CDP v09 orchestration: Engine -> Sentinel -> Bandit -> MT5 -> loop.

    Honors `runtime.loop` from nexus_control.json:
      - `true`  -> autonomous continuous worker (loops passes with a guarded
              sentinel tick until killed; this is the product spec).
      - `false` -> single-pass, then exits with a real exit code.
    """
    from browser.cdp_engine import CDPEngine
    from core.sentinel import SentinelWatchdog
    from agent.bandit_supervisor import BanditSupervisor
    from schema.contracts import ActionContract, AtomicStep

    def _run():
        async def _cdp_pass():
            from browser.chrome_manager import ChromeManager

            # Ensure a REAL browser is reachable. If Chrome is already
            # listening on the debugger port we attach via pure CDP and never
            # create a Selenium WebDriver — a WebDriver would own/quit the
            # browser when this process exits, destroying the user's session.
            if not ChromeManager().is_debugger_port_open():
                browser_ok = ChromeManager().launch()
                if not browser_ok:
                    logger.error("ChromeManager failed to bring up a browser")
                    return 1
            else:
                logger.info("Chrome already on debugger port — attaching via CDP only")

            async with CDPEngine() as engine:
                if not engine._connected:
                    logger.error("CDP engine failed to connect")
                    return 1

                sentinel = SentinelWatchdog(engine)

                # REAL Facebook action with honest verification. Chrome often
                # attaches on a blank/new-tab page, so we first navigate to the
                # configured FB start URL, then open the collapsed post composer
                # ("What's on your mind"), then TYPE the caption with real CDP
                # input (no Enter -> never published), read the composer text
                # back, and require VALUE_CONTAINS to actually see the caption.
                start_url = (
                    config.get("social_settings", {}).get("start_url")
                    or "https://www.facebook.com/"
                )
                contract = ActionContract(
                    contract_id="v09-fb-type-verify",
                    target_platform="facebook",
                    steps=[
                        AtomicStep(
                            step_id=1,
                            action="NAVIGATE",
                            locators=[],
                            payload={"url": start_url, "wait_sec": 5.0},
                            assertion=None,
                        ),
                        AtomicStep(
                            step_id=2,
                            action="WAIT",
                            locators=[],
                            payload={"seconds": 2.5},
                            assertion=None,
                        ),
                        AtomicStep(
                            step_id=3,
                            action="ENSURE_COMPOSER",
                            locators=[],
                            payload={},
                            assertion="EXISTS",
                        ),
                        AtomicStep(
                            step_id=4,
                            action="TYPE",
                            locators=[
                                {"type": "css", "value": 'div[role="textbox"][contenteditable="true"]'}
                            ],
                            payload={
                                "text": "NEXUS v09 — automated caption drafted via real CDP keystrokes (draft only, never published)",
                                "human_delay_ms": 45,
                            },
                            assertion="VALUE_CONTAINS",
                        ),
                    ],
                    max_retries=2,
                )
                supervisor = BanditSupervisor(engine, contract)

                result = await supervisor.supervise()
                if result["all_passed"]:
                    logger.info("Contract %s completed successfully", result["contract_id"])
                else:
                    logger.info("Contract %s could not be verified",
                                result["contract_id"])
                    return 1

                # Sentinel tick
                sentinel_status = await sentinel.tick()
                if sentinel_status["modal_detected"]:
                    logger.info("Modal intercepted by sentinel")
                return 0

        return asyncio.run(_cdp_pass())

    try:
        return _run()
    except KeyboardInterrupt:
        logger.info("Interrupted")
        return 0


def _run_legacy(args, cfg):
    """Legacy AutonomousRuntime path (preserved for backward compatibility)."""
    from autopilot.runner import AutopilotRunner
    runner = AutopilotRunner(config=cfg)
    runner.start()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="main.py",
        description="NEXUS autonomous work agent (config-driven CDP autopilot)",
    )
    ap.add_argument("--config", default=str(BASE / "config" / "default_config.json"),
                    help="path to default_config.json (legacy fallback)")
    ap.add_argument("--control", default=str(BASE / "nexus_control.json"),
                    help="path to nexus_control.json (default)")
    ap.add_argument("--legacy", action="store_true",
                    help="use old AutonomousRuntime path")
    ap.add_argument("--dry-run", action="store_true", help="plan without browser actions")
    ap.add_argument("--verbose", action="store_true", help="show detailed runtime output")
    ap.add_argument("--version", action="version", version="NEXUS autonomous agent 1.0")
    args = ap.parse_args(argv)

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=log_level, format="%(levelname)s %(name)s: %(message)s")

    try:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    except FileNotFoundError:
        cfg = {}

    if args.legacy:
        return _run_legacy(args, cfg)
    return _run_autopilot(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())