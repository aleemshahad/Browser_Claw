"""NEXUS autonomous work agent entry point.

Primary UX: edit nexus_control.json toggles then run `python main.py`.
Legacy path (--legacy) preserved for backward compatibility.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Make the repo importable regardless of CWD
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))


def _exit_code(summary) -> int:
    """Preserve the legacy result contract for existing V0.7 tests."""
    total = int(summary.get("total", 0))
    return 0 if total > 0 and int(summary.get("solved", 0)) == total else 1


def _run_autopilot(args, cfg):
    """Load nexus_control.json and start the config-driven autopilot."""
    from core.control_loader import load_nexus_control
    control_cfg = load_nexus_control()
    # Merge runtime settings from default_config.json into control config
    runtime_overrides = cfg.get("runtime", {})
    if runtime_overrides:
        control_cfg.setdefault("runtime", {}).update(runtime_overrides)

    from autopilot.runner import AutopilotRunner
    runner = AutopilotRunner(config=control_cfg)
    runner.start()
    return 0


def _run_legacy(args, cfg):
    """Old AutonomousRuntime path (preserved for backward compatibility)."""
    from agent.runtime import AutonomousRuntime
    runtime_cfg = cfg.get("runtime", {})
    runtime = AutonomousRuntime(
        config_path=Path(args.config),
        state_path=BASE / runtime_cfg.get("task_state_file", "results/tasks.json"),
        report_dir=BASE / runtime_cfg.get("report_dir", "reports/autonomous"),
        role=args.role or os.getenv("NEXUS_ROLE"),
        dry_run=args.dry_run or runtime_cfg.get("dry_run_default", True),
        max_tasks=int(runtime_cfg.get("max_tasks_per_run", 5)),
        groq_model=runtime_cfg.get("groq_model", "llama-3.1-8b-instant"),
    )
    print("NEXUS AUTONOMOUS AGENT")
    print("Loading mission and persistent state...")
    runtime.run()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="main.py",
        description="NEXUS autonomous work agent (config-driven autopilot)",
    )
    ap.add_argument("--config", default=str(BASE / "config" / "default_config.json"),
                    help="path to default_config.json (legacy/runtime fallback)")
    ap.add_argument("--control", default=str(BASE / "nexus_control.json"),
                    help="path to nexus_control.json (default)")
    ap.add_argument("--legacy", action="store_true",
                    help="use old AutonomousRuntime path instead of autopilot")
    ap.add_argument("--role", default=None, help="role name; defaults to NEXUS_ROLE or configured role")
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
