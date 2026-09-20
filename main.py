"""NEXUS autonomous role-driven work agent entry point."""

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


def main(argv=None):
    ap = argparse.ArgumentParser(prog="main.py", description="NEXUS autonomous work agent")
    ap.add_argument("--config", default=str(BASE / "config" / "default_config.json"))
    ap.add_argument("--role", default=None, help="role name; defaults to NEXUS_ROLE or configured role")
    ap.add_argument("--dry-run", action="store_true", help="plan and persist work without browser actions")
    ap.add_argument("--verbose", action="store_true", help="show detailed runtime output")
    ap.add_argument("--version", action="version", version="NEXUS autonomous agent 1.0")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    from agent.runtime import AutonomousRuntime

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    role = args.role or os.getenv("NEXUS_ROLE")
    runtime_cfg = config.get("runtime", {})
    runtime = AutonomousRuntime(
        config_path=Path(args.config),
        state_path=BASE / runtime_cfg.get("task_state_file", "results/tasks.json"),
        report_dir=BASE / runtime_cfg.get("report_dir", "reports/autonomous"),
        role=role,
        dry_run=args.dry_run or runtime_cfg.get("dry_run_default", True),
        max_tasks=int(runtime_cfg.get("max_tasks_per_run", 5)),
        groq_model=runtime_cfg.get("groq_model", "llama-3.1-8b-instant"),
    )
    print("NEXUS AUTONOMOUS AGENT")
    print("Loading mission and persistent state...")
    runtime.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())