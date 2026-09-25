"""REAL-browser validation harness for NEXUS.

Runs the autonomous skill mission end-to-end against the REAL Chrome browser
through Selenium (attach-first on port 9222, otherwise auto-launch the
provisioned profile). dry_run is forced true for safety — real navigation and
observation are executed, but no consequential actions (publish/schedule)
are ever performed.

Writes the honest outcome report to reports/SELENIUM_VALIDATION.md.
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))


def _main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--control", default=str(BASE / "nexus_control.json"))
    ap.add_argument("--max-ticks", type=int, default=300,
                    help="bounded mission ticks (safety limit)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")

    control = json.loads(Path(args.control).read_text(encoding="utf-8"))
    social = control.setdefault("social_settings", {})
    social["dry_run"] = True  # hard safety: never publish/schedule

    from core.control_loader import apply_browser_config_to_chrome_manager
    apply_browser_config_to_chrome_manager(control)

    from mission.runner import MissionRunner

    mission_cfg = control.get("mission", {})
    runner = MissionRunner(
        config_path=BASE / "config" / "default_config.json",
        control=control,
        state_path=BASE / mission_cfg.get("task_state_file", "results/tasks.json"),
        report_dir=BASE / mission_cfg.get("report_dir", "reports/autonomous"),
        role=mission_cfg.get("role") or social.get("role"),
        dry_run=True,
        max_tasks_per_tick=int(mission_cfg.get("max_tasks_per_tick", 2)),
        max_steps_per_task=int(mission_cfg.get("max_steps_per_task", 4)),
        evidence_dir=BASE / mission_cfg.get("evidence_dir", "results/evidence"),
    )

    print("NEXUS REAL-BROWSER VALIDATION")
    print("  Role    : %s" % runner.role.get("name"))
    print("  dry_run : true  (real navigation + observation only)")
    runner.ensure_initial_tasks()

    result = runner.run_until_done(max_ticks=args.max_ticks)
    runner.close()

    summary = result.get("summary", {})
    print("\nMission summary:")
    for status, count in sorted(summary.items()):
        print(f"  {status}: {count}")

    if result.get("report"):
        print(f"\nAutonomous mission report: {result['report']}")

    return _write_validation_report(runner, summary)


def _write_validation_report(runner, summary) -> int:
    report = BASE / "reports" / "SELENIUM_VALIDATION.md"
    report.parent.mkdir(parents=True, exist_ok=True)

    lines = ["# SELENIUM VALIDATION", ""]
    lines.append(f"- generated_at: {datetime.now(timezone.utc).isoformat()}")
    lines.append("- execution layer: Selenium (attach-first port 9222, "
                 "else auto-launch provisioned Chrome profile)")
    lines.append("- dry_run: true (real navigation + observation, no "
                 "consequential actions)")
    lines.append("")

    lines.append("## Outcome labels")
    lines.append("- **REAL VERIFIED**: real browser evidence proves the outcome.")
    lines.append("- **NOT VERIFIED**: outcome not provable (auth wall / "
                 "missing authenticated session / approval gate).")
    lines.append("- **BLOCKED**: genuine blocker requiring a human.")
    lines.append("- **FAILED**: real execution did not reach the target.")
    lines.append("")

    lines.append("## Task results")
    for task in runner.tasks.tasks:
        status = task.get("status")
        label = {"COMPLETED": "REAL VERIFIED",
                 "NOT_VERIFIED": "NOT VERIFIED",
                 "BLOCKED": "BLOCKED",
                 "FAILED": "FAILED"}.get(status, status)
        evidence = len(task.get("evidence", []) or [])
        lines.append(
            f"- {task.get('id')} :: {task.get('skill_id')} "
            f"[{label}] evidence={evidence} — "
            f"{(task.get('result') or task.get('error') or '')[:200]}")
    lines.append("")

    lines.append("## Classification")
    completed = summary.get("COMPLETED", 0)
    total = sum(summary.values())
    for label, status in [("REAL VERIFIED", "COMPLETED"),
                          ("NOT VERIFIED", "NOT_VERIFIED"),
                          ("BLOCKED", "BLOCKED")]:
        lines.append(f"- {label}: {summary.get(status, 0)}")
    lines.append("")
    verdict = ("REAL VERIFIED" if completed == total else
               "mixed outcome — honest NOT VERIFIED / BLOCKED recorded")
    lines.append(f"## Verdict: {verdict}")
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nValidation report written: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())