"""NEXUS Tiny Automation Brain — V0.7 Real-Browser Driver (single entry point)

`python main.py` launches a real Chromium (DrissionPage), opens the local
controlled test page, and runs the mission loop on the real browser

    observe -> encode -> decide -> execute -> reward

using the deterministic rule-based policy by default, until each mission
succeeds, safely fails, or reaches max steps. Pass `--policy brain` to drive
the loop with the frozen V0.6 model instead (kept for research/analysis; it
currently collapses onto WAIT). Every decision is printed and persisted. No
fake output is produced.

Examples:
    python main.py                       # mission s1 (rule-based)
    python main.py --task all            # all 10 controlled scenarios
    python main.py --task s3,s5 --windowed
    python main.py --task s7 --max-steps 20 --policy brain
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from v07.environment.real_browser_environment import RealBrowserEnvironment

# Make the repo importable regardless of CWD
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

RESULTS_DIR = BASE / "results"


def _setup_logging(quiet: bool):
    level = logging.WARNING if quiet else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(levelname).1s %(name)s: %(message)s",
        stream=sys.stdout,
    )


def _test_page_url() -> str:
    path = BASE / "v07" / "environment" / "html" / "test_page.html"
    if not path.exists():
        raise FileNotFoundError(f"Test page not found: {path}")
    return path.as_uri()


def _parse_tasks(value: str):
    import v07.mission.task_manager as tm
    if value == "all":
        return list(tm.TASK_IDS)
    ids = [t.strip() for t in value.split(",") if t.strip()]
    missing = [t for t in ids if t not in tm.TASKS]
    if missing:
        raise SystemExit(f"Unknown task(s): {missing}. Available: {tm.TASK_IDS}")
    return ids


def _build_env(args, adapter, detector, observer, brain, decoder_ctx,
               run_ts: str):
    from v07.brain.action_selector import ActionSelector
    from v07.brain.state_encoder import StateEncoder
    from v07.environment.real_browser_environment import RealBrowserEnvironment
    from v07.memory.decision_log import DecisionLog
    from v07.memory.replay_memory import ReplayMemory
    from v07.mission.planner import Planner
    from v07.recovery.recovery_manager import RecoveryManager
    from v07.recovery.retry_manager import RetryManager

    log_path = RESULTS_DIR / "decisions" / f"run_{run_ts}.jsonl"
    return RealBrowserEnvironment(
        adapter=adapter,
        detector=detector,
        observer=observer,
        brain=brain,
        encoder=StateEncoder(),
        planner=Planner(),
        selector=ActionSelector(),
        memory=ReplayMemory(capacity=2000),
        decision_log=DecisionLog(str(log_path)),
        recovery=RecoveryManager(),
        retry=RetryManager(),
        max_steps=args.max_steps,
        timeout_sec=args.timeout,
    )


def _print_transition_row(env: "RealBrowserEnvironment", mission, t, exec_status):
    from v07.brain.v06.loader import ACTION_NAMES
    q = t.q_values
    top = sorted(q.items(), key=lambda kv: kv[1], reverse=True)[0]
    feat = t.evidence.get("feature_breakdown", {})
    key_feats = {k: feat.get(k) for k in (
        "text_similarity", "aria_similarity", "page_loaded", "element_visible",
        "element_count", "stale_error", "page_changed", "scroll_position")}
    print(
        f"  step {t.step:>2} | {t.action_name:<14} | "
        f"argmax {top[0]}={top[1]:.3f} | reward {t.reward:+.3f} | "
        f"{exec_status:<7} | {'GOAL' if t.success else '!'}"
    )
    print(
        f"      state: " + ", ".join(f"{k}={v}" for k, v in key_feats.items() if v is not None)
    )


def _dispatch(args):
    from v07.brain.adapter import BrainAdapter
    from v07.browser.browser_manager import BrowserManager
    from v07.browser.browser_observer import BrowserObserver
    from v07.browser.element_detector import ElementDetector
    import v07.mission.task_manager as tm

    # 1. Launch the real browser once.
    manager = BrowserManager(browser_path=args.browser_path,
                             headless=not args.windowed,
                             timeout_sec=args.timeout)
    print("== NEXUS V0.7 | starting real browser ==")
    t0 = time.perf_counter()
    adapter = manager.launch()
    startup_ms = manager.startup_time_ms or (time.perf_counter() - t0) * 1000.0
    print(f"   browser ready in {startup_ms:.0f} ms (headless={manager.headless})")

    try:
        if not manager.navigate(_test_page_url()):
            raise RuntimeError("Failed to open the local test page")
        print("   page loaded:", _test_page_url())

        # Allow the page's MutationObserver + async setup to settle before
        # the first mission runs.
        time.sleep(0.5)

        # 2. Init the driver (rule-based default; frozen brain optional) + env.
        if args.policy == "brain":
            from v07.brain.adapter import BrainAdapter
            brain = BrainAdapter().load(args.model)
        else:
            from v07.policies.rule_based import RuleBasedAgent
            brain = RuleBasedAgent()
        print(f"   brain: {brain}")
        detector = ElementDetector(adapter.page)
        observer = BrowserObserver(adapter, detector)
        env = _build_env(args, adapter, detector, observer, brain,
                         None, args.run_ts)

        missions = _parse_tasks(args.task)
        print(f"   missions: {missions}")
        results = []

        for task_id in missions:
            mission = tm.get_mission(task_id)
            print()
            print(f"===== MISSION {task_id} | {mission.name} =====")
            print(f"      {mission.description}")
            print(f"      expected: {mission.expected_actions}")
            try:
                result = env.run(mission, browser_startup_ms=startup_ms)
                for idx, t in enumerate(result.transitions):
                    exec_status = (t.evidence or {}).get(
                        "execution_status", "UNKNOWN")
                    _print_transition_row(env, mission, t, exec_status)
                print()
                print(f"  -> outcome: {result.outcome} in {result.total_steps} step(s)"
                      f" | reward {result.total_reward:+.3f}"
                      f" | final action {result.final_action}"
                      + (f" | kind={result.failure_kind}"
                         if result.failure_kind else ""))
                lat = result.avg_latency_ms
                print(f"  -> latency (avg ms): observe={lat.get('observe', 0):.2f} "
                      f"encode={lat.get('encode', 0):.2f} "
                      f"decide={lat.get('decide', 0):.4f} "
                      f"execute={lat.get('execute', 0):.1f} | "
                      f"episode total {result.episode_latency_ms:.0f} ms")
            except Exception as e:
                print(f"  !! MISSION ERROR: {type(e).__name__}: {e}")
                result = {
                    "task_id": task_id,
                    "success": False,
                    "outcome": "ERROR",
                    "error": f"{type(e).__name__}: {e}",
                }
            results.append(result)
            print(f"  {'='*60}")

        # 3. Summary + persist.
        summary = _summarize(results)
        print()
        print("===== RUN SUMMARY =====")
        for row in summary["rows"]:
            print(f"  {row}")
        print(f"  overall: {summary['solved']}/{summary['total']} solved")
        summary["browser_startup_ms"] = round(startup_ms, 1)
        summary["run_ts"] = args.run_ts
        summary["policy"] = args.policy
        if args.policy == "brain":
            summary["model"] = str(brain.model_path)
            summary["n_parameters"] = brain.n_parameters
        else:
            summary["model"] = "rule-based (v07/policies/rule_based.py)"
            summary["n_parameters"] = 0

        out_file = RESULTS_DIR / "v07_real_browser.json"
        out_file.write_text(json.dumps(summary, indent=2, default=str),
                            encoding="utf-8")
        print(f"  report saved: {out_file}")

        # Keep decision log together with the summary.
        log_dir = RESULTS_DIR / "decisions"
        print(f"  decision log: {log_dir / ('run_' + args.run_ts + '.jsonl')}")
        return _exit_code(summary)
    finally:
        manager.close()


def _exit_code(summary) -> int:
    """0 when every mission was solved, 1 otherwise (incl. all-error runs)."""
    total = int(summary.get("total", 0))
    if total > 0 and int(summary.get("solved", 0)) == total:
        return 0
    return 1


def _summarize(results):
    rows = []
    solved = 0
    result_dicts = []
    for r in results:
        if isinstance(r, dict):  # error-row from the exception path
            rows.append(f"[{r['task_id']}] ERROR ({r.get('outcome')})")
            result_dicts.append(r)
            continue
        mark = "PASS" if r.success else "FAIL"
        if r.success:
            solved += 1
        actions = "->".join(t.action_name for t in r.transitions)
        rows.append(f"[{r.task_id}] {mark} steps={r.total_steps} "
                    f"reward={r.total_reward:+.3f} actions={actions}")
        result_dicts.append(r.as_dict())
    return {"rows": rows, "solved": solved, "total": len(results),
            "results": result_dicts}


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="main.py",
        description="NEXUS V0.7 real-browser driver (single entry point)",
    )
    ap.add_argument("--task", default="s1",
                    help="task id(s), comma separated, or 'all' (default: s1)")
    ap.add_argument("--browser-path", default=None,
                    help="path to chrome.exe / msedge.exe (auto-detected otherwise)")
    ap.add_argument("--windowed", action="store_true",
                    help="show the browser window instead of headless")
    ap.add_argument("--max-steps", type=int, default=12,
                    help="max actions per mission (default: 12)")
    ap.add_argument("--timeout", type=float, default=10.0,
                    help="per-call browser timeout in seconds (default: 10)")
    ap.add_argument("--model", default=None,
                    help="frozen model path (default: models/nexus_brain_v06.json)")
    ap.add_argument("--policy", choices=("rule_based", "brain"),
                    default="rule_based",
                    help="driver policy (default: rule_based; 'brain' = frozen V0.6)")
    ap.add_argument("--quiet", action="store_true", help="reduce logging noise")
    args = ap.parse_args(argv)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR / "decisions", exist_ok=True)
    args.run_ts = time.strftime("%Y%m%d_%H%M%S")
    _setup_logging(args.quiet)
    rc = _dispatch(args)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())