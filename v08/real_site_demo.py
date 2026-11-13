"""BrowserClaw V0.8 — Real website test.

Runs the trained V0.8 brain (greedy) against LIVE public websites to prove it
can operate a real, unmodified page: the honest observe-encode-decide-execute-
verify loop, real discovery (SEARCH_TEXT / SEARCH_ARIA / REFIND_ELEMENT), real
scrolling, and the strict GOAL gate (element located, visible, clickable).

Usage:
    py v08/real_site_demo.py                    # example.com only
    py v08/real_site_demo.py --site toscrape_next
    py v08/real_site_demo.py --all
    py v08/real_site_demo.py --windowed --model models/browserclaw_brain_v08.json

Exit code is 0 only when every requested site solved (honest, no fake output).
"""

import argparse
import json
import logging
import os
import sys
import time
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

RESULTS_DIR = BASE / "results"


def _preflight(url: str) -> bool:
    import socket
    socket.setdefaulttimeout(8)
    try:
        req = urllib.request.Request(url, method="HEAD",
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            return bool(200 <= r.status < 400)
    except Exception:
        return False


def _build_env(args, adapter, detector, observer, brain, run_ts: str, site: str):
    from v07.brain.action_selector import ActionSelector
    from v07.brain.state_encoder import StateEncoder
    from v07.environment.real_browser_environment import RealBrowserEnvironment
    from v07.memory.decision_log import DecisionLog
    from v07.memory.replay_memory import ReplayMemory
    from v07.mission.planner import Planner
    from v07.recovery.recovery_manager import RecoveryManager
    from v07.recovery.retry_manager import RetryManager

    log_path = RESULTS_DIR / "decisions" / f"real_site_{site}_{run_ts}.jsonl"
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


def _row(env, t, exec_status):
    from main import _print_transition_row
    _print_transition_row(env, None, t, exec_status)


def _dispatch(args):
    from v07.brain.adapter import BrainAdapter
    from v07.browser.browser_manager import BrowserManager
    from v07.browser.browser_observer import BrowserObserver
    from v07.browser.element_detector import ElementDetector
    from main import _exit_code, _summarize
    from v08.real_site_missions import REAL_SITE_MISSIONS, REAL_SITE_URLS

    sites = sorted(REAL_SITE_MISSIONS) if args.all else [args.site]
    missing = [s for s in sites if s not in REAL_SITE_MISSIONS]
    if missing:
        raise SystemExit(f"Unknown site(s): {missing}. "
                         f"Available: {sorted(REAL_SITE_MISSIONS)}")

    for s in sites:
        if not _preflight(REAL_SITE_URLS[s]):
            raise SystemExit(f"Pre-flight failed: {REAL_SITE_URLS[s]} is unreachable.")

    manager = BrowserManager(browser_path=args.browser_path,
                             headless=not args.windowed,
                             timeout_sec=args.timeout)
    print("== BrowserClaw V0.8 | real website test ==")
    print(f"   isolated automation port {manager.port} (never 9222)")
    t0 = time.perf_counter()
    adapter = manager.launch()
    startup_ms = manager.startup_time_ms or (time.perf_counter() - t0) * 1000.0
    print(f"   browser ready in {startup_ms:.0f} ms (headless={manager.headless})")

    brain = BrainAdapter().load(args.model)
    print(f"   brain: {brain}")

    results = []
    try:
        for site in sites:
            url = REAL_SITE_URLS[site]
            mission = REAL_SITE_MISSIONS[site]
            print()
            print(f"===== SITE {site} | {mission.name} =====")
            print(f"      {mission.description}")
            print(f"      expected: {mission.expected_actions}")
            print(f"      url: {url}")

            if not manager.navigate(url):
                print("  !! NAVIGATION ERROR")
                results.append({"task_id": site, "success": False,
                                "outcome": "ERROR", "error": "navigate failed"})
                continue
            time.sleep(1.5)

            detector = ElementDetector(adapter.page)
            observer = BrowserObserver(adapter, detector)
            env = _build_env(args, adapter, detector, observer, brain,
                             args.run_ts, site)
            try:
                result = env.run(mission, browser_startup_ms=startup_ms)
                for t in result.transitions:
                    _row(env, t, (t.evidence or {}).get("execution_status", "UNKNOWN"))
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
                result = {"task_id": site, "success": False,
                          "outcome": "ERROR", "error": f"{type(e).__name__}: {e}"}
            results.append(result)
            print(f"  {'='*60}")

        summary = _summarize(results)
        print()
        print("===== RUN SUMMARY =====")
        for row in summary["rows"]:
            print(f"  {row}")
        print(f"  overall: {summary['solved']}/{summary['total']} solved")
        summary["browser_startup_ms"] = round(startup_ms, 1)
        summary["run_ts"] = args.run_ts
        summary["model"] = str(brain.model_path)
        summary["n_parameters"] = brain.n_parameters
        summary["sites"] = sites

        out_file = RESULTS_DIR / f"real_site_{args.run_ts}.json"
        out_file.write_text(json.dumps(summary, indent=2, default=str),
                            encoding="utf-8")
        print(f"  report saved: {out_file}")
        return _exit_code(summary)
    finally:
        manager.close()


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="real_site_demo.py",
        description="Run the trained V0.8 brain against live public websites",
    )
    ap.add_argument("--site", default="example",
                    help="site key (example | toscrape_next)")
    ap.add_argument("--all", action="store_true",
                    help="run every real-site mission")
    ap.add_argument("--browser-path", default=None)
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--model", default=str(BASE / "models" / "browserclaw_brain_v08.json"))
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(levelname).1s %(name)s: %(message)s", stream=sys.stdout)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR / "decisions", exist_ok=True)
    args.run_ts = time.strftime("%Y%m%d_%H%M%S")
    return _dispatch(args)


if __name__ == "__main__":
    raise SystemExit(main())