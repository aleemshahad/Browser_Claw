"""NEXUS V0.7 — Simplest Real-Browser Task

Minimal, copy-paste friendly demonstration of the real-browser loop:

    1. launch Chromium headless via DrissionPage
    2. open the local controlled test page
    3. ask the frozen V0.6 brain to complete ONE task (s1 by default)
    4. print every decision the brain makes and how it was rewarded

Run:
    python examples/simple_browser_task.py [--task s1] [--windowed] [--max-steps 12]
"""

import argparse
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="s1")
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--windowed", action="store_true")
    args = ap.parse_args()

    test_page = (BASE / "v07" / "environment" / "html" / "test_page.html").as_uri()

    from v07.brain.adapter import BrainAdapter
    from v07.brain.action_selector import ActionSelector
    from v07.brain.state_encoder import StateEncoder
    from v07.browser.browser_manager import BrowserManager
    from v07.browser.browser_observer import BrowserObserver
    from v07.browser.element_detector import ElementDetector
    from v07.environment.real_browser_environment import RealBrowserEnvironment
    from v07.memory.decision_log import DecisionLog
    from v07.memory.replay_memory import ReplayMemory
    from v07.mission.planner import Planner
    from v07.mission.task_manager import get_mission
    from v07.recovery.recovery_manager import RecoveryManager
    from v07.recovery.retry_manager import RetryManager

    mission = get_mission(args.task)
    if mission is None:
        raise SystemExit(f"Unknown task {args.task!r}")

    print(f"[NEXUS] Launching browser for task {mission.task_id} ...")
    with BrowserManager(headless=not args.windowed) as manager:
        manager.navigate(test_page)
        time.sleep(0.5)

        brain = BrainAdapter().load()
        print(f"[NEXUS] Brain: {brain}")

        adapter = manager.adapter
        detector = ElementDetector(adapter.page)
        observer = BrowserObserver(adapter, detector)

        env = RealBrowserEnvironment(
            adapter=adapter,
            detector=detector,
            observer=observer,
            brain=brain,
            encoder=StateEncoder(),
            planner=Planner(),
            selector=ActionSelector(),
            memory=ReplayMemory(capacity=500),
            decision_log=DecisionLog(str(BASE / "results" / "decisions" / "simple_browser_task.jsonl")),
            recovery=RecoveryManager(),
            retry=RetryManager(),
            max_steps=args.max_steps,
        )

        result = env.run(mission, browser_startup_ms=manager.startup_time_ms or 0.0)

        print("\n=== DECISION LOG ===")
        for t in result.transitions:
            goals = "" 
            feat = t.evidence.get("feature_breakdown", {})
            print(
                f"step {t.step}: {t.action_name:<14} reward {t.reward:+.3f} | "
                f"text_sim={feat.get('text_similarity'):.2f} "
                f"aria_sim={feat.get('aria_similarity'):.2f} "
                f"visible={feat.get('element_visible')} "
                f"count={feat.get('element_count')} "
                + ("GOAL-MET" if t.success else "")
            )
        print()
        print(f"{mission.task_id}: {result.outcome} in {result.total_steps} steps, "
              f"total reward {result.total_reward:+.3f}")
        print(f"avg latencies ms: {result.avg_latency_ms}")
        return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())