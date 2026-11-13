"""BrowserClaw V0.8 — Online DQN Training on the Real Browser

Trains a Dueling DQN (same 13->[24,24]->dueling(1+5) architecture as V0.6,
1,086 params) by running episodes LIVE in real Chromium via the V0.7
real-browser loop (observe -> encode -> decide -> execute -> reward).

Design choices
--------------
- Warm start from the frozen V0.6 model (sane weights, but WAIT-collapsed);
  epsilon-greedy exploration overcomes the collapse and learns real rewards.
- Rewards come straight from V0.7's RewardEngine (GOAL +0.95, step penalty,
  progress +0.2, terminal penalties) with the honest discovery gate: no
  reward for a "goal" that never actually searched/found the element.
- Double-DQN targets (online picks best action, target net evaluates it),
  Adam (lr=0.001), fixed target network refreshed on a step schedule.
- Training episodes cycle through the 10 real test-page missions (s1..s10).

Eval
----
Every `--eval-every` episodes, the greedy policy is run on all 10 missions in
the real browser with epsilon=0. `--target-acc 1.0` sets the solve-rate to
stop at (e.g. 1.0 = 10/10). The best model is saved to models/browserclaw_brain_v08.json.
The saved JSON uses the V0.6 schema, so it is loadable by main.py and the
v07 loader (`py main.py --policy brain --model models/browserclaw_brain_v08.json`).

Usage:
    python v08/train_real_dqn.py                  # 400 episodes, eval every 50
    python v08/train_real_dqn.py --episodes 800 --eval-every 25
    python v08/train_real_dqn.py --from-model models/browserclaw_brain_v08.json
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "v06"))

from core.neural_network import DuelingQNetwork   # noqa: E402
from core.optimizer import Adam                    # noqa: E402
from core.replay_buffer import ReplayBuffer        # noqa: E402

from v07.brain.action_selector import ActionSelector                 # noqa: E402
from v07.brain.state_encoder import StateEncoder                     # noqa: E402
from v07.brain.v06.loader import ACTION_NAMES, NUM_ACTIONS, load_model  # noqa: E402
from v07.browser.browser_manager import BrowserManager               # noqa: E402
from v07.browser.browser_observer import BrowserObserver             # noqa: E402
from v07.browser.element_detector import ElementDetector             # noqa: E402
from v07.environment.real_browser_environment import RealBrowserEnvironment  # noqa: E402
from v07.memory.decision_log import DecisionLog                      # noqa: E402
from v07.memory.replay_memory import ReplayMemory                    # noqa: E402
from v07.mission.planner import Planner                              # noqa: E402
from v07.mission.task_manager import TASK_IDS, get_mission           # noqa: E402
from v07.recovery.recovery_manager import RecoveryManager            # noqa: E402
from v07.recovery.retry_manager import RetryManager                  # noqa: E402


class TrainingBrain:
    """Epsilon-greedy brain driving the V0.7 real-browser env."""

    def __init__(self, online: DuelingQNetwork, seed: int = 42, epsilon: float = 1.0):
        self.online = online
        self.rng = np.random.RandomState(seed)
        self.epsilon = epsilon
        self.q_dict = {name: 0.0 for name in ACTION_NAMES}

    def set_epsilon(self, value: float):
        self.epsilon = value

    def action_name(self, index: int) -> str:
        return ACTION_NAMES[index]

    def decide(self, state_vec):
        q = self.online.forward(state_vec.reshape(1, -1)).flatten()
        if self.rng.random() < self.epsilon:
            action = int(self.rng.randint(0, NUM_ACTIONS))
        else:
            action = int(np.argmax(q))
        self.q_dict = {name: float(q[i]) for i, name in enumerate(ACTION_NAMES)}
        return action, dict(self.q_dict)


def build_env(manager, brain, max_steps, tire_ts):
    detector = ElementDetector(manager.adapter.page)
    observer = BrowserObserver(manager.adapter, detector)
    return RealBrowserEnvironment(
        adapter=manager.adapter,
        detector=detector,
        observer=observer,
        brain=brain,
        encoder=StateEncoder(),
        planner=Planner(),
        selector=ActionSelector(),
        memory=ReplayMemory(capacity=2000),
        decision_log=DecisionLog(str(BASE / "results" / "decisions" /
                                     f"v08_train_{tire_ts}.jsonl")),
        recovery=RecoveryManager(),
        retry=RetryManager(),
        max_steps=max_steps,
        timeout_sec=8.0,
    )


class DQNTrainer:
    def __init__(self, lr=0.001, gamma=0.7, batch_size=32, buffer_size=20000,
                 tuf=200, seed=42, from_model=None):
        self.buf = ReplayBuffer(capacity=buffer_size, seed=seed)
        self.online = DuelingQNetwork(13, [24, 24], 5, seed=seed,
                                      output_init="uniform", output_scale=0.01)
        self.target = DuelingQNetwork(13, [24, 24], 5, seed=seed + 1,
                                      output_init="uniform", output_scale=0.01)
        if from_model:
            warm = load_model(str(from_model))
            self.online.set_parameters(*warm.get_parameters())
        self.target.copy_from(self.online)
        self.opt = Adam(lr=lr, clip_norm=10.0)
        self.gamma = gamma
        self.batch_size = batch_size
        self.tuf = tuf
        self.update_count = 0

    def push(self, t):
        self.buf.push(np.asarray(t.state, dtype=np.float64),
                      int(t.action_index),
                      float(t.reward),
                      np.asarray(t.next_state, dtype=np.float64),
                      bool(t.terminal))

    def learn(self) -> int:
        if len(self.buf) < self.batch_size:
            return self.update_count
        s_b, a_b, r_b, ns_b, d_b = self.buf.sample(self.batch_size)
        s_b = np.asarray(s_b, dtype=np.float64).reshape(self.batch_size, -1)
        a_b = np.asarray(a_b, dtype=np.int64).flatten()
        r_b = np.asarray(r_b, dtype=np.float64).flatten()
        ns_b = np.asarray(ns_b, dtype=np.float64).reshape(self.batch_size, -1)
        d_b = np.asarray(d_b, dtype=np.float64).flatten()

        # Double DQN target: online picks best argmax, target evaluates it
        oq = self.online.forward(ns_b)
        best = np.argmax(oq, axis=1)
        tq = self.target.forward(ns_b)
        q_next = tq[np.arange(self.batch_size), best]
        targets = r_b + self.gamma * q_next * (1.0 - d_b)

        self.online.forward(s_b)
        gw, gb = self.online.backward(a_b, targets)
        nw, nb = self.opt.step(*self.online.get_parameters(), gw, gb)
        self.online.set_parameters(nw, nb)

        self.update_count += 1
        if self.update_count % self.tuf == 0:
            self.target.copy_from(self.online)
        return self.update_count

    def save(self, path, eps_done, epsilon, best_acc=None):
        data = {}
        w, b = self.online.get_parameters()
        data["shared_w"] = [x.tolist() for x in w[:2]]
        data["shared_b"] = [x.tolist() for x in b[:2]]
        data["W_V"], data["W_A"] = w[2].tolist(), w[3].tolist()
        data["b_V"], data["b_A"] = b[2].tolist(), b[3].tolist()
        cfg = {"architecture": "dueling", "hidden_sizes": [24, 24],
               "output_size": 5, "input_size": 13,
               "n_params": self.online.count_parameters(),
               "gamma": self.gamma, "lr": 0.001, "version": "v0.8",
               "training": "online_real_browser",
               "episodes_trained": eps_done, "final_epsilon": epsilon}
        if best_acc is not None:
            cfg["best_eval_acc"] = best_acc
        data["config"] = cfg
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_episode(env, brain, mission_id):
    return env.run(get_mission(mission_id))


def eval_all(env, brain, missions):
    brain.set_epsilon(0.0)
    solved = 0
    for tid in missions:
        try:
            r = run_episode(env, brain, tid)
            solved += int(r.success)
        except RuntimeError as e:
            print(f"      !! eval {tid}: RuntimeError {e}")
    return solved, len(missions)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="train_real_dqn.py",
                                 description="V0.8 online DQN on the real browser")
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--target-acc", type=float, default=1.0,
                    help="stop once solve rate >= target (1.0 = 10/10)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--gamma", type=float, default=0.7)
    ap.add_argument("--tuf", type=int, default=200)
    ap.add_argument("--buffer", type=int, default=20000)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--epsilon-start", type=float, default=1.0)
    ap.add_argument("--epsilon-end", type=float, default=0.02)
    ap.add_argument("--epsilon-decay", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--from-model", default=None,
                    help="warm-start weights (default: frozen browserclaw_brain_v06.json)")
    ap.add_argument("--out", default=str(BASE / "models" / "browserclaw_brain_v08.json"))
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--groq-feedback", action="store_true",
                    help="ask Groq to review metrics at evaluation checkpoints")
    ap.add_argument("--groq-model", default="llama-3.1-8b-instant")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(levelname).1s %(name)s: %(message)s", stream=sys.stdout)
    os.makedirs(BASE / "results" / "decisions", exist_ok=True)

    if not args.from_model:
        args.from_model = str(BASE / "models" / "browserclaw_brain_v06.json")

    trainer = DQNTrainer(lr=args.lr, gamma=args.gamma, batch_size=args.batch_size,
                         buffer_size=args.buffer, tuf=args.tuf, seed=args.seed,
                         from_model=args.from_model)
    brain = TrainingBrain(trainer.online, seed=args.seed, epsilon=args.epsilon_start)

    advisor = None
    if args.groq_feedback:
        from v08.groq_advisor import GroqTrainingAdvisor
        advisor = GroqTrainingAdvisor(
            BASE / "results" / "groq_feedback.jsonl", args.groq_model)

    manager = BrowserManager(headless=not args.windowed, timeout_sec=8.0)
    print("== V0.8 | starting real browser for ONLINE TRAINING ==")
    print(f"   isolated automation port {manager.port} (never 9222)")
    t0 = time.perf_counter()
    adapter = manager.launch()
    page = Path(BASE / "v07" / "environment" / "html" / "test_page.html").as_uri()
    if not manager.navigate(page):
        manager.close()
        raise SystemExit("Failed to open the local test page")
    print(f"   page loaded in {(time.perf_counter()-t0)*1000:.0f} ms")
    time.sleep(0.5)

    tire_ts = time.strftime("%Y%m%d_%H%M%S")
    env = build_env(manager, brain, args.max_steps, tire_ts)
    missions = list(TASK_IDS)

    epsilon = args.epsilon_start
    best_acc = 0.0
    ep_rewards, ep_success = [], []
    t_start = time.perf_counter()
    try:
        for ep in range(1, args.episodes + 1):
            mid = missions[(ep - 1) % len(missions)]
            r = run_episode(env, brain, mid)
            for t in r.transitions:
                trainer.push(t)
                trainer.learn()
            ep_rewards.append(r.total_reward)
            ep_success.append(int(r.success))

            if ep % 10 == 0 or ep == 1:
                avg = float(np.mean(ep_rewards[-10:]))
                win = float(np.mean(ep_success[-10:]))
                print(f"  Ep {ep:4d}/{args.episodes} eps={epsilon:.3f} "
                      f"recent_reward={avg:+.3f} win={win:.0%} "
                      f"buf={len(trainer.buf)} upd={trainer.update_count} "
                      f"time={time.perf_counter()-t_start:.0f}s")

            last_or_regular = (ep == args.episodes) or (ep % args.eval_every == 0)
            if last_or_regular:
                acc, total = eval_all(env, brain, missions)
                print(f"  --> EVAL {ep}: {acc}/{total} solved "
                      f"(eps={epsilon:.3f})")
                if advisor:
                    metrics = {
                        "episode": ep,
                        "eval_solved": acc,
                        "eval_total": total,
                        "epsilon": epsilon,
                        "recent_reward": float(np.mean(ep_rewards[-10:])),
                        "recent_success_rate": float(np.mean(ep_success[-10:])),
                        "updates": trainer.update_count,
                    }
                    try:
                        advice = advisor.review(metrics)
                        print(f"  --> GROQ: {advice.get('diagnosis', '')}")
                    except Exception as exc:
                        print(f"  !! Groq feedback unavailable: {exc}")
                if acc / total > best_acc:
                    best_acc = acc / total
                trainer.save(args.out, ep, epsilon, best_acc=best_acc)
                if acc >= total * args.target_acc:
                    print(f"  Target reached: {acc}/{total} solved. Stopping.")
                    break

            epsilon = max(args.epsilon_end, epsilon * args.epsilon_decay)
            brain.set_epsilon(epsilon)
    finally:
        manager.close()

    trainer.save(args.out, ep, brain.epsilon, best_acc=best_acc)
    print()
    print("===== V0.8 TRAINING SUMMARY =====")
    print(f"  episodes: {ep}  updates: {trainer.update_count}")
    print(f"  reward avg (last 50): {np.mean(ep_rewards[-50:]):+.3f}")
    print(f"  wins: {(np.sum(ep_success) / max(len(ep_success), 1)):.0%}")
    print(f"  best eval solve-rate: {best_acc:.0%}")
    print(f"  model saved: {args.out}")
    print(f"  total time: {time.perf_counter()-t_start:.0f}s")


if __name__ == "__main__":
    raise SystemExit(main())