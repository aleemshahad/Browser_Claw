"""NEXUS V0.5 — DQN Training and Evaluation"""

import sys
import os
import json
import time
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'v01'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'v04'))

from neural_q_network_v05 import NeuralQNetworkV05
from replay_buffer_v05 import ReplayBuffer
from environment_v04 import MultiStepEnvironmentV04, ACTION_NAMES, NUM_ACTIONS, MAX_STEPS
from scenarios_v04 import get_scenario_list
from q_learning_v04 import QLearningAgentV04

TRAINING_SEEDS = [42, 43, 44, 45, 46]


def train_dqn(seed, n_episodes=5000, buffer_size=10000, batch_size=32,
              lr=0.01, gamma=0.95, target_update_freq=100,
              epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.999):
    env = MultiStepEnvironmentV04(seed=seed, noise_level=0.1)
    online = NeuralQNetworkV05(13, 24, 24, 5, seed=seed)
    target = NeuralQNetworkV05(13, 24, 24, 5, seed=seed+1)
    target.copy_from(online)
    buf = ReplayBuffer(capacity=buffer_size, seed=seed)
    rng = np.random.RandomState(seed)
    eps = epsilon_start
    update_count = 0

    for ep in range(n_episodes):
        state = env.reset()
        for step in range(MAX_STEPS):
            if rng.random() < eps:
                action = rng.randint(0, NUM_ACTIONS)
            else:
                q = online.forward(state.reshape(1, -1)).flatten()
                action = int(np.argmax(q))
            ns, reward, done, info = env.step(action)
            buf.push(state, action, reward, ns, done)
            state = ns
            if len(buf) >= batch_size:
                sb, ab, rb, nsb, db = buf.sample(batch_size)
                q_tgt_vals = target.forward(nsb)
                tv = np.where(db, rb, rb + gamma * np.max(q_tgt_vals, axis=1))
                online.forward(sb)
                grads = online.backward(ab, tv)
                online.update(grads, lr)
                update_count += 1
                if update_count % target_update_freq == 0:
                    target.copy_from(online)
            if done:
                break
        eps = max(epsilon_end, eps * epsilon_decay)
    return online


def eval_net(net, seed, n_per=20):
    env = MultiStepEnvironmentV04(seed=seed + 5000, noise_level=0.1)
    scenarios = get_scenario_list()
    successes = 0
    total = 0
    per_scenario = {}
    for sc in scenarios:
        sc_succ = 0
        for _ in range(n_per):
            state = env.reset(scenario=sc)
            for step in range(MAX_STEPS):
                q = net.forward(state.reshape(1, -1)).flatten()
                action = int(np.argmax(q))
                state, r, done, info = env.step(action)
                if done:
                    break
            if info["result"] == "success":
                sc_succ += 1
                successes += 1
            total += 1
        per_scenario[sc] = round(sc_succ / n_per, 4)
    return {"success_rate": round(successes / total, 4), "per_scenario": per_scenario}


def gradient_check():
    net = NeuralQNetworkV05(13, 24, 24, 5, seed=42)
    X = np.random.RandomState(42).randn(10, 13)
    actions = np.array([0,1,2,3,4,0,1,2,3,4])
    tq = np.random.RandomState(43).randn(10) * 2
    net.forward(X)
    ag = net.backward(actions, tq)
    eps = 1e-5
    results = {}
    ok = True
    for pn in ["W1","b1","W2","b2","W3","b3"]:
        p = getattr(net, pn)
        ng = np.zeros_like(p)
        it = np.nditer(p, flags=["multi_index"])
        while not it.finished:
            ix = it.multi_index
            orig = p[ix]
            p[ix] = orig + eps
            lp = net.compute_loss(net.forward(X), tq, actions)
            p[ix] = orig - eps
            lm = net.compute_loss(net.forward(X), tq, actions)
            ng[ix] = (lp - lm) / (2 * eps)
            p[ix] = orig
            it.iternext()
        d = np.abs(ag[pn] - ng)
        dn = np.maximum(np.abs(ag[pn]) + np.abs(ng), 1e-8)
        mre = float(np.max(d / dn))
        p_status = "PASS" if mre < 1e-4 else "FAIL"
        results[pn] = {"max_rel_error": f"{mre:.2e}", "status": p_status}
        print(f"  {pn}: {mre:.2e} [{p_status}] shape={p.shape}")
        if p_status == "FAIL":
            ok = False
    return ok, results


def train_v04_baseline(seed):
    env = MultiStepEnvironmentV04(seed=seed, noise_level=0.1)
    agent = QLearningAgentV04(n_bins=5, gamma=0.95, epsilon_start=1.0, epsilon_end=0.05,
                               epsilon_decay=0.998, learning_rate=0.2, seed=seed)
    for ep in range(5000):
        state = env.reset()
        for step in range(MAX_STEPS):
            action = agent.select_action(state)
            ns, r, done, info = env.step(action)
            agent.update(state, action, r, ns, done)
            state = ns
            if done: break
    return agent


def eval_q_agent(agent, seed):
    env = MultiStepEnvironmentV04(seed=seed, noise_level=0.1)
    sc_list = get_scenario_list()
    succ = 0
    tot = 0
    for sc in sc_list:
        for _ in range(20):
            state = env.reset(scenario=sc)
            for step in range(MAX_STEPS):
                a = agent.greedy_action(state)
                state, r, done, info = env.step(a)
                if done: break
            if info["result"] == "success": succ += 1
            tot += 1
    return round(succ / tot, 4)


def noise_test(net, base_seed=100):
    results = {}
    for noise in [0.0, 0.05, 0.1, 0.15, 0.2]:
        env = MultiStepEnvironmentV04(seed=base_seed, noise_level=noise)
        succ = 0
        tot = 0
        for sc in get_scenario_list():
            for _ in range(10):
                state = env.reset(scenario=sc)
                for step in range(MAX_STEPS):
                    q = net.forward(state.reshape(1, -1)).flatten()
                    a = int(np.argmax(q))
                    state, r, done, info = env.step(a)
                    if done: break
                if info["result"] == "success": succ += 1
                tot += 1
        results[str(noise)] = round(succ / tot, 4)
    return results


def main():
    print("=" * 60)
    print("NEXUS V0.5 — Tiny Neural Q-Network")
    print("=" * 60)

    print("\n[1] Gradient Verification")
    gok, gres = gradient_check()
    print(f"  Overall: {'PASS' if gok else 'FAIL'}")

    print("\n[2] Multi-Seed Training")
    seed_results = []
    for seed in TRAINING_SEEDS:
        print(f"  Seed {seed}...", end=" ", flush=True)
        net = train_dqn(seed)
        er = eval_net(net, seed)
        print(f"success={er['success_rate']:.4f}")
        seed_results.append({"seed": seed, **er})

    print("\n[3] V0.4 Baseline")
    v04a = train_v04_baseline(42)
    v04_acc = eval_q_agent(v04a, 5042)
    print(f"  V0.4 Q-table: {v04_acc:.4f}")

    print("\n[4] Noise Robustness")
    best_net = train_dqn(42)
    nres = noise_test(best_net)
    for k, v in nres.items():
        print(f"  noise={k}: {v}")

    print("\n[5] Model Info")
    npar = best_net.count_parameters()
    mpath = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "models", "nexus_brain_v05.json")
    best_net.save(mpath)
    msz = os.path.getsize(mpath)
    lats = []
    ts = np.random.RandomState(42).rand(1, 13)
    for _ in range(200):
        t0 = time.perf_counter()
        _ = best_net.forward(ts)
        lats.append((time.perf_counter() - t0) * 1000)
    alat = float(np.mean(lats))
    print(f"  Parameters: {npar}")
    print(f"  Model size: {msz} bytes")
    print(f"  Inference: {alat:.4f} ms")

    print("\n[6] Per-Scenario (seed 42)")
    be = eval_net(best_net, 42, n_per=30)
    for sc, v in be["per_scenario"].items():
        print(f"  {sc:25s}: {v:.2%}")

    accs = [r["success_rate"] for r in seed_results]
    all_r = {
        "version": "V0.5", "timestamp": datetime.now().isoformat(),
        "gradient_check": {"overall": "PASS" if gok else "FAIL", "details": gres},
        "model_parameters": npar, "model_json_bytes": msz,
        "inference_latency_ms": round(alat, 4),
        "mean_success_rate": round(float(np.mean(accs)), 4),
        "std_success_rate": round(float(np.std(accs)), 4),
        "v04_baseline": v04_acc,
        "improvement_over_v04": round(float(np.mean(accs)) - v04_acc, 4),
        "noise_robustness": nres,
        "seed_results": seed_results,
        "per_scenario_final": be["per_scenario"],
        "gate": "PASS" if (gok and float(np.mean(accs)) > 0.3) else "PARTIAL"
    }

    rd = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(rd, exist_ok=True)
    with open(os.path.join(rd, "v05_results.json"), "w") as f:
        json.dump(all_r, f, indent=2, default=str)
    print(f"\nResults saved.")
    return all_r


if __name__ == "__main__":
    main()
