"""
NEXUS V04 Training Script

Trains tabular Q-learning agent across multiple seeds and scenarios.
"""

import sys
import os
import json
import numpy as np
from datetime import datetime

from environment_v04 import MultiStepEnvironmentV04, ACTION_NAMES, NUM_ACTIONS, MAX_STEPS
from scenarios_v04 import get_scenario_list
from q_learning_v04 import QLearningAgentV04
from environment_v01 import WAIT, SEARCH_TEXT, SEARCH_ARIA, SCROLL, REFIND_ELEMENT

TRAINING_SEEDS = [42, 43, 44, 45, 46]
EVALUATION_SEEDS = [100, 101, 102, 103, 104]


def train_single_seed(seed: int, n_episodes: int = 5000) -> dict:
    """Train Q-learning agent for one seed."""
    env = MultiStepEnvironmentV04(seed=seed, noise_level=0.1)
    agent = QLearningAgentV04(
        n_bins=5, gamma=0.95,
        epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.998,
        learning_rate=0.2, seed=seed
    )

    for ep in range(n_episodes):
        state = env.reset()
        total_reward = 0
        for step in range(MAX_STEPS):
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, done)
            total_reward += reward
            state = next_state
            if done:
                break

    # Evaluate
    eval_results = evaluate_agent(agent, seed + 5000)
    return {
        "seed": seed,
        "state_coverage": agent.state_coverage(),
        "table_size": agent.table_size(),
        "final_epsilon": round(agent.epsilon, 4),
        **eval_results
    }


def evaluate_agent(agent, eval_seed: int, n_per_scenario: int = 20) -> dict:
    """Evaluate agent on all scenarios."""
    env = MultiStepEnvironmentV04(seed=eval_seed, noise_level=0.1)
    scenarios = get_scenario_list()

    results = {"per_scenario": {}, "total_episodes": 0, "successes": 0,
               "total_reward": 0.0, "total_steps": 0}

    for scenario in scenarios:
        successes = 0
        total_reward = 0.0
        total_steps = 0

        for _ in range(n_per_scenario):
            state = env.reset(scenario=scenario)
            ep_reward = 0.0
            for step in range(MAX_STEPS):
                action = agent.greedy_action(state)
                next_state, reward, done, info = env.step(action)
                ep_reward += reward
                state = next_state
                if done:
                    break

            total_steps += step + 1
            total_reward += ep_reward
            if info["result"] == "success":
                successes += 1

        acc = successes / n_per_scenario
        results["per_scenario"][scenario] = {
            "success_rate": round(acc, 4),
            "avg_reward": round(total_reward / n_per_scenario, 4),
            "avg_steps": round(total_steps / n_per_scenario, 2)
        }
        results["total_episodes"] += n_per_scenario
        results["successes"] += successes
        results["total_reward"] += total_reward
        results["total_steps"] += total_steps

    results["overall_success_rate"] = round(results["successes"] / results["total_episodes"], 4)
    results["avg_reward"] = round(results["total_reward"] / results["total_episodes"], 4)
    results["avg_steps"] = round(results["total_steps"] / results["total_episodes"], 2)

    return results


def random_baseline(eval_seed: int, n_per_scenario: int = 20) -> dict:
    """Random action baseline."""
    env = MultiStepEnvironmentV04(seed=eval_seed, noise_level=0.1)
    rng = np.random.RandomState(eval_seed + 7777)
    scenarios = get_scenario_list()
    successes = 0
    total = 0

    for scenario in scenarios:
        for _ in range(n_per_scenario):
            state = env.reset(scenario=scenario)
            for step in range(MAX_STEPS):
                action = rng.randint(0, NUM_ACTIONS)
                state, reward, done, info = env.step(action)
                if done:
                    break
            if info["result"] == "success":
                successes += 1
            total += 1

    return round(successes / total, 4)


def greedy_baseline(eval_seed: int, n_per_scenario: int = 20) -> dict:
    """Greedy baseline: always pick first action (WAIT)."""
    env = MultiStepEnvironmentV04(seed=eval_seed, noise_level=0.1)
    scenarios = get_scenario_list()
    successes = 0
    total = 0

    for scenario in scenarios:
        for _ in range(n_per_scenario):
            state = env.reset(scenario=scenario)
            for step in range(MAX_STEPS):
                action = WAIT  # always wait
                state, reward, done, info = env.step(action)
                if done:
                    break
            if info["result"] == "success":
                successes += 1
            total += 1

    return round(successes / total, 4)


def run_multi_seed() -> dict:
    """Full multi-seed experiment."""
    print("=" * 60)
    print("NEXUS V0.4 — Multi-Step Q-Learning")
    print("=" * 60)

    all_results = {
        "version": "V0.4", "timestamp": datetime.now().isoformat(),
        "training_seeds": TRAINING_SEEDS, "evaluation_seeds": EVALUATION_SEEDS,
        "seed_results": []
    }

    for seed in TRAINING_SEEDS:
        print(f"\n--- Seed {seed} ---")
        result = train_single_seed(seed)
        print(f"  Success rate: {result['overall_success_rate']:.4f}")
        print(f"  Avg reward: {result['avg_reward']:.4f}")
        print(f"  State coverage: {result['state_coverage']}")
        all_results["seed_results"].append(result)

    # Baselines
    print("\n--- Baselines ---")
    rand_acc = random_baseline(100)
    greedy_acc = greedy_baseline(100)
    print(f"  Random success rate: {rand_acc:.4f}")
    print(f"  Greedy (WAIT) success rate: {greedy_acc:.4f}")
    all_results["random_success_rate"] = rand_acc
    all_results["greedy_success_rate"] = greedy_acc

    # Summary
    accs = [r["overall_success_rate"] for r in all_results["seed_results"]]
    all_results["mean_success_rate"] = round(float(np.mean(accs)), 4)
    all_results["std_success_rate"] = round(float(np.std(accs)), 4)
    all_results["improvement_over_random"] = round(all_results["mean_success_rate"] - rand_acc, 4)

    gate = "PASS" if all_results["mean_success_rate"] > rand_acc else "FAIL"
    all_results["gate"] = gate

    print(f"\n{'=' * 60}")
    print(f"Mean success rate: {all_results['mean_success_rate']:.4f} +/- {all_results['std_success_rate']:.4f}")
    print(f"Improvement over random: {all_results['improvement_over_random']:.4f}")
    print(f"Gate: {gate}")
    print(f"{'=' * 60}")

    return all_results


def main():
    results = run_multi_seed()
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "v04_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved.")
    return results


if __name__ == "__main__":
    main()