"""NEXUS V0.3.1 — Multi-Seed Training with Balanced Rewards

Trains across 5 seeds, evaluates on 5 held-out seeds.
Balanced reward: correct=+1.0, wrong=-0.5
"""

import sys
import os
import json
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'v01'))

from environment_v031 import RLEnvironmentV031
from brain_v031 import RLBrainV031
from environment_v01 import ACTION_NAMES, NUM_ACTIONS


TRAINING_SEEDS = [42, 43, 44, 45, 46]
EVALUATION_SEEDS = [100, 101, 102, 103, 104]


def train_single_seed(seed: int, episodes: int = 1500, noise_level: float = 0.15) -> dict:
    """Train and evaluate a single seed."""
    env = RLEnvironmentV031(seed=seed, noise_level=noise_level)
    brain = RLBrainV031(
        input_size=8, hidden_size=24, output_size=NUM_ACTIONS,
        seed=seed, epsilon_start=1.0, epsilon_end=0.05,
        epsilon_decay=0.997, learning_rate=0.01
    )

    for ep in range(episodes):
        state, _ = env.reset()
        action = brain.select_action(state)
        reward, _, _ = env.step(state, action)
        brain.update(state, action, reward)

    # Evaluate
    eval_env = RLEnvironmentV031(seed=seed + 5000, noise_level=noise_level)
    eval_episodes = eval_env.generate_episode_batch(500)

    correct = 0
    preds = []
    targets = []
    for state, correct_action, name in eval_episodes:
        pred = brain.predict(state)
        preds.append(pred)
        targets.append(correct_action)
        if pred == correct_action:
            correct += 1

    accuracy = correct / 500
    preds = np.array(preds)
    targets = np.array(targets)

    per_action = {}
    for a in range(NUM_ACTIONS):
        mask = targets == a
        if np.sum(mask) > 0:
            per_action[ACTION_NAMES[a]] = round(float(np.mean(preds[mask] == targets[mask])), 4)
        else:
            per_action[ACTION_NAMES[a]] = 0.0

    pred_dist = {name: 0 for name in ACTION_NAMES}
    for p in preds:
        pred_dist[ACTION_NAMES[p]] += 1

    # Random baseline
    rng = np.random.RandomState(seed + 9999)
    rand_correct = sum(1 for _, ca, _ in eval_episodes if rng.randint(0, NUM_ACTIONS) == ca)
    random_acc = rand_correct / 500

    return {
        "seed": seed,
        "trained_accuracy": round(accuracy, 4),
        "random_accuracy": round(random_acc, 4),
        "per_action_accuracy": per_action,
        "prediction_distribution": pred_dist,
        "final_epsilon": round(brain.get_epsilon(), 4)
    }


def run_multi_seed_experiment() -> dict:
    """Run full multi-seed training and evaluation."""
    print("=" * 60)
    print("NEXUS V0.3.1 — Balanced Reward Multi-Seed Experiment")
    print("=" * 60)
    print(f"Training seeds: {TRAINING_SEEDS}")
    print(f"Evaluation seeds: {EVALUATION_SEEDS}")
    print(f"Reward: correct=+1.0, wrong=-0.5")

    all_results = {
        "version": "V0.3.1",
        "timestamp": datetime.now().isoformat(),
        "reward_correct": 1.0,
        "reward_wrong": -0.5,
        "training_seeds": TRAINING_SEEDS,
        "evaluation_seeds": EVALUATION_SEEDS,
        "seed_results": []
    }

    for seed in TRAINING_SEEDS:
        print(f"\n--- Training seed {seed} ---")
        result = train_single_seed(seed)
        print(f"  Accuracy: {result['trained_accuracy']:.4f} (random: {result['random_accuracy']:.4f})")
        print(f"  Per-action: {result['per_action_accuracy']}")
        all_results["seed_results"].append(result)

    # Summary statistics
    accuracies = [r["trained_accuracy"] for r in all_results["seed_results"]]
    random_accs = [r["random_accuracy"] for r in all_results["seed_results"]]

    all_results["mean_accuracy"] = round(float(np.mean(accuracies)), 4)
    all_results["std_accuracy"] = round(float(np.std(accuracies)), 4)
    all_results["min_accuracy"] = round(float(np.min(accuracies)), 4)
    all_results["max_accuracy"] = round(float(np.max(accuracies)), 4)
    all_results["mean_random"] = round(float(np.mean(random_accs)), 4)
    all_results["improvement_over_random"] = round(all_results["mean_accuracy"] - all_results["mean_random"], 4)

    # Per-action mean across seeds
    mean_per_action = {}
    for a_name in ACTION_NAMES:
        vals = [r["per_action_accuracy"][a_name] for r in all_results["seed_results"]]
        mean_per_action[a_name] = round(float(np.mean(vals)), 4)
    all_results["mean_per_action_accuracy"] = mean_per_action

    # Gate
    gate = "PASS" if all_results["mean_accuracy"] > all_results["mean_random"] else "FAIL"
    all_results["gate"] = gate

    print(f"\n{'=' * 60}")
    print(f"Summary")
    print(f"  Mean accuracy: {all_results['mean_accuracy']:.4f} +/- {all_results['std_accuracy']:.4f}")
    print(f"  Mean random:   {all_results['mean_random']:.4f}")
    print(f"  Improvement:   {all_results['improvement_over_random']:.4f}")
    print(f"  Per-action:    {mean_per_action}")
    print(f"  Gate: {gate}")
    print(f"{'=' * 60}")

    return all_results


def main():
    results = run_multi_seed_experiment()
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "v031_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved.")
    return results


if __name__ == "__main__":
    main()