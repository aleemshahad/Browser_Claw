"""
NEXUS V0.1 — Evaluation Script

Evaluates the baseline decision brain and random baseline
against the automation environment.
"""

import sys
import os
import json
import numpy as np
from datetime import datetime

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from environment_v01 import AutomationEnvironmentV01, ACTION_NAMES, NUM_ACTIONS
from brain_v01 import (
    BaselineBrainV01, RandomBrainV01,
    compute_accuracy, compute_per_action_accuracy, compute_action_distribution
)


def run_evaluation(seed: int = 42, n_train: int = 500, n_test: int = 200) -> dict:
    """
    Run full V0.1 evaluation.

    Args:
        seed: Random seed for reproducibility
        n_train: Number of training samples
        n_test: Number of test samples

    Returns:
        Dictionary of all results
    """
    print("=" * 60)
    print("NEXUS V0.1 — Basic Decision Brain Evaluation")
    print("=" * 60)

    # Generate datasets with different seeds for train/test
    train_env = AutomationEnvironmentV01(seed=seed)
    test_env = AutomationEnvironmentV01(seed=seed + 1000)

    train_states, train_actions, train_names = train_env.generate_dataset(n_train)
    test_states, test_actions, test_names = test_env.generate_dataset(n_test)

    print(f"\nTraining samples: {n_train}")
    print(f"Test samples: {n_test}")
    print(f"State features: {train_states.shape[1]}")
    print(f"Action space: {NUM_ACTIONS}")

    # Show action distribution
    train_dist = train_env.get_action_distribution(train_actions)
    test_dist = test_env.get_action_distribution(test_actions)
    print(f"\nTrain action distribution: {train_dist}")
    print(f"Test action distribution: {test_dist}")

    # Evaluate baseline brain
    print("\n--- Baseline Brain (Rule-Based) ---")
    baseline = BaselineBrainV01()
    baseline_train_preds = baseline.decide_batch(train_states)
    baseline_test_preds = baseline.decide_batch(test_states)

    baseline_train_acc = compute_accuracy(baseline_train_preds, train_actions)
    baseline_test_acc = compute_accuracy(baseline_test_preds, test_actions)
    baseline_per_action = compute_per_action_accuracy(baseline_test_preds, test_actions)
    baseline_pred_dist = compute_action_distribution(baseline_test_preds)

    print(f"Train accuracy: {baseline_train_acc:.4f}")
    print(f"Test accuracy:  {baseline_test_acc:.4f}")
    print(f"Per-action accuracy: {baseline_per_action}")
    print(f"Prediction distribution: {baseline_pred_dist}")

    # Evaluate random brain
    print("\n--- Random Brain ---")
    random_brain = RandomBrainV01(seed=seed)
    random_test_preds = random_brain.decide_batch(test_states)
    random_test_acc = compute_accuracy(random_test_preds, test_actions)
    random_per_action = compute_per_action_accuracy(random_test_preds, test_actions)

    print(f"Test accuracy:  {random_test_acc:.4f}")
    print(f"Per-action accuracy: {random_per_action}")

    # Compile results
    results = {
        "version": "V0.1",
        "timestamp": datetime.now().isoformat(),
        "seed": seed,
        "n_train": n_train,
        "n_test": n_test,
        "n_features": int(train_states.shape[1]),
        "n_actions": NUM_ACTIONS,
        "action_names": ACTION_NAMES,
        "train_action_distribution": train_dist,
        "test_action_distribution": test_dist,
        "baseline": {
            "train_accuracy": round(baseline_train_acc, 4),
            "test_accuracy": round(baseline_test_acc, 4),
            "per_action_accuracy": {k: round(v, 4) for k, v in baseline_per_action.items()},
            "prediction_distribution": baseline_pred_dist
        },
        "random": {
            "test_accuracy": round(random_test_acc, 4),
            "per_action_accuracy": {k: round(v, 4) for k, v in random_per_action.items()}
        },
        "improvement_over_random": round(baseline_test_acc - random_test_acc, 4)
    }

    return results


def main():
    """Main entry point."""
    results = run_evaluation(seed=42, n_train=500, n_test=200)

    # Save results to JSON
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "v01_results.json")

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("V0.1 GATE CHECK")
    print("=" * 60)
    baseline_acc = results["baseline"]["test_accuracy"]
    random_acc = results["random"]["test_accuracy"]
    gate_status = "PASS" if baseline_acc > random_acc else "FAIL"
    print(f"Baseline accuracy: {baseline_acc:.4f}")
    print(f"Random accuracy:   {random_acc:.4f}")
    print(f"Gate status: {gate_status}")
    print("=" * 60)

    return results


if __name__ == "__main__":
    main()
