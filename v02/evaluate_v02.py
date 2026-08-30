"""
NEXUS V0.2 — Evaluation Script

Comprehensive evaluation of the trained neural network.
"""

import sys
import os
import json
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'v01'))

from neural_network_v02 import NeuralNetworkV02, cross_entropy_loss
from environment_v02 import AutomationEnvironmentV02
from environment_v01 import ACTION_NAMES, NUM_ACTIONS


def evaluate(model_path: str = None, seed: int = 42, n_test: int = 500) -> dict:
    """Run comprehensive V0.2 evaluation."""
    print("=" * 60)
    print("NEXUS V0.2 — Neural Network Evaluation")
    print("=" * 60)

    # Generate test dataset
    env = AutomationEnvironmentV02(seed=seed + 1000, noise_level=0.15)
    test_states, test_actions, test_names = env.generate_dataset(n_test, noise_level=0.15)

    # Load or create model
    nn = NeuralNetworkV02(input_size=8, hidden_size=24, output_size=NUM_ACTIONS, seed=seed)
    if model_path and os.path.exists(model_path):
        nn.load(model_path)
        print(f"Loaded model from: {model_path}")
    else:
        print("Using freshly initialized model (no training)")

    # Predictions
    test_probs = nn.forward(test_states)
    test_preds = np.argmax(test_probs, axis=1)
    test_acc = float(np.mean(test_preds == test_actions))
    test_loss = float(cross_entropy_loss(test_probs, test_actions))

    # Per-action accuracy
    per_action = {}
    per_action_counts = {}
    for a in range(NUM_ACTIONS):
        mask = test_actions == a
        count = int(np.sum(mask))
        per_action_counts[ACTION_NAMES[a]] = count
        if count > 0:
            per_action[ACTION_NAMES[a]] = round(float(np.mean(test_preds[mask] == test_actions[mask])), 4)
        else:
            per_action[ACTION_NAMES[a]] = 0.0

    # Confusion details
    print(f"\nOverall accuracy: {test_acc:.4f}")
    print(f"Loss: {test_loss:.4f}")
    print(f"\nPer-action accuracy:")
    for name in ACTION_NAMES:
        print(f"  {name:20s}: {per_action[name]:.4f}  (n={per_action_counts[name]})")

    # Noise robustness test
    print("\nNoise Robustness:")
    noise_results = {}
    for noise in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]:
        noise_env = AutomationEnvironmentV02(seed=seed + 2000, noise_level=noise)
        n_states, n_actions, _ = noise_env.generate_dataset(200, noise_level=noise)
        n_probs = nn.forward(n_states)
        n_preds = np.argmax(n_probs, axis=1)
        n_acc = float(np.mean(n_preds == n_actions))
        noise_results[str(noise)] = round(n_acc, 4)
        print(f"  Noise {noise:.2f}: accuracy = {n_acc:.4f}")

    # Inference latency
    import time
    latencies = []
    for _ in range(100):
        single_state = test_states[0:1]
        t0 = time.perf_counter()
        _ = nn.forward(single_state)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000)
    avg_latency = float(np.mean(latencies))
    print(f"\nAvg inference latency: {avg_latency:.4f} ms")

    results = {
        "version": "V0.2",
        "timestamp": datetime.now().isoformat(),
        "test_accuracy": round(test_acc, 4),
        "test_loss": round(test_loss, 4),
        "n_test": n_test,
        "n_parameters": nn.count_parameters(),
        "per_action_accuracy": per_action,
        "per_action_counts": per_action_counts,
        "noise_robustness": noise_results,
        "avg_inference_latency_ms": round(avg_latency, 4)
    }

    return results


def main():
    model_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "models", "nexus_brain_v02.json"
    )
    results = evaluate(model_path=model_path)

    # Save
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    with open(os.path.join(results_dir, "v02_eval_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    main()