"""
NEXUS V0.3 — Training Script

Trains the RL brain using only reward signals.
The agent never sees the correct action label.
"""

import sys
import os
import json
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'v01'))

from environment_v03 import RLEnvironmentV03
from brain_v03 import RLBrainV03
from environment_v01 import ACTION_NAMES, NUM_ACTIONS


def train_rl(
    episodes: int = 1000,
    seed: int = 42,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay: float = 0.995,
    learning_rate: float = 0.01,
    noise_level: float = 0.15
) -> dict:
    """
    Train the RL brain using only rewards.

    The agent never receives the correct action label.
    It only observes: state, takes action, receives reward.
    """
    print("=" * 60)
    print("NEXUS V0.3 — Contextual RL Training")
    print("=" * 60)
    print(f"Episodes: {episodes}")
    print(f"Epsilon: {epsilon_start} → {epsilon_end} (decay={epsilon_decay})")
    print(f"LR: {learning_rate}, Noise: {noise_level}")
    print("\nIMPORTANT: Agent never sees correct action labels.")
    print("Training uses ONLY reward signals.")

    # Create environment and brain
    env = RLEnvironmentV03(seed=seed, noise_level=noise_level)
    brain = RLBrainV03(
        input_size=8, hidden_size=24, output_size=NUM_ACTIONS,
        seed=seed,
        epsilon_start=epsilon_start,
        epsilon_end=epsilon_end,
        epsilon_decay=epsilon_decay,
        learning_rate=learning_rate
    )

    # Training loop
    rewards_history = []
    losses_history = []
    epsilon_history = []
    window = 50

    for ep in range(episodes):
        state, name = env.reset()
        action = brain.select_action(state)
        reward, done, correct = env.step(state, action)
        loss = brain.update(state, action, reward)

        rewards_history.append(reward)
        losses_history.append(loss)
        epsilon_history.append(brain.get_epsilon())

        if (ep + 1) % 200 == 0:
            avg_reward = np.mean(rewards_history[-window:])
            print(f"  Ep {ep+1:5d}: avg_reward(50)={avg_reward:.4f}  "
                  f"epsilon={brain.get_epsilon():.4f}  loss={loss:.4f}")

    # Evaluate
    print("\n--- Evaluation ---")
    eval_env = RLEnvironmentV03(seed=seed + 5000, noise_level=noise_level)
    n_eval = 500
    eval_episodes = eval_env.generate_episode_batch(n_eval)

    trained_correct = 0
    trained_preds = []
    trained_targets = []

    for state, correct_action, name in eval_episodes:
        pred = brain.predict(state)
        trained_preds.append(pred)
        trained_targets.append(correct_action)
        if pred == correct_action:
            trained_correct += 1

    trained_acc = trained_correct / n_eval

    # Random baseline
    random_rng = np.random.RandomState(seed + 9999)
    random_correct = 0
    for _, correct_action, _ in eval_episodes:
        rand_pred = random_rng.randint(0, NUM_ACTIONS)
        if rand_pred == correct_action:
            random_correct += 1
    random_acc = random_correct / n_eval

    # Per-action accuracy
    trained_preds = np.array(trained_preds)
    trained_targets = np.array(trained_targets)
    per_action = {}
    for a in range(NUM_ACTIONS):
        mask = trained_targets == a
        if np.sum(mask) > 0:
            per_action[ACTION_NAMES[a]] = round(float(np.mean(trained_preds[mask] == trained_targets[mask])), 4)
        else:
            per_action[ACTION_NAMES[a]] = 0.0

    print(f"Trained policy accuracy: {trained_acc:.4f}")
    print(f"Random policy accuracy:  {random_acc:.4f}")
    print(f"Improvement:             {trained_acc - random_acc:.4f}")
    print(f"\nPer-action accuracy: {per_action}")

    # Action distribution
    pred_dist = {name: 0 for name in ACTION_NAMES}
    for p in trained_preds:
        pred_dist[ACTION_NAMES[p]] += 1
    print(f"Prediction distribution: {pred_dist}")

    gate = "PASS" if trained_acc > random_acc else "FAIL"
    print(f"\nGate: {gate}")

    results = {
        "version": "V0.3",
        "timestamp": datetime.now().isoformat(),
        "seed": seed,
        "episodes": episodes,
        "epsilon_start": epsilon_start,
        "epsilon_end": epsilon_end,
        "epsilon_decay": epsilon_decay,
        "learning_rate": learning_rate,
        "noise_level": noise_level,
        "trained_accuracy": round(trained_acc, 4),
        "random_accuracy": round(random_acc, 4),
        "improvement": round(trained_acc - random_acc, 4),
        "per_action_accuracy": per_action,
        "prediction_distribution": pred_dist,
        "final_epsilon": round(brain.get_epsilon(), 4),
        "avg_reward_last_50": round(float(np.mean(rewards_history[-50:])), 4),
        "gate": gate
    }

    return results


def main():
    results = train_rl()

    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "v03_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved.")
    return results


if __name__ == "__main__":
    main()