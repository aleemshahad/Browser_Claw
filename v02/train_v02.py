"""
NEXUS V0.2 — Training Script

Trains the scratch-built neural network on the automation dataset.
Uses mini-batch gradient descent with cross-entropy loss.
"""

import sys
import os
import json
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# V0.2 needs V0.1 environment imports
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'v01'))

from neural_network_v02 import NeuralNetworkV02, cross_entropy_loss
from environment_v02 import AutomationEnvironmentV02
from environment_v01 import ACTION_NAMES, NUM_ACTIONS


def train(epochs: int = 500, lr: float = 0.01, batch_size: int = 32,
          hidden_size: int = 24, seed: int = 42, noise_level: float = 0.15,
          n_train: int = 800, n_test: int = 200) -> dict:
    """
    Train the neural network.

    Returns:
        Dictionary of training results
    """
    print("=" * 60)
    print("NEXUS V0.2 — Neural Network Training")
    print("=" * 60)
    print(f"Architecture: 8 → {hidden_size} (ReLU) → 5 (Softmax)")
    print(f"Epochs: {epochs}, LR: {lr}, Batch: {batch_size}")
    print(f"Noise level: {noise_level}")
    print(f"Train/Test: {n_train}/{n_test}")

    # Generate datasets
    train_env = AutomationEnvironmentV02(seed=seed, noise_level=noise_level)
    test_env = AutomationEnvironmentV02(seed=seed + 1000, noise_level=noise_level)

    train_states, train_actions, train_names = train_env.generate_dataset(n_train, noise_level=noise_level)
    test_states, test_actions, test_names = test_env.generate_dataset(n_test, noise_level=noise_level)

    print(f"Train action distribution: {train_env.get_action_distribution(train_actions)}")
    print(f"Test action distribution: {test_env.get_action_distribution(test_actions)}")

    # Create network
    nn = NeuralNetworkV02(input_size=8, hidden_size=hidden_size, output_size=NUM_ACTIONS, seed=seed)
    print(f"Total parameters: {nn.count_parameters()}")

    # Training loop
    train_losses = []
    test_losses = []
    train_accuracies = []
    test_accuracies = []

    n_batches = max(1, n_train // batch_size)

    for epoch in range(epochs):
        # Shuffle training data
        indices = np.random.RandomState(seed + epoch).permutation(n_train)
        X_shuffled = train_states[indices]
        y_shuffled = train_actions[indices]

        epoch_loss = 0.0
        epoch_correct = 0

        for b in range(n_batches):
            start = b * batch_size
            end = min(start + batch_size, n_train)
            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            # Forward
            probs = nn.forward(X_batch)
            batch_loss = cross_entropy_loss(probs, y_batch)
            epoch_loss += batch_loss * (end - start)

            # Predictions
            preds = np.argmax(probs, axis=1)
            epoch_correct += np.sum(preds == y_batch)

            # Backward
            grads = nn.backward(y_batch)

            # Update
            nn.update(grads, lr)

        # Epoch metrics
        avg_train_loss = epoch_loss / n_train
        train_acc = epoch_correct / n_train
        train_losses.append(float(avg_train_loss))
        train_accuracies.append(float(train_acc))

        # Test evaluation
        test_probs = nn.forward(test_states)
        test_loss = cross_entropy_loss(test_probs, test_actions)
        test_preds = np.argmax(test_probs, axis=1)
        test_acc = float(np.mean(test_preds == test_actions))
        test_losses.append(float(test_loss))
        test_accuracies.append(float(test_acc))

        if (epoch + 1) % 100 == 0:
            print(f"  Epoch {epoch+1:4d}: train_loss={avg_train_loss:.4f}  train_acc={train_acc:.4f}  "
                  f"test_loss={test_loss:.4f}  test_acc={test_acc:.4f}")

    # Final evaluation
    final_test_probs = nn.forward(test_states)
    final_test_preds = np.argmax(final_test_probs, axis=1)
    final_test_acc = float(np.mean(final_test_preds == test_actions))

    # Per-action accuracy
    per_action = {}
    for a in range(NUM_ACTIONS):
        mask = test_actions == a
        if np.sum(mask) > 0:
            per_action[ACTION_NAMES[a]] = round(float(np.mean(final_test_preds[mask] == test_actions[mask])), 4)
        else:
            per_action[ACTION_NAMES[a]] = 0.0

    print(f"\nFinal test accuracy: {final_test_acc:.4f}")
    print(f"Per-action accuracy: {per_action}")

    # Save model
    model_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "nexus_brain_v02.json")
    nn.save(model_path)
    print(f"Model saved to: {model_path}")

    results = {
        "version": "V0.2",
        "timestamp": datetime.now().isoformat(),
        "seed": seed,
        "architecture": f"8-{hidden_size}-5",
        "epochs": epochs,
        "learning_rate": lr,
        "batch_size": batch_size,
        "noise_level": noise_level,
        "n_train": n_train,
        "n_test": n_test,
        "n_parameters": nn.count_parameters(),
        "final_train_accuracy": round(train_accuracies[-1], 4),
        "final_test_accuracy": round(final_test_acc, 4),
        "final_train_loss": round(train_losses[-1], 4),
        "final_test_loss": round(test_losses[-1], 4),
        "per_action_accuracy": per_action,
        "train_losses_sample": [round(x, 4) for x in train_losses[::50]],
        "test_losses_sample": [round(x, 4) for x in test_losses[::50]],
        "train_accuracies_sample": [round(x, 4) for x in train_accuracies[::50]],
        "test_accuracies_sample": [round(x, 4) for x in test_accuracies[::50]]
    }

    return results


def main():
    """Main entry point."""
    results = train()

    # Save results
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "v02_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_path}")

    return results


if __name__ == "__main__":
    main()
