"""
NEXUS V0.2 — Numerical Gradient Checker

Verifies the backpropagation implementation using finite differences.
This is MANDATORY before proceeding to V0.3.

Target: maximum relative gradient error < 1e-4
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'v01'))

from neural_network_v02 import NeuralNetworkV02, cross_entropy_loss
from environment_v02 import AutomationEnvironmentV02


def numerical_gradient(nn: NeuralNetworkV02, X: np.ndarray, y: np.ndarray,
                        param_name: str, epsilon: float = 1e-5) -> np.ndarray:
    """
    Compute numerical gradient using central finite differences.

    For each parameter theta_i:
        grad_i = (L(theta_i + eps) - L(theta_i - eps)) / (2 * eps)

    Args:
        nn: Neural network
        X: Input data
        y: Target labels
        param_name: 'W1', 'b1', 'W2', or 'b2'
        epsilon: Perturbation size

    Returns:
        Numerical gradient array with same shape as the parameter
    """
    param = getattr(nn, param_name)
    num_grad = np.zeros_like(param)

    it = np.nditer(param, flags=['multi_index'])
    while not it.finished:
        idx = it.multi_index

        # Save original value
        original = param[idx]

        # f(theta + epsilon)
        param[idx] = original + epsilon
        probs_plus = nn.forward(X)
        loss_plus = cross_entropy_loss(probs_plus, y)

        # f(theta - epsilon)
        param[idx] = original - epsilon
        probs_minus = nn.forward(X)
        loss_minus = cross_entropy_loss(probs_minus, y)

        # Central difference
        num_grad[idx] = (loss_plus - loss_minus) / (2 * epsilon)

        # Restore
        param[idx] = original

        it.iternext()

    return num_grad


def relative_error(analytical: np.ndarray, numerical: np.ndarray) -> float:
    """
    Compute maximum relative error between analytical and numerical gradients.

    rel_error = |analytical - numerical| / max(|analytical| + |numerical|, epsilon)
    """
    diff = np.abs(analytical - numerical)
    denom = np.maximum(np.abs(analytical) + np.abs(numerical), 1e-8)
    rel_errors = diff / denom
    return float(np.max(rel_errors))


def run_gradient_check(seed: int = 42, n_samples: int = 20, epsilon: float = 1e-5,
                        tolerance: float = 1e-4) -> dict:
    """
    Run full gradient verification.

    Args:
        seed: Random seed
        n_samples: Number of samples for gradient check
        epsilon: Finite difference step size
        tolerance: Maximum acceptable relative error

    Returns:
        Dictionary of gradient check results
    """
    print("=" * 60)
    print("NEXUS V0.2 — Gradient Verification")
    print("=" * 60)
    print(f"Samples: {n_samples}, Epsilon: {epsilon}, Tolerance: {tolerance}")

    # Generate small dataset
    env = AutomationEnvironmentV02(seed=seed, noise_level=0.15)
    X, y, _ = env.generate_dataset(n_samples, noise_level=0.15)

    # Create network
    nn = NeuralNetworkV02(input_size=8, hidden_size=24, output_size=5, seed=seed)

    # Forward + backward to get analytical gradients
    nn.forward(X)
    analytical_grads = nn.backward(y)

    results = {}
    all_passed = True

    for param_name in ['W1', 'b1', 'W2', 'b2']:
        print(f"\nChecking {param_name} (shape: {getattr(nn, param_name).shape})...")

        # Get analytical gradient
        anal_grad = analytical_grads[param_name]

        # Get numerical gradient
        num_grad = numerical_gradient(nn, X, y, param_name, epsilon)

        # Compute relative error
        max_rel_error = relative_error(anal_grad, num_grad)

        passed = max_rel_error < tolerance
        status = "PASS" if passed else "FAIL"
        print(f"  Max relative error: {max_rel_error:.2e}  [{status}]")
        print(f"  Tolerance: {tolerance:.2e}")

        results[param_name] = {
            "shape": list(getattr(nn, param_name).shape),
            "max_relative_error": float(f"{max_rel_error:.2e}"),
            "tolerance": tolerance,
            "status": status
        }

        if not passed:
            all_passed = False
            # Print some details for debugging
            diff = np.abs(anal_grad - num_grad)
            max_idx = np.unravel_index(np.argmax(diff), diff.shape)
            print(f"  Worst element at {max_idx}:")
            print(f"    Analytical: {anal_grad[max_idx]:.8e}")
            print(f"    Numerical:  {num_grad[max_idx]:.8e}")
            print(f"    Diff:       {diff[max_idx]:.8e}")

    overall_status = "PASS" if all_passed else "FAIL"
    results["overall_status"] = overall_status
    results["epsilon"] = epsilon
    results["tolerance"] = tolerance

    print(f"\n{'=' * 60}")
    print(f"Gradient Check: {overall_status}")
    print(f"{'=' * 60}")

    if not all_passed:
        print("\nWARNING: Gradient check FAILED!")
        print("Backpropagation has errors. Must debug and fix before proceeding.")

    return results


def main():
    """Main entry point."""
    results = run_gradient_check()
    return results


if __name__ == "__main__":
    main()
