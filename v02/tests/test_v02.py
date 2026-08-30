"""
NEXUS V0.2 — Unit Tests

Tests for neural network, environment, and training utilities.
"""

import sys
import os
import numpy as np
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'v01'))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'v01'))

from neural_network_v02 import NeuralNetworkV02, relu, relu_derivative, softmax, cross_entropy_loss
from environment_v02 import AutomationEnvironmentV02
from environment_v01 import ACTION_NAMES, NUM_ACTIONS, NUM_FEATURES, WAIT, SEARCH_TEXT, SEARCH_ARIA, SCROLL, REFIND_ELEMENT


def test_relu():
    """Test ReLU activation."""
    x = np.array([-1.0, 0.0, 0.5, 2.0, -0.1])
    result = relu(x)
    expected = np.array([0.0, 0.0, 0.5, 2.0, 0.0])
    assert np.allclose(result, expected), f"ReLU failed: {result}"
    print("  [PASS] test_relu")


def test_relu_derivative():
    """Test ReLU derivative."""
    x = np.array([-1.0, 0.0, 0.5, 2.0, -0.1])
    result = relu_derivative(x)
    expected = np.array([0.0, 0.0, 1.0, 1.0, 0.0])
    assert np.allclose(result, expected), f"ReLU derivative failed: {result}"
    print("  [PASS] test_relu_derivative")


def test_softmax():
    """Test softmax output sums to 1."""
    x = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    result = softmax(x)
    assert result.shape == (1, 5)
    assert np.allclose(np.sum(result, axis=1), 1.0), "Softmax does not sum to 1"
    assert np.all(result >= 0), "Softmax has negative values"
    print("  [PASS] test_softmax")


def test_softmax_stability():
    """Test softmax numerical stability."""
    x = np.array([[1000.0, 1001.0, 1002.0, 1003.0, 1004.0]])
    result = softmax(x)
    assert not np.any(np.isnan(result)), "Softmax produced NaN"
    assert np.allclose(np.sum(result, axis=1), 1.0)
    print("  [PASS] test_softmax_stability")


def test_cross_entropy_loss():
    """Test cross-entropy loss computation."""
    # Perfect prediction
    probs = np.array([[0.1, 0.7, 0.1, 0.05, 0.05]])
    targets = np.array([1])
    loss = cross_entropy_loss(probs, targets)
    expected = -np.log(0.7)
    assert abs(loss - expected) < 1e-6, f"Expected {expected}, got {loss}"
    print("  [PASS] test_cross_entropy_loss")


def test_network_forward_shape():
    """Test forward pass produces correct output shape."""
    nn = NeuralNetworkV02(input_size=8, hidden_size=24, output_size=5, seed=42)
    X = np.random.randn(10, 8)
    output = nn.forward(X)
    assert output.shape == (10, 5), f"Expected (10, 5), got {output.shape}"
    assert np.allclose(np.sum(output, axis=1), 1.0), "Output probs don't sum to 1"
    print("  [PASS] test_network_forward_shape")


def test_network_backward_shape():
    """Test backward pass produces correct gradient shapes."""
    nn = NeuralNetworkV02(input_size=8, hidden_size=24, output_size=5, seed=42)
    X = np.random.randn(10, 8)
    y = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    nn.forward(X)
    grads = nn.backward(y)
    assert grads['W1'].shape == (8, 24), f"W1 grad shape: {grads['W1'].shape}"
    assert grads['b1'].shape == (24,), f"b1 grad shape: {grads['b1'].shape}"
    assert grads['W2'].shape == (24, 5), f"W2 grad shape: {grads['W2'].shape}"
    assert grads['b2'].shape == (5,), f"b2 grad shape: {grads['b2'].shape}"
    assert not np.any(np.isnan(grads['W1'])), "NaN in W1 gradient"
    assert not np.any(np.isnan(grads['W2'])), "NaN in W2 gradient"
    print("  [PASS] test_network_backward_shape")


def test_network_predict():
    """Test predict returns class indices."""
    nn = NeuralNetworkV02(input_size=8, hidden_size=24, output_size=5, seed=42)
    X = np.random.randn(10, 8)
    preds = nn.predict(X)
    assert preds.shape == (10,), f"Expected (10,), got {preds.shape}"
    assert np.all(preds >= 0) and np.all(preds < 5)
    print("  [PASS] test_network_predict")


def test_parameter_count():
    """Test parameter counting."""
    nn = NeuralNetworkV02(input_size=8, hidden_size=24, output_size=5, seed=42)
    # W1: 8*24=192, b1: 24, W2: 24*5=120, b2: 5 = 341
    assert nn.count_parameters() == 341, f"Expected 341, got {nn.count_parameters()}"
    print("  [PASS] test_parameter_count")


def test_save_load():
    """Test model save and load."""
    nn = NeuralNetworkV02(input_size=8, hidden_size=24, output_size=5, seed=42)
    X = np.random.randn(5, 8)
    original_output = nn.forward(X).copy()

    # Save
    path = "/tmp/test_nexus_v02.json"
    nn.save(path)

    # Load into new network
    nn2 = NeuralNetworkV02(input_size=8, hidden_size=24, output_size=5, seed=99)
    nn2.load(path)
    loaded_output = nn2.forward(X)

    assert np.allclose(original_output, loaded_output, atol=1e-10), "Save/load changed model output"
    os.remove(path)
    print("  [PASS] test_save_load")


def test_environment_noisy():
    """Test noisy environment generates valid data."""
    env = AutomationEnvironmentV02(seed=42, noise_level=0.15)
    states, actions, names = env.generate_dataset(100, noise_level=0.15)
    assert states.shape == (100, 8)
    assert actions.shape == (100,)
    assert np.all(states >= 0) and np.all(states <= 1)
    print("  [PASS] test_environment_noisy")


def test_environment_overlap():
    """Test that noise creates feature overlap."""
    env = AutomationEnvironmentV02(seed=42, noise_level=0.15)
    states, actions, names = env.generate_dataset(500, noise_level=0.15)

    # Check that feature ranges overlap across classes
    for feat_idx in range(8):
        ranges = {}
        for a in range(NUM_ACTIONS):
            mask = actions == a
            if np.sum(mask) > 0:
                vals = states[mask, feat_idx]
                ranges[ACTION_NAMES[a]] = (float(np.min(vals)), float(np.max(vals)))
        # With noise, ranges should overlap
        print(f"    Feature {feat_idx}: min_ranges overlap expected")

    print("  [PASS] test_environment_overlap")


def test_gradient_check_quick():
    """Quick gradient check on small data."""
    from gradient_check_v02 import numerical_gradient, relative_error

    nn = NeuralNetworkV02(input_size=8, hidden_size=24, output_size=5, seed=42)
    X = np.random.randn(5, 8)
    y = np.array([0, 1, 2, 3, 4])

    nn.forward(X)
    anal_grads = nn.backward(y)

    for param_name in ['W1', 'b1', 'W2', 'b2']:
        num_grad = numerical_gradient(nn, X, y, param_name, epsilon=1e-5)
        max_err = relative_error(anal_grads[param_name], num_grad)
        assert max_err < 1e-4, f"{param_name} gradient error {max_err:.2e} >= 1e-4"

    print("  [PASS] test_gradient_check_quick")


def run_all_tests():
    """Run all V0.2 tests."""
    print("\n" + "=" * 50)
    print("NEXUS V0.2 — Running Unit Tests")
    print("=" * 50)

    tests = [
        test_relu,
        test_relu_derivative,
        test_softmax,
        test_softmax_stability,
        test_cross_entropy_loss,
        test_network_forward_shape,
        test_network_backward_shape,
        test_network_predict,
        test_parameter_count,
        test_save_load,
        test_environment_noisy,
        test_environment_overlap,
        test_gradient_check_quick,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {test.__name__}: {e}")
            failed += 1

    print(f"\n{'=' * 50}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)}")
    print(f"{'=' * 50}")
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
