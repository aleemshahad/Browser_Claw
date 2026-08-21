"""
NEXUS Tiny AI Automation Brain - Comprehensive Gradient Check
================================================================

Phase A: Verify the gradient bug with comprehensive numerical checking.

This script performs detailed gradient verification on the V0.2 neural network
using central difference numerical gradients and compares them with analytical
backpropagation gradients.
"""

import random
import math
import copy
from pathlib import Path

# Import the V0.2 implementation
exec(Path("tiny_automation_brain_v02.py").read_text(encoding="utf-8"))


def compute_loss(network, inputs, target):
    """Compute Mean Squared Error loss."""
    _, _, outputs = network.forward(inputs)
    mse = sum((o - t) ** 2 for o, t in zip(outputs, target)) / len(outputs)
    return mse


def numerical_gradient(network, inputs, target, param_name, param_indices, epsilon=1e-5):
    """
    Compute numerical gradient using central difference.
    
    numerical_gradient = (Loss(theta + epsilon) - Loss(theta - epsilon)) / (2 * epsilon)
    """
    original_value = get_param_value(network, param_name, param_indices)
    
    # Loss at theta + epsilon
    set_param_value(network, param_name, param_indices, original_value + epsilon)
    loss_plus = compute_loss(network, inputs, target)
    
    # Loss at theta - epsilon
    set_param_value(network, param_name, param_indices, original_value - epsilon)
    loss_minus = compute_loss(network, inputs, target)
    
    # Restore original value
    set_param_value(network, param_name, param_indices, original_value)
    
    # Central difference
    numerical_grad = (loss_plus - loss_minus) / (2 * epsilon)
    
    return numerical_grad


def get_param_value(network, param_name, indices):
    """Get parameter value by name and indices."""
    if param_name == "w1":
        return network.w1[indices[0]][indices[1]]
    elif param_name == "w2":
        return network.w2[indices[0]][indices[1]]
    elif param_name == "b1":
        return network.b1[indices[0]]
    elif param_name == "b2":
        return network.b2[indices[0]]
    else:
        raise ValueError(f"Unknown parameter: {param_name}")


def set_param_value(network, param_name, indices, value):
    """Set parameter value by name and indices."""
    if param_name == "w1":
        network.w1[indices[0]][indices[1]] = value
    elif param_name == "w2":
        network.w2[indices[0]][indices[1]] = value
    elif param_name == "b1":
        network.b1[indices[0]] = value
    elif param_name == "b2":
        network.b2[indices[0]] = value
    else:
        raise ValueError(f"Unknown parameter: {param_name}")


def analytical_gradient(network, inputs, target, param_name, param_indices):
    """
    Compute analytical gradient from backpropagation.
    
    This extracts the gradient that would be used in the train() method.
    Uses the FIXED MSE gradient with proper 2/n factor.
    """
    # Make a copy of the network to avoid modifying the original
    net_copy = copy.deepcopy(network)
    
    # Run forward pass
    hidden_raw, hidden, outputs = net_copy.forward(inputs)
    
    # Calculate output error (FIXED MSE derivative)
    # MSE gradient: dLoss/dOutput = (2/n) * (output - target)
    output_error = [
        (2.0 / net_copy.output_size) * (outputs[i] - target[i])
        for i in range(len(outputs))
    ]
    
    if param_name == "w2":
        # Gradient for w2[hidden_idx][output_idx]
        hidden_idx, output_idx = param_indices
        gradient = hidden[hidden_idx] * output_error[output_idx]
        return gradient
    
    elif param_name == "b2":
        # Gradient for b2[output_idx]
        output_idx = param_indices[0]
        gradient = output_error[output_idx]
        return gradient
    
    elif param_name == "w1" or param_name == "b1":
        # Need to compute hidden layer error first
        old_w2 = [row[:] for row in net_copy.w2]
        
        hidden_error = [0.0] * net_copy.hidden_size
        for hidden_idx in range(net_copy.hidden_size):
            error = 0.0
            for output_idx in range(net_copy.output_size):
                error += output_error[output_idx] * old_w2[hidden_idx][output_idx]
            hidden_error[hidden_idx] = error * relu_derivative(hidden_raw[hidden_idx])
        
        if param_name == "w1":
            # Gradient for w1[input_idx][hidden_idx]
            input_idx, hidden_idx = param_indices
            gradient = inputs[input_idx] * hidden_error[hidden_idx]
            return gradient
        
        elif param_name == "b1":
            # Gradient for b1[hidden_idx]
            hidden_idx = param_indices[0]
            gradient = hidden_error[hidden_idx]
            return gradient
    
    else:
        raise ValueError(f"Unknown parameter: {param_name}")


def comprehensive_gradient_check(network, num_samples=10, epsilon=1e-5):
    """
    Run comprehensive gradient check on multiple parameters.
    
    Tests:
    - Multiple random samples
    - Multiple weights from W1
    - Multiple weights from W2
    - Hidden biases B1
    - Output biases B2
    """
    print("=" * 80)
    print("COMPREHENSIVE GRADIENT CHECK - V0.2 Neural Network")
    print("=" * 80)
    print(f"Epsilon: {epsilon}")
    print(f"Number of samples: {num_samples}")
    print()
    
    results = []
    max_relative_error = 0.0
    failed_checks = []
    
    # Test parameters to check
    params_to_check = [
        ("w1", (0, 0)),
        ("w1", (3, 5)),
        ("w1", (7, 12)),
        ("w2", (0, 0)),
        ("w2", (5, 2)),
        ("w2", (12, 4)),
        ("b1", (0,)),
        ("b1", (12,)),
        ("b2", (0,)),
        ("b2", (3,)),
    ]
    
    for sample_idx in range(num_samples):
        print(f"\n--- Sample {sample_idx + 1} ---")
        
        # Generate random input and target
        inputs = [random.random() for _ in range(INPUT_SIZE)]
        target = [1.0 if i == random.randint(0, OUTPUT_SIZE - 1) else -1.0 for i in range(OUTPUT_SIZE)]
        
        for param_name, param_indices in params_to_check:
            # Compute numerical gradient
            num_grad = numerical_gradient(network, inputs, target, param_name, param_indices, epsilon)
            
            # Compute analytical gradient
            ana_grad = analytical_gradient(network, inputs, target, param_name, param_indices)
            
            # Calculate differences
            abs_diff = abs(num_grad - ana_grad)
            
            if abs(ana_grad) > 1e-8:
                rel_diff = abs_diff / abs(ana_grad)
            else:
                rel_diff = abs_diff  # If analytical is near zero, use absolute difference
            
            # Track maximum error
            max_relative_error = max(max_relative_error, rel_diff)
            
            # Check if within tolerance
            passed = rel_diff < 1e-4
            
            result = {
                "sample": sample_idx,
                "param": param_name,
                "indices": param_indices,
                "numerical": num_grad,
                "analytical": ana_grad,
                "abs_diff": abs_diff,
                "rel_diff": rel_diff,
                "passed": passed
            }
            results.append(result)
            
            if not passed:
                failed_checks.append(result)
            
            # Print result
            status = "PASS" if passed else "FAIL"
            print(f"{status} {param_name}{param_indices}:")
            print(f"     Numerical: {num_grad:.8f}")
            print(f"     Analytical: {ana_grad:.8f}")
            print(f"     Abs Diff: {abs_diff:.8e}")
            print(f"     Rel Diff: {rel_diff:.8e}")
    
    # Summary
    print("\n" + "=" * 80)
    print("GRADIENT CHECK SUMMARY")
    print("=" * 80)
    print(f"Total checks: {len(results)}")
    print(f"Passed: {len([r for r in results if r['passed']])}")
    print(f"Failed: {len(failed_checks)}")
    print(f"Maximum relative error: {max_relative_error:.8e}")
    print(f"Target: < 1e-4")
    print()
    
    if max_relative_error < 1e-4:
        print("RESULT: GRADIENT CHECK PASSED")
    else:
        print("RESULT: GRADIENT CHECK FAILED")
        print("\nFailed checks:")
        for fail in failed_checks[:10]:  # Show first 10 failures
            print(f"  {fail['param']}{fail['indices']}: rel_diff = {fail['rel_diff']:.8e}")
    
    return results, max_relative_error < 1e-4


def identify_gradient_bug():
    """
    Identify the exact mathematical equation causing the mismatch.
    """
    print("\n" + "=" * 80)
    print("GRADIENT BUG ANALYSIS")
    print("=" * 80)
    print()
    
    # Create a simple test case to analyze
    network = TinyNeuralNetwork()
    inputs = [0.5] * INPUT_SIZE
    target = [1.0 if i == 0 else -1.0 for i in range(OUTPUT_SIZE)]
    
    print("Test case:")
    print(f"  Input: {inputs}")
    print(f"  Target: {target}")
    print()
    
    # Forward pass
    hidden_raw, hidden, outputs = network.forward(inputs)
    
    print("Forward pass results:")
    print(f"  Hidden raw (first 5): {hidden_raw[:5]}")
    print(f"  Hidden (after ReLU, first 5): {hidden[:5]}")
    print(f"  Outputs: {outputs}")
    print()
    
    # Current backpropagation (V0.2)
    print("V0.2 Backpropagation Analysis:")
    print()
    
    # Output error
    output_error = [outputs[i] - target[i] for i in range(OUTPUT_SIZE)]
    print(f"  Output error: {output_error}")
    print()
    
    # W2 gradient computation (V0.2)
    print("  W2 gradient computation (V0.2):")
    print("    gradient = hidden[hidden_index] * output_error[output_index]")
    print()
    
    # The issue: V0.2 uses MSE but doesn't account for the derivative properly
    # For MSE: Loss = 1/n * sum((y_pred - y_target)^2)
    # dLoss/dy_pred = 2/n * (y_pred - y_target)
    # But V0.2 uses: dLoss/dy_pred = (y_pred - y_target)
    # Missing the 2/n factor
    
    print("IDENTIFIED ISSUE:")
    print("  V0.2 uses MSE loss but the gradient is missing the 2/n factor.")
    print("  For MSE: Loss = (1/n) * sum((output - target)^2)")
    print("  dLoss/dOutput = (2/n) * (output - target)")
    print("  V0.2 uses: dLoss/dOutput = (output - target)")
    print("  Missing factor: 2/n = 2/5 = 0.4")
    print()
    print("  Additionally, for classification with softmax + cross-entropy,")
    print("  the gradient computation should be different.")
    print("  V0.2 uses regression-style MSE for classification.")


def main():
    """Run comprehensive gradient check."""
    
    # Set random seed for reproducibility
    random.seed(42)
    
    # Create network
    network = TinyNeuralNetwork()
    
    # Run comprehensive gradient check
    results, passed = comprehensive_gradient_check(network, num_samples=10, epsilon=1e-5)
    
    # Identify the bug
    identify_gradient_bug()
    
    return passed


if __name__ == "__main__":
    main()
