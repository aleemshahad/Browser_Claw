"""
NEXUS Tiny AI Automation Brain V0.2 - Technical Audit
======================================================

Deep analysis of the neural network, dataset, and evaluation.
"""

import random
import math
import json
from pathlib import Path
from collections import defaultdict

# Import from the main file
exec(Path("tiny_automation_brain_v02.py").read_text(encoding="utf-8"))


# ============================================================
# FEATURE RANGE ANALYSIS
# ============================================================

def analyze_feature_ranges():
    """Analyze feature ranges for each action to detect leakage."""
    
    print("\n" + "=" * 70)
    print("FEATURE RANGE ANALYSIS - Checking for Class Separability")
    print("=" * 70 + "\n")
    
    env = AutomationEnvironment()
    
    # Collect samples for each action
    samples = {action: [] for action in ACTIONS}
    
    for _ in range(10000):
        scenario = env.create_scenario()
        action = scenario["correct_action"]
        samples[action].append(scenario)
    
    feature_names = [
        "page_loaded",
        "element_visible", 
        "text_similarity",
        "aria_similarity",
        "element_count",
        "page_changed",
        "stale_error",
        "not_clickable"
    ]
    
    # Analyze each feature
    for feature_idx, feature_name in enumerate(feature_names):
        print(f"\n{feature_name}:")
        print("-" * 70)
        
        for action in ACTIONS:
            values = [s[feature_name] for s in samples[action]]
            min_val = min(values)
            max_val = max(values)
            mean_val = sum(values) / len(values)
            
            print(f"  {action:<20} Min: {min_val:.3f}  Max: {max_val:.3f}  Mean: {mean_val:.3f}")
    
    # Check for feature leakage
    print("\n" + "=" * 70)
    print("FEATURE LEAKAGE DETECTION")
    print("=" * 70 + "\n")
    
    leakage_report = []
    
    for feature_idx, feature_name in enumerate(feature_names):
        ranges = {}
        for action in ACTIONS:
            values = [s[feature_name] for s in samples[action]]
            ranges[action] = (min(values), max(values))
        
        # Check if ranges are mostly non-overlapping
        for action1 in ACTIONS:
            for action2 in ACTIONS:
                if action1 >= action2:
                    continue
                
                range1 = ranges[action1]
                range2 = ranges[action2]
                
                # Calculate overlap
                overlap_start = max(range1[0], range2[0])
                overlap_end = min(range1[1], range2[1])
                overlap = max(0, overlap_end - overlap_start)
                
                range1_width = range1[1] - range1[0]
                range2_width = range2[1] - range2[0]
                avg_width = (range1_width + range2_width) / 2
                
                if avg_width > 0:
                    overlap_ratio = overlap / avg_width
                else:
                    overlap_ratio = 0
                
                if overlap_ratio < 0.3:  # Less than 30% overlap
                    leakage_report.append({
                        "feature": feature_name,
                        "action1": action1,
                        "action2": action2,
                        "overlap_ratio": overlap_ratio,
                        "range1": range1,
                        "range2": range2
                    })
    
    if leakage_report:
        print("POTENTIAL FEATURE LEAKAGE DETECTED:")
        print("(Features with low overlap between action ranges)\n")
        
        for leak in leakage_report:
            print(f"Feature: {leak['feature']}")
            print(f"  {leak['action1']}: [{leak['range1'][0]:.3f}, {leak['range1'][1]:.3f}]")
            print(f"  {leak['action2']}: [{leak['range2'][0]:.3f}, {leak['range2'][1]:.3f}]")
            print(f"  Overlap ratio: {leak['overlap_ratio']:.3f}\n")
    else:
        print("No significant feature leakage detected.")
        print("Feature ranges have substantial overlap between classes.\n")


# ============================================================
# NEURAL NETWORK CORRECTNESS CHECK
# ============================================================

def check_neural_network_correctness():
    """Verify forward/backprop implementation."""
    
    print("\n" + "=" * 70)
    print("NEURAL NETWORK CORRECTNESS AUDIT")
    print("=" * 70 + "\n")
    
    network = TinyNeuralNetwork()
    
    # Test forward pass
    print("1. Forward Pass Test:")
    test_input = [0.5] * INPUT_SIZE
    hidden_raw, hidden, outputs = network.forward(test_input)
    
    print(f"   Input: {test_input}")
    print(f"   Hidden layer size: {len(hidden)}")
    print(f"   Output layer size: {len(outputs)}")
    print(f"   All hidden values >= 0 (ReLU): {all(h >= 0 for h in hidden)}")
    print(f"   Hidden raw values match ReLU: {all(hidden[i] == max(0, hidden_raw[i]) for i in range(len(hidden)))}")
    
    # Test ReLU derivative
    print("\n2. ReLU Derivative Test:")
    test_values = [-2.0, -0.5, 0.0, 0.5, 2.0]
    for val in test_values:
        deriv = relu_derivative(val)
        expected = 1.0 if val > 0 else 0.0
        status = "OK" if deriv == expected else "FAIL"
        print(f"   {status} relu_derivative({val:.1f}) = {deriv} (expected {expected})")
    
    # Test softmax
    print("\n3. Softmax Test:")
    test_scores = [1.0, 2.0, 3.0, 4.0, 5.0]
    probs = softmax(test_scores)
    print(f"   Input scores: {test_scores}")
    print(f"   Output probs: {[f'{p:.4f}' for p in probs]}")
    print(f"   Sum ~= 1.0: {abs(sum(probs) - 1.0) < 0.0001}")
    print(f"   Monotonic (higher score = higher prob): {all(probs[i] <= probs[i+1] for i in range(len(probs)-1))}")
    
    # Test gradient computation (numerical gradient check)
    print("\n4. Gradient Computation Test (Numerical Check):")
    
    # Create a simple test case
    network = TinyNeuralNetwork()
    test_input = [random.random() for _ in range(INPUT_SIZE)]
    test_target = [1.0 if i == 0 else -1.0 for i in range(OUTPUT_SIZE)]
    
    # Get current loss
    _, _, outputs = network.forward(test_input)
    current_loss = sum((o - t) ** 2 for o, t in zip(outputs, test_target)) / OUTPUT_SIZE
    
    # Numerical gradient for w2[0][0]
    epsilon = 1e-5
    original_w2_00 = network.w2[0][0]
    
    network.w2[0][0] += epsilon
    _, _, outputs_plus = network.forward(test_input)
    loss_plus = sum((o - t) ** 2 for o, t in zip(outputs_plus, test_target)) / OUTPUT_SIZE
    
    network.w2[0][0] = original_w2_00 - epsilon
    _, _, outputs_minus = network.forward(test_input)
    loss_minus = sum((o - t) ** 2 for o, t in zip(outputs_minus, test_target)) / OUTPUT_SIZE
    
    network.w2[0][0] = original_w2_00  # Restore
    
    numerical_gradient = (loss_plus - loss_minus) / (2 * epsilon)
    
    # Analytical gradient from backprop
    network.train(test_input, test_target)
    # Note: train modifies weights, so we need to recompute
    network = TinyNeuralNetwork()  # Fresh network
    hidden_raw, hidden, outputs = network.forward(test_input)
    output_error = [outputs[i] - test_target[i] for i in range(OUTPUT_SIZE)]
    analytical_gradient = hidden[0] * output_error[0]
    
    print(f"   Numerical gradient: {numerical_gradient:.8f}")
    print(f"   Analytical gradient: {analytical_gradient:.8f}")
    print(f"   Difference: {abs(numerical_gradient - analytical_gradient):.8f}")
    print(f"   Match (diff < 1e-4): {abs(numerical_gradient - analytical_gradient) < 1e-4}")
    
    # Check weight initialization
    print("\n5. Weight Initialization Test:")
    network = TinyNeuralNetwork()
    
    w1_flat = [val for row in network.w1 for val in row]
    w2_flat = [val for row in network.w2 for val in row]
    
    print(f"   W1 range: [{min(w1_flat):.6f}, {max(w1_flat):.6f}]")
    print(f"   W2 range: [{min(w2_flat):.6f}, {max(w2_flat):.6f}]")
    print(f"   W1 mean: {sum(w1_flat)/len(w1_flat):.6f}")
    print(f"   W2 mean: {sum(w2_flat)/len(w2_flat):.6f}")
    
    # Xavier initialization check
    expected_limit1 = math.sqrt(6 / (INPUT_SIZE + HIDDEN_SIZE))
    expected_limit2 = math.sqrt(6 / (HIDDEN_SIZE + OUTPUT_SIZE))
    
    print(f"Expected W1 limit (Xavier): +/-{expected_limit1:.6f}")
    print(f"Expected W2 limit (Xavier): +/-{expected_limit2:.6f}")
    print(f"   W1 within expected bounds: {max(abs(v) for v in w1_flat) <= expected_limit1 * 1.1}")
    print(f"   W2 within expected bounds: {max(abs(v) for v in w2_flat) <= expected_limit2 * 1.1}")


# ============================================================
# STRONGER EVALUATION - AMBIGUOUS SCENARIOS
# ============================================================

def test_ambiguous_scenarios(network):
    """Test scenarios with overlapping/conflicting signals."""
    
    print("\n" + "=" * 70)
    print("AMBIGUOUS SCENARIO TESTING")
    print("=" * 70 + "\n")
    
    ambiguous_tests = [
        {
            "name": "High Text AND ARIA Similarity (Conflict)",
            "state": [0.95, 0.90, 0.91, 0.90, 0.60, 0.10, 0.00, 0.10],
            "expected": "Should be uncertain between SEARCH_TEXT and SEARCH_ARIA"
        },
        {
            "name": "Page Loaded BUT High Stale Error",
            "state": [0.95, 0.90, 0.85, 0.88, 0.60, 0.90, 0.82, 0.75],
            "expected": "Conflict between normal state and stale error"
        },
        {
            "name": "All Features Medium (Ambiguous)",
            "state": [0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50],
            "expected": "No clear signal - should have low confidence"
        },
        {
            "name": "High Not Clickable BUT Low Visibility",
            "state": [0.90, 0.20, 0.70, 0.70, 0.50, 0.20, 0.00, 0.85],
            "expected": "Conflict between scroll need and element state"
        },
        {
            "name": "Page Changed BUT No Stale Error",
            "state": [0.90, 0.80, 0.70, 0.70, 0.60, 0.85, 0.10, 0.20],
            "expected": "Page changed but no explicit stale error"
        },
        {
            "name": "Low Page Load BUT High Similarity",
            "state": [0.30, 0.60, 0.85, 0.85, 0.50, 0.70, 0.00, 0.20],
            "expected": "Conflict: page not loaded but elements match"
        }
    ]
    
    for test in ambiguous_tests:
        scores = network.predict(test["state"])
        probs = softmax(scores)
        
        best_idx = probs.index(max(probs))
        best_action = ACTIONS[best_idx]
        confidence = probs[best_idx]
        
        # Sort actions by probability
        sorted_actions = sorted(zip(ACTIONS, probs), key=lambda x: -x[1])
        
        print(f"Test: {test['name']}")
        print(f"State: {test['state']}")
        print(f"Expected: {test['expected']}")
        print(f"Predicted: {best_action} (confidence: {confidence:.3f})")
        print("Action probabilities:")
        for action, prob in sorted_actions:
            print(f"  {action:<20} {prob:.3f} {'#' * int(prob * 30)}")
        print()


# ============================================================
# NOISy INPUT TESTING
# ============================================================

def test_noisy_inputs(network):
    """Test model robustness to noisy inputs."""
    
    print("\n" + "=" * 70)
    print("NOISY INPUT ROBUSTNESS TEST")
    print("=" * 70 + "\n")
    
    env = AutomationEnvironment()
    
    # Create clean scenarios
    clean_scenarios = [env.create_scenario() for _ in range(100)]
    
    noise_levels = [0.0, 0.05, 0.10, 0.15, 0.20]
    
    for noise_level in noise_levels:
        correct = 0
        total = len(clean_scenarios)
        
        for scenario in clean_scenarios:
            state = scenario_to_state(scenario)
            correct_action = scenario["correct_action"]
            
            # Add noise
            noisy_state = [
                max(0.0, min(1.0, val + random.uniform(-noise_level, noise_level)))
                for val in state
            ]
            
            scores = network.predict(noisy_state)
            predicted_idx = scores.index(max(scores))
            predicted_action = ACTIONS[predicted_idx]
            
            if predicted_action == correct_action:
                correct += 1
        
        accuracy = correct / total * 100
        print(f"Noise level +/-{noise_level:.2f}: {accuracy:.2f}% accuracy ({correct}/{total})")


# ============================================================
# CONFUSION MATRIX
# ============================================================

def generate_confusion_matrix(network, tests=2000):
    """Generate confusion matrix and detailed metrics."""
    
    print("\n" + "=" * 70)
    print("CONFUSION MATRIX AND DETAILED METRICS")
    print("=" * 70 + "\n")
    
    env = AutomationEnvironment()
    
    # Initialize confusion matrix
    confusion = {actual: {predicted: 0 for predicted in ACTIONS} for actual in ACTIONS}
    
    for _ in range(tests):
        scenario = env.create_scenario()
        state = scenario_to_state(scenario)
        correct_action = scenario["correct_action"]
        
        scores = network.predict(state)
        predicted_idx = scores.index(max(scores))
        predicted_action = ACTIONS[predicted_idx]
        
        confusion[correct_action][predicted_action] += 1
    
    # Print confusion matrix
    print("Confusion Matrix (Actual -> Predicted):")
    print("-" * 70)
    
    # Header
    print(f"{'':<20}", end="")
    for action in ACTIONS:
        print(f"{action[:10]:>10}", end="")
    print()
    
    # Rows
    for actual in ACTIONS:
        print(f"{actual:<20}", end="")
        for predicted in ACTIONS:
            count = confusion[actual][predicted]
            print(f"{count:>10}", end="")
        print()
    
    # Calculate metrics
    print("\nPer-Class Metrics:")
    print("-" * 70)
    
    for action in ACTIONS:
        total_actual = sum(confusion[action].values())
        correct = confusion[action][action]
        
        # Precision: TP / (TP + FP)
        tp = confusion[action][action]
        fp = sum(confusion[other][action] for other in ACTIONS if other != action)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        
        # Recall: TP / (TP + FN)
        fn = sum(confusion[action][other] for other in ACTIONS if other != action)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        # F1 Score
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # Accuracy for this class
        accuracy = correct / total_actual if total_actual > 0 else 0
        
        print(f"\n{action}:")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        print(f"  Accuracy:  {accuracy:.4f} ({correct}/{total_actual})")
    
    # Overall accuracy
    total_correct = sum(confusion[action][action] for action in ACTIONS)
    total_tests = sum(sum(confusion[action].values()) for action in ACTIONS)
    overall_accuracy = total_correct / total_tests
    
    print(f"\nOverall Accuracy: {overall_accuracy:.4f} ({total_correct}/{total_tests})")


# ============================================================
# CONFIDENCE CALIBRATION ANALYSIS
# ============================================================

def analyze_confidence_calibration(network, tests=1000):
    """Analyze whether confidence values are calibrated."""
    
    print("\n" + "=" * 70)
    print("CONFIDENCE CALIBRATION ANALYSIS")
    print("=" * 70 + "\n")
    
    env = AutomationEnvironment()
    
    confidence_bins = {
        "0.0-0.2": {"correct": 0, "total": 0},
        "0.2-0.4": {"correct": 0, "total": 0},
        "0.4-0.6": {"correct": 0, "total": 0},
        "0.6-0.8": {"correct": 0, "total": 0},
        "0.8-1.0": {"correct": 0, "total": 0},
    }
    
    for _ in range(tests):
        scenario = env.create_scenario()
        state = scenario_to_state(scenario)
        correct_action = scenario["correct_action"]
        
        scores = network.predict(state)
        probs = softmax(scores)
        
        best_idx = probs.index(max(probs))
        confidence = probs[best_idx]
        predicted_action = ACTIONS[best_idx]
        
        # Bin the confidence
        if confidence < 0.2:
            bin_name = "0.0-0.2"
        elif confidence < 0.4:
            bin_name = "0.2-0.4"
        elif confidence < 0.6:
            bin_name = "0.4-0.6"
        elif confidence < 0.8:
            bin_name = "0.6-0.8"
        else:
            bin_name = "0.8-1.0"
        
        confidence_bins[bin_name]["total"] += 1
        if predicted_action == correct_action:
            confidence_bins[bin_name]["correct"] += 1
    
    print("Confidence Calibration:")
    print("(Does predicted confidence match actual accuracy?)")
    print("-" * 70)
    
    for bin_name in ["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]:
        stats = confidence_bins[bin_name]
        if stats["total"] > 0:
            accuracy = stats["correct"] / stats["total"]
            print(f"{bin_name:<10} Predicted: {bin_name}  Actual: {accuracy:.3f}  ({stats['correct']}/{stats['total']})")
    
    # Calculate Expected Calibration Error (ECE)
    ece = 0.0
    total_samples = 0
    
    for bin_name in ["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]:
        stats = confidence_bins[bin_name]
        if stats["total"] > 0:
            bin_center = (float(bin_name.split("-")[0]) + float(bin_name.split("-")[1])) / 2
            accuracy = stats["correct"] / stats["total"]
            bin_weight = stats["total"]
            ece += abs(accuracy - bin_center) * bin_weight
            total_samples += bin_weight
    
    if total_samples > 0:
        ece /= total_samples
    
    print(f"\nExpected Calibration Error (ECE): {ece:.4f}")
    print("(Lower is better, 0 = perfectly calibrated)")


# ============================================================
# MAIN AUDIT
# ============================================================

def run_full_audit():
    """Run complete technical audit."""
    
    print("=" * 70)
    print("NEXUS TINY AI BRAIN V0.2 - TECHNICAL AUDIT")
    print("=" * 70)
    
    # Load or train network
    if Path(MODEL_FILE).exists():
        print(f"\nLoading existing model from {MODEL_FILE}...")
        network = TinyNeuralNetwork.load()
    else:
        print(f"\nNo existing model found. Training new model...")
        network = train_model(epochs=20000, report_every=1000)
    
    # Run all audits
    analyze_feature_ranges()
    check_neural_network_correctness()
    test_ambiguous_scenarios(network)
    test_noisy_inputs(network)
    generate_confusion_matrix(network, tests=2000)
    analyze_confidence_calibration(network, tests=1000)
    
    print("\n" + "=" * 70)
    print("AUDIT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    run_full_audit()
