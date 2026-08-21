"""
NEXUS V0.3.1 - Detailed Validation Metrics
==========================================

Comprehensive validation including per-action metrics, noise robustness,
ambiguous scenarios, feature leakage, and confidence calibration.
"""

import random
import statistics
from typing import Dict, List
import json

from nexus_brain_v03_baseline import NeuralContextualBandit, ACTIONS
from environment_v03_baseline import RealisticEnvironment as V03Environment

from nexus_brain_v031 import NeuralContextualBandit as V031Bandit
from environment_v031 import RealisticEnvironment as V031Environment


def train_single_model(env_class, bandit_class, seed, episodes=10000):
    """Train a single model for detailed analysis."""
    random.seed(seed)
    env = env_class(seed=seed)
    bandit = bandit_class(input_size=8, hidden_size=24, output_size=5)
    
    for episode in range(episodes):
        env_state = env.reset()
        state = env_state["state"]
        scenario = env_state["scenario"]
        
        action_idx = bandit.select_action(state, training=True)
        action = ACTIONS[action_idx]
        
        reward, done, info = env.step(action, scenario)
        bandit.update(state, action_idx, reward)
    
    return bandit


def detailed_evaluation(bandit, env_class, seed=100, episodes=1000):
    """Detailed evaluation with per-action metrics."""
    random.seed(seed)
    env = env_class(seed=seed)
    
    confusion_matrix = {actual: {predicted: 0 for predicted in ACTIONS} for actual in ACTIONS}
    action_counts = {action: 0 for action in ACTIONS}
    scenario_counts = {action: 0 for action in ACTIONS}
    
    for _ in range(episodes):
        env_state = env.reset()
        state = env_state["state"]
        scenario = env_state["scenario"]
        
        action_idx = bandit.select_action(state, training=False)
        action = ACTIONS[action_idx]
        
        reward, done, info = env.step(action, scenario)
        
        confusion_matrix[scenario["scenario_type"]][action] += 1
        action_counts[action] += 1
        scenario_counts[scenario["scenario_type"]] += 1
    
    # Calculate per-action accuracy
    per_action_accuracy = {}
    for action in ACTIONS:
        total = sum(confusion_matrix[action].values())
        if total > 0:
            per_action_accuracy[action] = confusion_matrix[action][action] / total
        else:
            per_action_accuracy[action] = 0.0
    
    # Overall accuracy
    total_correct = sum(confusion_matrix[action][action] for action in ACTIONS)
    total_actions = sum(sum(confusion_matrix[action].values()) for action in ACTIONS)
    overall_accuracy = total_correct / total_actions if total_actions > 0 else 0
    
    return {
        "overall_accuracy": overall_accuracy,
        "per_action_accuracy": per_action_accuracy,
        "confusion_matrix": confusion_matrix,
        "action_distribution": action_counts,
        "scenario_distribution": scenario_counts
    }


def noise_robustness_test(bandit, env_class, seed=100, episodes=1000):
    """Test noise robustness."""
    noise_levels = [0.0, 0.05, 0.10, 0.15, 0.20]
    results = {}
    
    for noise in noise_levels:
        random.seed(seed)
        env = env_class(seed=seed)
        
        correct = 0
        for _ in range(episodes):
            env_state = env.reset()
            state = env_state["state"]
            scenario = env_state["scenario"]
            
            noisy_state = [
                max(0.0, min(1.0, val + random.uniform(-noise, noise)))
                for val in state
            ]
            
            action_idx = bandit.select_action(noisy_state, training=False)
            action = ACTIONS[action_idx]
            
            if action == scenario["scenario_type"]:
                correct += 1
        
        results[noise] = correct / episodes
    
    return results


def ambiguous_scenario_test(bandit, env_class, seed=100, episodes=200):
    """Test ambiguous scenarios."""
    random.seed(seed)
    env = env_class(seed=seed)
    
    scenario_results = {}
    for scenario_type in ["HIGH_TEXT_ARIA_CONFLICT", "SCROLL_WAIT_CONFLICT", "PAGE_LOADED_STALE_CONFLICT", "MEDIUM_ALL_FEATURES"]:
        reasonable = 0
        total = 0
        
        for _ in range(episodes):
            # Force specific scenario type
            scenario = env._create_ambiguous_scenario()
            if scenario["scenario_type"] != scenario_type:
                continue
            
            state = env._scenario_to_state(scenario)
            action_idx = bandit.select_action(state, training=False)
            action = ACTIONS[action_idx]
            
            clearly_wrong = env._get_clearly_wrong_actions(scenario_type)
            if action not in clearly_wrong:
                reasonable += 1
            total += 1
        
        if total > 0:
            scenario_results[scenario_type] = reasonable / total
        else:
            scenario_results[scenario_type] = 0.0
    
    return scenario_results


def feature_leakage_test(env_class, seed=42):
    """Test for feature leakage."""
    from feature_analysis import test_simple_threshold_rules
    
    random.seed(seed)
    env = env_class(seed=seed)
    
    samples_by_action = {action: [] for action in ACTIONS}
    for _ in range(5000):
        scenario = env._create_scenario()
        samples_by_action[scenario["scenario_type"]].append(scenario)
    
    single_results, _ = test_simple_threshold_rules(samples_by_action)
    high_accuracy_rules = [r for r in single_results if r["accuracy"] > 0.95]
    
    return len(high_accuracy_rules)


def confidence_calibration_test(bandit, env_class, seed=44, episodes=1000):
    """Test confidence calibration."""
    random.seed(seed)
    env = env_class(seed=seed)
    
    confidence_bins = {
        "0.0-0.2": {"correct": 0, "total": 0},
        "0.2-0.4": {"correct": 0, "total": 0},
        "0.4-0.6": {"correct": 0, "total": 0},
        "0.6-0.8": {"correct": 0, "total": 0},
        "0.8-1.0": {"correct": 0, "total": 0},
    }
    
    brier_sum = 0.0
    brier_count = 0
    
    for _ in range(episodes):
        env_state = env.reset()
        state = env_state["state"]
        scenario = env_state["scenario"]
        
        probs = bandit.get_action_probabilities(state)
        action_idx = probs.index(max(probs))
        confidence = probs[action_idx]
        
        reward, done, info = env.step(ACTIONS[action_idx], scenario)
        is_correct = (ACTIONS[action_idx] == scenario["scenario_type"])
        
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
        if is_correct:
            confidence_bins[bin_name]["correct"] += 1
        
        correct_vector = [1.0 if a == scenario["scenario_type"] else 0.0 for a in ACTIONS]
        brier_sum += sum((p - c) ** 2 for p, c in zip(probs, correct_vector))
        brier_count += 1
    
    # ECE
    ece = 0.0
    total = 0
    for bin_name in confidence_bins:
        if confidence_bins[bin_name]["total"] > 0:
            accuracy = confidence_bins[bin_name]["correct"] / confidence_bins[bin_name]["total"]
            bin_center = (float(bin_name.split("-")[0]) + float(bin_name.split("-")[1])) / 2
            ece += abs(accuracy - bin_center) * confidence_bins[bin_name]["total"]
            total += confidence_bins[bin_name]["total"]
    
    if total > 0:
        ece /= total
    
    brier = brier_sum / brier_count if brier_count > 0 else 0
    
    return {
        "ece": ece,
        "brier_score": brier,
        "confidence_bins": confidence_bins
    }


def run_detailed_validation():
    """Run detailed validation for both versions."""
    print("=" * 80)
    print("NEXUS V0.3.1 - DETAILED VALIDATION")
    print("=" * 80)
    
    # Train models with seed 42
    print("\nTraining V0.3 model (seed 42)...")
    v03_bandit = train_single_model(V03Environment, NeuralContextualBandit, 42)
    
    print("Training V0.3.1 model (seed 42)...")
    v031_bandit = train_single_model(V031Environment, V031Bandit, 42)
    
    results = {
        "v03": {},
        "v031": {}
    }
    
    # Detailed evaluation
    print("\nDetailed evaluation (seed 100)...")
    results["v03"]["detailed"] = detailed_evaluation(v03_bandit, V03Environment, 100)
    results["v031"]["detailed"] = detailed_evaluation(v031_bandit, V031Environment, 100)
    
    # Noise robustness
    print("\nNoise robustness test...")
    results["v03"]["noise"] = noise_robustness_test(v03_bandit, V03Environment, 100)
    results["v031"]["noise"] = noise_robustness_test(v031_bandit, V031Environment, 100)
    
    # Ambiguous scenarios
    print("\nAmbiguous scenario test...")
    results["v03"]["ambiguous"] = ambiguous_scenario_test(v03_bandit, V03Environment, 100)
    results["v031"]["ambiguous"] = ambiguous_scenario_test(v031_bandit, V031Environment, 100)
    
    # Feature leakage
    print("\nFeature leakage test...")
    results["v03"]["leakage"] = feature_leakage_test(V03Environment, 42)
    results["v031"]["leakage"] = feature_leakage_test(V031Environment, 42)
    
    # Confidence calibration
    print("\nConfidence calibration test...")
    results["v03"]["calibration"] = confidence_calibration_test(v03_bandit, V03Environment, 44)
    results["v031"]["calibration"] = confidence_calibration_test(v031_bandit, V031Environment, 44)
    
    # Print summary
    print("\n" + "=" * 80)
    print("DETAILED VALIDATION SUMMARY")
    print("=" * 80)
    
    print("\nOverall Accuracy:")
    print(f"  V0.3: {results['v03']['detailed']['overall_accuracy']:.2%}")
    print(f"  V0.3.1: {results['v031']['detailed']['overall_accuracy']:.2%}")
    
    print("\nPer-Action Accuracy:")
    for action in ACTIONS:
        v03_acc = results['v03']['detailed']['per_action_accuracy'][action]
        v031_acc = results['v031']['detailed']['per_action_accuracy'][action]
        improvement = v031_acc - v03_acc
        print(f"  {action:<20} V0.3: {v03_acc:6.2%}  V0.3.1: {v031_acc:6.2%}  ({improvement:+.2%})")
    
    print("\nNoise Robustness:")
    for noise in [0.0, 0.10, 0.20]:
        v03_acc = results['v03']['noise'][noise]
        v031_acc = results['v031']['noise'][noise]
        print(f"  ±{noise:.2f}: V0.3: {v03_acc:.2%}  V0.3.1: {v031_acc:.2%}")
    
    print("\nAmbiguous Scenarios:")
    for scenario in results['v03']['ambiguous']:
        v03_rate = results['v03']['ambiguous'][scenario]
        v031_rate = results['v031']['ambiguous'][scenario]
        print(f"  {scenario:<30} V0.3: {v03_rate:.2%}  V0.3.1: {v031_rate:.2%}")
    
    print("\nFeature Leakage (high-accuracy rules):")
    print(f"  V0.3: {results['v03']['leakage']}")
    print(f"  V0.3.1: {results['v031']['leakage']}")
    
    print("\nConfidence Calibration:")
    print(f"  V0.3 ECE: {results['v03']['calibration']['ece']:.4f}")
    print(f"  V0.3.1 ECE: {results['v031']['calibration']['ece']:.4f}")
    
    # Save results
    with open("v031_detailed_validation.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print("\nDetailed validation results saved.")
    
    return results


if __name__ == "__main__":
    results = run_detailed_validation()
