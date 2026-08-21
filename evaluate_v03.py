"""
NEXUS Tiny AI Automation Brain V0.3 - Evaluation and Confidence Calibration
==============================================================================

Phase E: Implement confidence calibration and comprehensive evaluation.

This script provides:
- Confidence calibration analysis
- Expected Calibration Error (ECE)
- Accuracy by confidence buckets
- Comparison with random policy
- Noisy input robustness testing
- Ambiguous scenario evaluation
"""

import random
import math
from typing import Dict, List, Tuple
from collections import defaultdict

from nexus_brain_v03 import NeuralContextualBandit, ACTIONS
from environment_v03 import RealisticEnvironment


def compute_confidence_calibration(bandit, episodes=1000, seed=44):
    """
    Compute confidence calibration metrics.
    
    Returns:
        - ECE (Expected Calibration Error)
        - Accuracy by confidence bucket
        - Brier score
    """
    print("=" * 80)
    print("CONFIDENCE CALIBRATION ANALYSIS")
    print("=" * 80)
    print(f"Episodes: {episodes}")
    print(f"Random seed: {seed}")
    print()
    
    random.seed(seed)
    env = RealisticEnvironment(seed=seed)
    
    # Confidence buckets
    confidence_bins = {
        "0.0-0.2": {"correct": 0, "total": 0},
        "0.2-0.4": {"correct": 0, "total": 0},
        "0.4-0.6": {"correct": 0, "total": 0},
        "0.6-0.8": {"correct": 0, "total": 0},
        "0.8-1.0": {"correct": 0, "total": 0},
    }
    
    # For Brier score calculation
    brier_score_sum = 0.0
    brier_count = 0
    
    for _ in range(episodes):
        # Reset environment
        env_state = env.reset()
        state = env_state["state"]
        scenario = env_state["scenario"]
        
        # Get action probabilities
        probs = bandit.get_action_probabilities(state)
        
        # Select action (greedy)
        action_idx = probs.index(max(probs))
        action = ACTIONS[action_idx]
        confidence = probs[action_idx]
        
        # Execute action
        reward, done, info = env.step(action, scenario)
        
        # Determine if correct
        is_correct = (action == scenario["scenario_type"])
        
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
        if is_correct:
            confidence_bins[bin_name]["correct"] += 1
        
        # Brier score: sum((prob - correct)^2) for all actions
        correct_vector = [1.0 if a == scenario["scenario_type"] else 0.0 for a in ACTIONS]
        brier_score_sum += sum((p - c) ** 2 for p, c in zip(probs, correct_vector))
        brier_count += 1
    
    # Compute calibration metrics
    print("Confidence Calibration Results:")
    print("(Does predicted confidence match actual accuracy?)")
    print("-" * 80)
    
    ece = 0.0
    total_samples = 0
    
    for bin_name in ["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]:
        stats = confidence_bins[bin_name]
        if stats["total"] > 0:
            accuracy = stats["correct"] / stats["total"]
            bin_center = (float(bin_name.split("-")[0]) + float(bin_name.split("-")[1])) / 2
            bin_weight = stats["total"]
            
            print(f"{bin_name:<10} Predicted: {bin_center:.2f}  Actual: {accuracy:.3f}  ({stats['correct']}/{stats['total']})")
            
            ece += abs(accuracy - bin_center) * bin_weight
            total_samples += bin_weight
    
    if total_samples > 0:
        ece /= total_samples
    
    brier_score = brier_score_sum / brier_count if brier_count > 0 else 0
    
    print()
    print(f"Expected Calibration Error (ECE): {ece:.4f}")
    print(f"(Lower is better, 0 = perfectly calibrated)")
    print()
    print(f"Brier Score: {brier_score:.4f}")
    print(f"(Lower is better, 0 = perfect predictions)")
    
    # Calibration assessment
    if ece < 0.1:
        calibration_quality = "GOOD"
    elif ece < 0.2:
        calibration_quality = "MODERATE"
    else:
        calibration_quality = "POOR"
    
    print()
    print(f"Calibration Quality: {calibration_quality}")
    
    return {
        "ece": ece,
        "brier_score": brier_score,
        "confidence_bins": confidence_bins,
        "calibration_quality": calibration_quality,
    }


def compare_with_random_policy(bandit, episodes=1000, seed=45):
    """
    Compare trained policy with random policy.
    
    This verifies that the agent is actually learning.
    """
    print()
    print("=" * 80)
    print("COMPARISON WITH RANDOM POLICY")
    print("=" * 80)
    print(f"Episodes: {episodes}")
    print(f"Random seed: {seed}")
    print()
    
    # Evaluate trained policy
    random.seed(seed)
    env = RealisticEnvironment(seed=seed)
    
    trained_correct = 0
    trained_total_reward = 0.0
    
    for _ in range(episodes):
        env_state = env.reset()
        state = env_state["state"]
        scenario = env_state["scenario"]
        
        action_idx = bandit.select_action(state, training=False)
        action = ACTIONS[action_idx]
        
        reward, done, info = env.step(action, scenario)
        
        if action == scenario["scenario_type"]:
            trained_correct += 1
        trained_total_reward += reward
    
    trained_accuracy = trained_correct / episodes
    trained_avg_reward = trained_total_reward / episodes
    
    # Evaluate random policy
    random.seed(seed)
    env = RealisticEnvironment(seed=seed)
    
    random_correct = 0
    random_total_reward = 0.0
    
    for _ in range(episodes):
        env_state = env.reset()
        scenario = env_state["scenario"]
        
        # Random action
        action = random.choice(ACTIONS)
        
        reward, done, info = env.step(action, scenario)
        
        if action == scenario["scenario_type"]:
            random_correct += 1
        random_total_reward += reward
    
    random_accuracy = random_correct / episodes
    random_avg_reward = random_total_reward / episodes
    
    # Results
    print("Trained Policy:")
    print(f"  Accuracy: {trained_accuracy:.2%}")
    print(f"  Average Reward: {trained_avg_reward:+.4f}")
    print()
    print("Random Policy:")
    print(f"  Accuracy: {random_accuracy:.2%}")
    print(f"  Average Reward: {random_avg_reward:+.4f}")
    print()
    
    # Improvement
    accuracy_improvement = trained_accuracy - random_accuracy
    reward_improvement = trained_avg_reward - random_avg_reward
    
    print("Improvement:")
    print(f"  Accuracy: {accuracy_improvement:+.2%}")
    print(f"  Reward: {reward_improvement:+.4f}")
    
    if accuracy_improvement > 0.1:
        print()
        print("CONCLUSION: Trained policy significantly outperforms random.")
    elif accuracy_improvement > 0.05:
        print()
        print("CONCLUSION: Trained policy moderately outperforms random.")
    else:
        print()
        print("CONCLUSION: Trained policy does not significantly outperform random.")
    
    return {
        "trained_accuracy": trained_accuracy,
        "trained_reward": trained_avg_reward,
        "random_accuracy": random_accuracy,
        "random_reward": random_avg_reward,
        "accuracy_improvement": accuracy_improvement,
        "reward_improvement": reward_improvement,
    }


def test_noisy_robustness(bandit, episodes=1000, seed=46):
    """
    Test model robustness to noisy inputs.
    """
    print()
    print("=" * 80)
    print("NOISY INPUT ROBUSTNESS TEST")
    print("=" * 80)
    print(f"Episodes: {episodes}")
    print(f"Random seed: {seed}")
    print()
    
    noise_levels = [0.0, 0.05, 0.10, 0.15, 0.20]
    
    results = {}
    
    for noise_level in noise_levels:
        random.seed(seed)
        env = RealisticEnvironment(seed=seed)
        
        correct = 0
        total_reward = 0.0
        
        for _ in range(episodes):
            env_state = env.reset()
            state = env_state["state"]
            scenario = env_state["scenario"]
            
            # Add noise
            noisy_state = [
                max(0.0, min(1.0, val + random.uniform(-noise_level, noise_level)))
                for val in state
            ]
            
            action_idx = bandit.select_action(noisy_state, training=False)
            action = ACTIONS[action_idx]
            
            reward, done, info = env.step(action, scenario)
            
            if action == scenario["scenario_type"]:
                correct += 1
            total_reward += reward
        
        accuracy = correct / episodes
        avg_reward = total_reward / episodes
        
        results[noise_level] = {
            "accuracy": accuracy,
            "avg_reward": avg_reward
        }
        
        print(f"Noise +/-{noise_level:.2f}: Accuracy {accuracy:.2%}  Reward {avg_reward:+.4f}")
    
    # Check if robust (maintains > 65% accuracy with 0.1 noise)
    robust_threshold = 0.65
    is_robust = results[0.10]["accuracy"] >= robust_threshold
    
    print()
    if is_robust:
        print(f"ROBUST: Maintains >{robust_threshold:.0%} accuracy with +/-0.10 noise")
    else:
        print(f"NOT ROBUST: Fails to maintain >{robust_threshold:.0%} accuracy with +/-0.10 noise")
    
    return results


def test_ambiguous_scenarios(bandit, episodes=200, seed=47):
    """
    Test performance on ambiguous scenarios.
    """
    print()
    print("=" * 80)
    print("AMBIGUOUS SCENARIO EVALUATION")
    print("=" * 80)
    print(f"Episodes: {episodes}")
    print(f"Random seed: {seed}")
    print()
    
    random.seed(seed)
    env = RealisticEnvironment(seed=seed)
    
    correct = 0
    total_reward = 0.0
    scenario_counts = defaultdict(int)
    scenario_correct = defaultdict(int)
    
    for _ in range(episodes):
        # Create ambiguous scenario
        scenario = env._create_ambiguous_scenario()
        state = env._scenario_to_state(scenario)
        
        # Select action
        action_idx = bandit.select_action(state, training=False)
        action = ACTIONS[action_idx]
        
        # Execute action
        reward, done, info = env.step(action, scenario)
        
        # For ambiguous scenarios, we use a lenient correctness measure
        # Check if action is in the set of reasonable actions
        scenario_type = scenario["scenario_type"]
        reasonable_actions = env._get_clearly_wrong_actions(scenario_type)
        is_reasonable = action not in reasonable_actions
        
        if is_reasonable:
            correct += 1
        
        total_reward += reward
        
        scenario_counts[scenario_type] += 1
        if is_reasonable:
            scenario_correct[scenario_type] += 1
    
    accuracy = correct / episodes
    avg_reward = total_reward / episodes
    
    print(f"Overall Reasonable Action Rate: {accuracy:.2%}")
    print(f"Average Reward: {avg_reward:+.4f}")
    print()
    print("Performance by Ambiguous Scenario Type:")
    
    for scenario_type in scenario_counts:
        if scenario_counts[scenario_type] > 0:
            type_accuracy = scenario_correct[scenario_type] / scenario_counts[scenario_type]
            print(f"  {scenario_type:<30} {type_accuracy:.2%} ({scenario_correct[scenario_type]}/{scenario_counts[scenario_type]})")
    
    return {
        "accuracy": accuracy,
        "avg_reward": avg_reward,
        "scenario_counts": dict(scenario_counts),
        "scenario_correct": dict(scenario_correct),
    }


def run_comprehensive_evaluation(bandit, seed=42):
    """
    Run comprehensive evaluation suite.
    """
    print("=" * 80)
    print("COMPREHENSIVE V0.3 EVALUATION")
    print("=" * 80)
    print(f"Random seed: {seed}")
    print()
    
    # Run all evaluations
    calibration = compute_confidence_calibration(bandit, episodes=1000, seed=seed)
    comparison = compare_with_random_policy(bandit, episodes=1000, seed=seed+1)
    robustness = test_noisy_robustness(bandit, episodes=1000, seed=seed+2)
    ambiguous = test_ambiguous_scenarios(bandit, episodes=200, seed=seed+3)
    
    # Summary
    print()
    print("=" * 80)
    print("EVALUATION SUMMARY")
    print("=" * 80)
    print()
    print("Key Metrics:")
    print(f"  Calibration Quality: {calibration['calibration_quality']}")
    print(f"  ECE: {calibration['ece']:.4f}")
    print(f"  Brier Score: {calibration['brier_score']:.4f}")
    print(f"  Accuracy Improvement vs Random: {comparison['accuracy_improvement']:+.2%}")
    print(f"  Robust to +/-0.10 Noise: {robustness[0.10]['accuracy']:.2%}")
    print(f"  Ambiguous Scenario Performance: {ambiguous['accuracy']:.2%}")
    
    return {
        "calibration": calibration,
        "comparison": comparison,
        "robustness": robustness,
        "ambiguous": ambiguous,
    }


if __name__ == "__main__":
    # Load trained bandit
    from nexus_brain_v03 import NeuralContextualBandit
    
    print("Loading trained bandit...")
    bandit = NeuralContextualBandit.load("nexus_brain_v03.json")
    
    # Run comprehensive evaluation
    results = run_comprehensive_evaluation(bandit, seed=42)
