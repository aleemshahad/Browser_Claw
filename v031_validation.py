"""
NEXUS V0.3.1 - Controlled Validation Framework
==============================================

Comprehensive validation of balanced reward fix using multiple seeds.
"""

import random
import copy
import statistics
from typing import Dict, List, Tuple
import json

from nexus_brain_v03_baseline import NeuralContextualBandit, ACTIONS, FEATURE_NAMES as V03_FEATURE_NAMES
from environment_v03_baseline import RealisticEnvironment as V03Environment

from nexus_brain_v031 import NeuralContextualBandit as V031Bandit, ACTIONS as V031_ACTIONS
from environment_v031 import RealisticEnvironment as V031Environment


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_model(env_class, bandit_class, version_name, seed, episodes=10000):
    """Train a model with specified parameters."""
    random.seed(seed)
    env = env_class(seed=seed)
    bandit = bandit_class(input_size=8, hidden_size=24, output_size=5)
    
    total_reward = 0.0
    correct_actions = 0
    total_actions = 0
    
    for episode in range(1, episodes + 1):
        env_state = env.reset()
        state = env_state["state"]
        scenario = env_state["scenario"]
        
        action_idx = bandit.select_action(state, training=True)
        action = ACTIONS[action_idx]
        
        reward, done, info = env.step(action, scenario)
        
        bandit.update(state, action_idx, reward)
        
        total_reward += reward
        if action == scenario["scenario_type"]:
            correct_actions += 1
        total_actions += 1
    
    final_accuracy = correct_actions / total_actions if total_actions > 0 else 0
    
    return {
        "version": version_name,
        "seed": seed,
        "final_accuracy": final_accuracy,
        "total_reward": total_reward,
        "final_epsilon": bandit.epsilon
    }


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_model(env_class, bandit, seed, episodes=1000):
    """Evaluate a trained model."""
    random.seed(seed)
    env = env_class(seed=seed)
    
    correct_actions = 0
    total_actions = 0
    total_reward = 0.0
    confusion_matrix = {actual: {predicted: 0 for predicted in ACTIONS} for actual in ACTIONS}
    action_counts = {action: 0 for action in ACTIONS}
    
    for _ in range(episodes):
        env_state = env.reset()
        state = env_state["state"]
        scenario = env_state["scenario"]
        
        action_idx = bandit.select_action(state, training=False)
        action = ACTIONS[action_idx]
        
        reward, done, info = env.step(action, scenario)
        
        total_reward += reward
        confusion_matrix[scenario["scenario_type"]][action] += 1
        action_counts[action] += 1
        
        if action == scenario["scenario_type"]:
            correct_actions += 1
        total_actions += 1
    
    accuracy = correct_actions / total_actions if total_actions > 0 else 0
    avg_reward = total_reward / episodes
    
    # Per-action accuracy
    per_action_accuracy = {}
    for action in ACTIONS:
        if sum(confusion_matrix[action].values()) > 0:
            per_action_accuracy[action] = confusion_matrix[action][action] / sum(confusion_matrix[action].values())
        else:
            per_action_accuracy[action] = 0.0
    
    return {
        "test_accuracy": accuracy,
        "test_reward": avg_reward,
        "per_action_accuracy": per_action_accuracy,
        "confusion_matrix": confusion_matrix,
        "action_distribution": action_counts
    }


# ============================================================
# NOISE ROBUSTNESS TEST
# ============================================================

def test_noise_robustness(env_class, bandit, seed=100, episodes=1000):
    """Test model robustness to noisy inputs."""
    noise_levels = [0.0, 0.05, 0.10, 0.15, 0.20]
    results = {}
    
    for noise in noise_levels:
        random.seed(seed)
        env = env_class(seed=seed)
        
        correct = 0
        total_reward = 0.0
        
        for _ in range(episodes):
            env_state = env.reset()
            state = env_state["state"]
            scenario = env_state["scenario"]
            
            # Add noise
            noisy_state = [
                max(0.0, min(1.0, val + random.uniform(-noise, noise)))
                for val in state
            ]
            
            action_idx = bandit.select_action(noisy_state, training=False)
            action = ACTIONS[action_idx]
            
            reward, done, info = env.step(action, scenario)
            
            if action == scenario["scenario_type"]:
                correct += 1
            total_reward += reward
        
        results[noise] = {
            "accuracy": correct / episodes,
            "avg_reward": total_reward / episodes
        }
    
    return results


# ============================================================
# AMBIGUOUS SCENARIO TEST
# ============================================================

def test_ambiguous_scenarios(env_class, bandit, seed=100, episodes=200):
    """Test performance on ambiguous scenarios."""
    random.seed(seed)
    env = env_class(seed=seed)
    
    reasonable = 0
    total_reward = 0.0
    scenario_counts = {action: 0 for action in ACTIONS}
    scenario_reasonable = {action: 0 for action in ACTIONS}
    
    for _ in range(episodes):
        scenario = env._create_ambiguous_scenario()
        state = env._scenario_to_state(scenario)
        
        action_idx = bandit.select_action(state, training=False)
        action = ACTIONS[action_idx]
        
        reward, done, info = env.step(action, scenario)
        
        scenario_type = scenario["scenario_type"]
        clearly_wrong = env._get_clearly_wrong_actions(scenario_type)
        is_reasonable = action not in clearly_wrong
        
        if is_reasonable:
            reasonable += 1
            scenario_reasonable[scenario_type] += 1
        
        total_reward += reward
        scenario_counts[scenario_type] += 1
    
    overall_reasonable = reasonable / episodes if episodes > 0 else 0
    
    per_scenario = {}
    for action in ACTIONS:
        if scenario_counts[action] > 0:
            per_scenario[action] = scenario_reasonable[action] / scenario_counts[action]
        else:
            per_scenario[action] = 0.0
    
    return {
        "overall_reasonable": overall_reasonable,
        "avg_reward": total_reward / episodes,
        "per_scenario": per_scenario,
        "scenario_counts": scenario_counts
    }


# ============================================================
# FEATURE LEAKAGE TEST
# ============================================================

def test_feature_leakage(env_class, seed=42):
    """Test for feature leakage using simple threshold rules."""
    from feature_analysis import test_simple_threshold_rules, compute_feature_statistics, compute_overlap_statistics
    
    random.seed(seed)
    env = env_class(seed=seed)
    
    samples_by_action = {action: [] for action in ACTIONS}
    
    for _ in range(5000):
        scenario = env._create_scenario()
        action = scenario["scenario_type"]
        samples_by_action[action].append(scenario)
    
    stats = compute_feature_statistics(samples_by_action)
    overlap_report = compute_overlap_statistics(stats)
    
    # Count significant overlaps
    significant_overlaps = [o for o in overlap_report if o["overlap_ratio"] > 0.3]
    
    # Test single-feature rules
    single_results, _ = test_simple_threshold_rules(samples_by_action)
    high_accuracy_rules = [r for r in single_results if r["accuracy"] > 0.95]
    
    return {
        "significant_overlaps": len(significant_overlaps),
        "high_accuracy_rules": len(high_accuracy_rules)
    }


# ============================================================
# CONFIDENCE CALIBRATION TEST
# ============================================================

def test_confidence_calibration(bandit, env_class, seed=44, episodes=1000):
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
    
    brier_score_sum = 0.0
    brier_count = 0
    
    for _ in range(episodes):
        env_state = env.reset()
        state = env_state["state"]
        scenario = env_state["scenario"]
        
        probs = bandit.get_action_probabilities(state)
        action_idx = probs.index(max(probs))
        action = ACTIONS[action_idx]
        confidence = probs[action_idx]
        
        reward, done, info = env.step(action, scenario)
        
        is_correct = (action == scenario["scenario_type"])
        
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
        brier_score_sum += sum((p - c) ** 2 for p, c in zip(probs, correct_vector))
        brier_count += 1
    
    # Compute ECE
    ece = 0.0
    total_samples = 0
    
    for bin_name in ["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]:
        stats = confidence_bins[bin_name]
        if stats["total"] > 0:
            accuracy = stats["correct"] / stats["total"]
            bin_center = (float(bin_name.split("-")[0]) + float(bin_name.split("-")[1])) / 2
            bin_weight = stats["total"]
            ece += abs(accuracy - bin_center) * bin_weight
            total_samples += bin_weight
    
    if total_samples > 0:
        ece /= total_samples
    
    brier_score = brier_score_sum / brier_count if brier_count > 0 else 0
    
    return {
        "ece": ece,
        "brier_score": brier_score,
        "confidence_bins": confidence_bins
    }


# ============================================================
# MULTI-SEED VALIDATION
# ============================================================

def run_multi_seed_validation():
    """Run comprehensive multi-seed validation."""
    print("=" * 80)
    print("NEXUS V0.3.1 - CONTROLLED VALIDATION")
    print("=" * 80)
    
    training_seeds = [42, 43, 44, 45, 46]
    evaluation_seeds = [100, 101, 102, 103, 104]
    
    results = {
        "v03": {},
        "v031": {}
    }
    
    # Train and evaluate V0.3 baseline
    print("\n" + "=" * 80)
    print("TRAINING V0.3 BASELINE (MULTIPLE SEEDS)")
    print("=" * 80)
    
    for seed in training_seeds:
        print(f"\nSeed {seed}:")
        train_result = train_model(V03Environment, NeuralContextualBandit, "v03", seed)
        results["v03"][f"train_{seed}"] = train_result
        print(f"  Train Accuracy: {train_result['final_accuracy']:.2%}")
        print(f"  Train Reward: {train_result['total_reward']:+.2f}")
    
    # Train and evaluate V0.3.1
    print("\n" + "=" * 80)
    print("TRAINING V0.3.1 (MULTIPLE SEEDS)")
    print("=" * 80)
    
    for seed in training_seeds:
        print(f"\nSeed {seed}:")
        train_result = train_model(V031Environment, V031Bandit, "v031", seed)
        results["v031"][f"train_{seed}"] = train_result
        print(f"  Train Accuracy: {train_result['final_accuracy']:.2%}")
        print(f"  Train Reward: {train_result['total_reward']:+.2f}")
    
    # Evaluate all models on held-out seeds
    print("\n" + "=" * 80)
    print("HELD-OUT EVALUATION")
    print("=" * 80)
    
    for seed in evaluation_seeds:
        print(f"\nEvaluation Seed {seed}:")
        
        # Evaluate V0.3 (use seed 42 model)
        random.seed(42)
        v03_env = V03Environment(seed=42)
        v03_bandit = NeuralContextualBandit(input_size=8, hidden_size=24, output_size=5)
        # Train V0.3 model
        for episode in range(10000):
            env_state = v03_env.reset()
            state = env_state["state"]
            scenario = env_state["scenario"]
            action_idx = v03_bandit.select_action(state, training=True)
            action = ACTIONS[action_idx]
            reward, done, info = v03_env.step(action, scenario)
            v03_bandit.update(state, action_idx, reward)
        
        v03_eval = evaluate_model(V03Environment, v03_bandit, seed)
        results["v03"][f"eval_{seed}"] = v03_eval
        print(f"  V0.3 Accuracy: {v03_eval['test_accuracy']:.2%}")
        
        # Evaluate V0.3.1 (use seed 42 model)
        random.seed(42)
        v031_env = V031Environment(seed=42)
        v031_bandit = V031Bandit(input_size=8, hidden_size=24, output_size=5)
        # Train V0.3.1 model
        for episode in range(10000):
            env_state = v031_env.reset()
            state = env_state["state"]
            scenario = env_state["scenario"]
            action_idx = v031_bandit.select_action(state, training=True)
            action = ACTIONS[action_idx]
            reward, done, info = v031_env.step(action, scenario)
            v031_bandit.update(state, action_idx, reward)
        
        v031_eval = evaluate_model(V031Environment, v031_bandit, seed)
        results["v031"][f"eval_{seed}"] = v031_eval
        print(f"  V0.3.1 Accuracy: {v031_eval['test_accuracy']:.2%}")
    
    # Save results
    with open("v031_validation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "=" * 80)
    print("VALIDATION RESULTS SAVED")
    print("=" * 80)
    
    return results


if __name__ == "__main__":
    results = run_multi_seed_validation()
