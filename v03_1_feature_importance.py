"""
NEXUS V0.3.1 - Feature Importance Analysis
==========================================

Analyze which features are most important for each action.
"""

import random
import copy
from typing import Dict, List, Tuple
import numpy as np

from nexus_brain_v03_baseline import NeuralContextualBandit, ACTIONS, FEATURE_NAMES
from environment_v03_baseline import RealisticEnvironment


def feature_importance_sensitivity(bandit, env, episodes=500, seed=42):
    """
    Analyze feature importance by measuring accuracy change when each feature is perturbed.
    """
    print("=" * 80)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("=" * 80)
    print(f"Episodes: {episodes}")
    print(f"Random seed: {seed}")
    print()
    
    random.seed(seed)
    
    # Baseline accuracy
    baseline_correct = 0
    baseline_total = 0
    
    for _ in range(episodes):
        env_state = env.reset()
        state = env_state["state"]
        scenario = env_state["scenario"]
        
        action_idx = bandit.select_action(state, training=False)
        action = ACTIONS[action_idx]
        
        if action == scenario["scenario_type"]:
            baseline_correct += 1
        baseline_total += 1
    
    baseline_accuracy = baseline_correct / baseline_total
    print(f"Baseline accuracy: {baseline_accuracy:.2%}")
    print()
    
    # Perturb each feature and measure impact
    feature_impacts = {}
    
    for feature_idx, feature_name in enumerate(FEATURE_NAMES):
        correct = 0
        total = 0
        
        for _ in range(episodes):
            env_state = env.reset()
            state = env_state["state"]
            scenario = env_state["scenario"]
            
            # Perturb this feature (add noise)
            perturbed_state = state.copy()
            perturbed_state[feature_idx] = max(0.0, min(1.0, state[feature_idx] + random.uniform(-0.2, 0.2)))
            
            action_idx = bandit.select_action(perturbed_state, training=False)
            action = ACTIONS[action_idx]
            
            if action == scenario["scenario_type"]:
                correct += 1
            total += 1
        
        perturbed_accuracy = correct / total
        impact = baseline_accuracy - perturbed_accuracy
        feature_impacts[feature_name] = impact
        
        print(f"{feature_name:<20} Impact: {impact:+.4f} ({perturbed_accuracy:.2%} -> {baseline_accuracy:.2%})")
    
    # Sort by impact
    sorted_features = sorted(feature_impacts.items(), key=lambda x: abs(x[1]), reverse=True)
    
    print()
    print("Feature Importance Ranking (by absolute impact):")
    for i, (feature_name, impact) in enumerate(sorted_features, 1):
        print(f"  {i}. {feature_name:<20} |{abs(impact):.4f}|")
    
    return feature_impacts


def per_action_feature_importance(bandit, env, episodes=500, seed=42):
    """
    Analyze feature importance for each action separately.
    """
    print("\n" + "=" * 80)
    print("PER-ACTION FEATURE IMPORTANCE")
    print("=" * 80)
    print(f"Episodes: {episodes}")
    print(f"Random seed: {seed}")
    print()
    
    random.seed(seed)
    
    # For each action, measure feature importance
    for target_action in ACTIONS:
        print(f"\n{target_action}:")
        
        # Collect samples for this action
        states = []
        for _ in range(episodes * 2):
            env_state = env.reset()
            state = env_state["state"]
            scenario = env_state["scenario"]
            
            if scenario["scenario_type"] == target_action:
                states.append(state)
            
            if len(states) >= episodes:
                break
        
        if len(states) < 10:
            print(f"  Insufficient samples ({len(states)})")
            continue
        
        # Baseline: how often model predicts this action correctly
        baseline_correct = 0
        for state in states:
            action_idx = bandit.select_action(state, training=False)
            action = ACTIONS[action_idx]
            if action == target_action:
                baseline_correct += 1
        
        baseline_accuracy = baseline_correct / len(states)
        
        # Perturb each feature
        feature_impacts = {}
        for feature_idx, feature_name in enumerate(FEATURE_NAMES):
            correct = 0
            for state in states:
                perturbed_state = state.copy()
                perturbed_state[feature_idx] = max(0.0, min(1.0, state[feature_idx] + random.uniform(-0.2, 0.2)))
                
                action_idx = bandit.select_action(perturbed_state, training=False)
                action = ACTIONS[action_idx]
                if action == target_action:
                    correct += 1
            
            perturbed_accuracy = correct / len(states)
            impact = baseline_accuracy - perturbed_accuracy
            feature_impacts[feature_name] = impact
        
        # Sort by impact
        sorted_features = sorted(feature_impacts.items(), key=lambda x: abs(x[1]), reverse=True)
        
        print(f"  Baseline accuracy: {baseline_accuracy:.2%}")
        print(f"  Top features:")
        for i, (feature_name, impact) in enumerate(sorted_features[:3], 1):
            print(f"    {i}. {feature_name:<20} Impact: {impact:+.4f}")
    
    return {}


if __name__ == "__main__":
    # Load baseline model
    print("Loading baseline V0.3 model...")
    bandit = NeuralContextualBandit.load("nexus_brain_v03.json")
    env = RealisticEnvironment(seed=42)
    
    # Run feature importance analysis
    feature_impacts = feature_importance_sensitivity(bandit, env, episodes=500, seed=42)
    per_action_importance = per_action_feature_importance(bandit, env, episodes=200, seed=42)
