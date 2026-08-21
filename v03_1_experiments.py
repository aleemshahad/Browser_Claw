"""
NEXUS V0.3.1 - Experiment Framework
===================================

Run controlled ablation experiments to improve weak actions.

Experiments:
- Baseline: Original V0.3
- A: Add previous_action to state
- B: Add previous_action_result to state  
- C: Add both previous_action and previous_action_result
- D: Baseline with balanced reward
- E: Balanced reward + previous action context
"""

import random
import copy
from typing import Dict, List, Tuple
import json

from nexus_brain_v03_baseline import NeuralContextualBandit, ACTIONS, FEATURE_NAMES
from environment_v03_baseline import RealisticEnvironment


# ============================================================
# EXPERIMENT ENVIRONMENTS
# ============================================================

class ExperimentA_Environment(RealisticEnvironment):
    """Add previous_action to state (9 features instead of 8)."""
    
    def __init__(self, seed=None):
        super().__init__(seed)
        self.previous_action = None
    
    def reset(self):
        """Reset with previous action tracking."""
        result = super().reset()
        self.previous_action = None
        # Add previous_action to state (one-hot encoded)
        state = result["state"].copy()
        state.extend([0.0] * len(ACTIONS))  # One-hot for previous action
        result["state"] = state
        return result
    
    def step(self, action, scenario):
        """Track previous action."""
        result = super().step(action, scenario)
        # Update previous_action for next step
        prev_one_hot = [0.0] * len(ACTIONS)
        prev_one_hot[ACTIONS.index(action)] = 1.0
        self.previous_action = prev_one_hot
        return result


class ExperimentB_Environment(RealisticEnvironment):
    """Add previous_action_result to state (9 features instead of 8)."""
    
    def __init__(self, seed=None):
        super().__init__(seed)
        self.previous_result = 0.0
    
    def reset(self):
        """Reset with previous result tracking."""
        result = super().reset()
        self.previous_result = 0.0
        state = result["state"].copy()
        state.append(self.previous_result)  # Previous reward
        result["state"] = state
        return result
    
    def step(self, action, scenario):
        """Track previous result."""
        reward, done, info = super().step(action, scenario)
        self.previous_result = reward
        return reward, done, info


class ExperimentC_Environment(RealisticEnvironment):
    """Add both previous_action and previous_action_result (10 features)."""
    
    def __init__(self, seed=None):
        super().__init__(seed)
        self.previous_action = None
        self.previous_result = 0.0
    
    def reset(self):
        """Reset with both previous action and result."""
        result = super().reset()
        self.previous_action = None
        self.previous_result = 0.0
        state = result["state"].copy()
        state.extend([0.0] * len(ACTIONS))  # One-hot for previous action
        state.append(self.previous_result)  # Previous reward
        result["state"] = state
        return result
    
    def step(self, action, scenario):
        """Track both previous action and result."""
        reward, done, info = super().step(action, scenario)
        prev_one_hot = [0.0] * len(ACTIONS)
        prev_one_hot[ACTIONS.index(action)] = 1.0
        self.previous_action = prev_one_hot
        self.previous_result = reward
        return reward, done, info


class ExperimentD_Environment(RealisticEnvironment):
    """Balanced reward structure."""
    
    def _compute_reward(self, action: str, scenario: Dict) -> float:
        """Balanced reward: +1.0 for correct, -0.5 for wrong."""
        scenario_type = scenario.get("scenario_type", "unknown")
        if action == scenario_type:
            return 1.0
        else:
            return -0.5


class ExperimentE_Environment(ExperimentC_Environment):
    """Balanced reward + previous action context."""
    
    def _compute_reward(self, action: str, scenario: Dict) -> float:
        """Balanced reward: +1.0 for correct, -0.5 for wrong."""
        scenario_type = scenario.get("scenario_type", "unknown")
        if action == scenario_type:
            return 1.0
        else:
            return -0.5


# ============================================================
# EXPERIMENT BANDIT (handles variable state size)
# ============================================================

class ExperimentBandit(NeuralContextualBandit):
    """Bandit that handles variable state sizes."""
    
    def __init__(self, input_size=8, hidden_size=24, output_size=5, **kwargs):
        super().__init__(input_size, hidden_size, output_size, **kwargs)


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_experiment(env_class, input_size, experiment_name, episodes=10000, seed=42):
    """Train a model for a specific experiment."""
    print("\n" + "=" * 80)
    print(f"TRAINING: {experiment_name}")
    print("=" * 80)
    print(f"Input size: {input_size}")
    print(f"Episodes: {episodes}")
    print(f"Seed: {seed}")
    
    random.seed(seed)
    env = env_class(seed=seed)
    bandit = ExperimentBandit(input_size=input_size, hidden_size=24, output_size=5)
    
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
        
        if episode % 2000 == 0:
            accuracy = correct_actions / total_actions if total_actions > 0 else 0
            avg_reward = total_reward / episode
            print(f"Episode {episode:6d} | Accuracy: {accuracy:.2%} | Avg Reward: {avg_reward:+.4f} | Epsilon: {bandit.epsilon:.4f}")
    
    final_accuracy = correct_actions / total_actions if total_actions > 0 else 0
    print(f"\nFinal Accuracy: {final_accuracy:.2%}")
    print(f"Total Reward: {total_reward:+.2f}")
    
    # Save model
    filename = f"nexus_brain_{experiment_name.lower().replace(' ', '_')}.json"
    bandit.save(filename)
    print(f"Model saved: {filename}")
    
    return bandit, {
        "experiment": experiment_name,
        "input_size": input_size,
        "final_accuracy": final_accuracy,
        "total_reward": total_reward,
        "final_epsilon": bandit.epsilon
    }


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_experiment(bandit, env_class, experiment_name, episodes=1000, seed=99):
    """Evaluate a trained model."""
    print("\n" + "=" * 80)
    print(f"EVALUATING: {experiment_name}")
    print("=" * 80)
    
    random.seed(seed)
    env = env_class(seed=seed)
    
    correct_actions = 0
    total_actions = 0
    total_reward = 0.0
    confusion_matrix = {actual: {predicted: 0 for predicted in ACTIONS} for actual in ACTIONS}
    
    for _ in range(episodes):
        env_state = env.reset()
        state = env_state["state"]
        scenario = env_state["scenario"]
        
        action_idx = bandit.select_action(state, training=False)
        action = ACTIONS[action_idx]
        
        reward, done, info = env.step(action, scenario)
        
        total_reward += reward
        confusion_matrix[scenario["scenario_type"]][action] += 1
        
        if action == scenario["scenario_type"]:
            correct_actions += 1
        total_actions += 1
    
    accuracy = correct_actions / total_actions if total_actions > 0 else 0
    avg_reward = total_reward / episodes
    
    print(f"Test Accuracy: {accuracy:.2%}")
    print(f"Average Reward: {avg_reward:+.4f}")
    
    # Per-action accuracy
    print("\nPer-Action Accuracy:")
    for action in ACTIONS:
        if sum(confusion_matrix[action].values()) > 0:
            action_acc = confusion_matrix[action][action] / sum(confusion_matrix[action].values())
            print(f"  {action:<20} {action_acc:.2%}")
    
    return {
        "test_accuracy": accuracy,
        "test_reward": avg_reward,
        "confusion_matrix": confusion_matrix
    }


# ============================================================
# RUN ALL EXPERIMENTS
# ============================================================

def run_all_experiments():
    """Run all experiments and compare results."""
    print("=" * 80)
    print("NEXUS V0.3.1 - EXPERIMENT SUITE")
    print("=" * 80)
    
    experiments = [
        ("Baseline", RealisticEnvironment, 8),
        ("Experiment A", ExperimentA_Environment, 9),
        ("Experiment B", ExperimentB_Environment, 9),
        ("Experiment C", ExperimentC_Environment, 10),
        ("Experiment D", ExperimentD_Environment, 8),
        ("Experiment E", ExperimentE_Environment, 10),
    ]
    
    results = {}
    
    for exp_name, env_class, input_size in experiments:
        try:
            # Train
            bandit, train_metrics = train_experiment(env_class, input_size, exp_name, episodes=10000, seed=42)
            
            # Evaluate
            eval_metrics = evaluate_experiment(bandit, env_class, exp_name, episodes=1000, seed=99)
            
            # Combine results
            results[exp_name] = {**train_metrics, **eval_metrics}
            
        except Exception as e:
            print(f"ERROR in {exp_name}: {e}")
            results[exp_name] = {"error": str(e)}
    
    # Save results
    with open("v03_1_experiment_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "=" * 80)
    print("EXPERIMENT RESULTS SAVED")
    print("=" * 80)
    
    return results


if __name__ == "__main__":
    results = run_all_experiments()
