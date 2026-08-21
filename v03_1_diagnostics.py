"""
NEXUS V0.3.1 - Diagnostic Framework
===================================

Diagnostic experiments to investigate V0.3 weaknesses:
- SEARCH_ARIA accuracy: 47.8%
- REFIND_ELEMENT accuracy: 2.7%
- PAGE_LOADED_STALE_CONFLICT reasonable-action rate: 14.8%
- ECE: 0.3944
- Noise ±0.10 accuracy: 67.7%
"""

import random
import copy
from typing import Dict, List, Tuple
from collections import defaultdict
import json

from nexus_brain_v03_baseline import NeuralContextualBandit, ACTIONS, FEATURE_NAMES
from environment_v03_baseline import RealisticEnvironment


class Diagnostics:
    """Diagnostic analysis framework."""
    
    def __init__(self, bandit, env):
        self.bandit = bandit
        self.env = env
    
    def analyze_reward_distribution(self, episodes=1000, seed=42):
        """Analyze reward distribution by action."""
        print("\n" + "=" * 80)
        print("DIAGNOSTIC 1: Reward Distribution by Action")
        print("=" * 80)
        
        random.seed(seed)
        rewards_by_action = defaultdict(list)
        action_counts = defaultdict(int)
        
        for _ in range(episodes):
            env_state = self.env.reset()
            state = env_state["state"]
            scenario = env_state["scenario"]
            
            action_idx = self.bandit.select_action(state, training=False)
            action = ACTIONS[action_idx]
            
            reward, done, info = self.env.step(action, scenario)
            
            rewards_by_action[action].append(reward)
            action_counts[action] += 1
        
        print("\nReward Statistics by Action:")
        for action in ACTIONS:
            if rewards_by_action[action]:
                rewards = rewards_by_action[action]
                avg = sum(rewards) / len(rewards)
                pos = sum(1 for r in rewards if r > 0)
                neg = sum(1 for r in rewards if r < 0)
                zero = sum(1 for r in rewards if r == 0)
                
                print(f"  {action:<20}")
                print(f"    Count: {action_counts[action]}")
                print(f"    Avg Reward: {avg:+.4f}")
                print(f"    Positive: {pos} ({pos/len(rewards):.1%})")
                print(f"    Negative: {neg} ({neg/len(rewards):.1%})")
                print(f"    Zero: {zero} ({zero/len(rewards):.1%})")
        
        return {
            "rewards_by_action": dict(rewards_by_action),
            "action_counts": dict(action_counts)
        }
    
    def analyze_action_selection_frequency(self, episodes=1000, seed=42):
        """Analyze how frequently each action is selected."""
        print("\n" + "=" * 80)
        print("DIAGNOSTIC 2: Action Selection Frequency")
        print("=" * 80)
        
        random.seed(seed)
        action_counts = defaultdict(int)
        scenario_counts = defaultdict(int)
        action_by_scenario = defaultdict(lambda: defaultdict(int))
        
        for _ in range(episodes):
            env_state = self.env.reset()
            state = env_state["state"]
            scenario = env_state["scenario"]
            
            action_idx = self.bandit.select_action(state, training=False)
            action = ACTIONS[action_idx]
            
            scenario_type = scenario["scenario_type"]
            
            action_counts[action] += 1
            scenario_counts[scenario_type] += 1
            action_by_scenario[scenario_type][action] += 1
        
        print("\nOverall Action Selection:")
        total = sum(action_counts.values())
        for action in ACTIONS:
            count = action_counts[action]
            pct = count / total if total > 0 else 0
            print(f"  {action:<20} {count:4d} ({pct:.1%})")
        
        print("\nScenario Distribution:")
        total_scenarios = sum(scenario_counts.values())
        for scenario in ACTIONS:
            count = scenario_counts[scenario]
            pct = count / total_scenarios if total_scenarios > 0 else 0
            print(f"  {scenario:<20} {count:4d} ({pct:.1%})")
        
        print("\nAction Selection by Scenario:")
        for scenario in ACTIONS:
            print(f"\n  {scenario}:")
            scenario_total = scenario_counts[scenario]
            for action in ACTIONS:
                count = action_by_scenario[scenario][action]
                pct = count / scenario_total if scenario_total > 0 else 0
                print(f"    {action:<20} {count:4d} ({pct:.1%})")
        
        return {
            "action_counts": dict(action_counts),
            "scenario_counts": dict(scenario_counts),
            "action_by_scenario": {k: dict(v) for k, v in action_by_scenario.items()}
        }
    
    def analyze_state_distribution_by_action(self, episodes=1000, seed=42):
        """Analyze average state features for each action."""
        print("\n" + "=" * 80)
        print("DIAGNOSTIC 3: State Distribution by Action")
        print("=" * 80)
        
        random.seed(seed)
        state_sums = {action: [0.0] * 8 for action in ACTIONS}
        state_counts = {action: 0 for action in ACTIONS}
        
        for _ in range(episodes):
            env_state = self.env.reset()
            state = env_state["state"]
            scenario = env_state["scenario"]
            
            action_idx = self.bandit.select_action(state, training=False)
            action = ACTIONS[action_idx]
            
            for i, val in enumerate(state):
                state_sums[action][i] += val
            state_counts[action] += 1
        
        print("\nAverage State Features by Selected Action:")
        for action in ACTIONS:
            if state_counts[action] > 0:
                avg_state = [s / state_counts[action] for s in state_sums[action]]
                print(f"\n  {action} (n={state_counts[action]}):")
                for i, (name, val) in enumerate(zip(FEATURE_NAMES, avg_state)):
                    print(f"    {name:<20} {val:.3f}")
        
        return {
            "state_sums": state_sums,
            "state_counts": state_counts
        }
    
    def analyze_predicted_scores(self, episodes=1000, seed=42):
        """Analyze average predicted score for each action."""
        print("\n" + "=" * 80)
        print("DIAGNOSTIC 4: Average Predicted Score by Action")
        print("=" * 80)
        
        random.seed(seed)
        score_sums = {action: 0.0 for action in ACTIONS}
        score_counts = {action: 0 for action in ACTIONS}
        
        for _ in range(episodes):
            env_state = self.env.reset()
            state = env_state["state"]
            
            scores = self.bandit.network.predict(state)
            
            for action_idx, score in enumerate(scores):
                action = ACTIONS[action_idx]
                score_sums[action] += score
                score_counts[action] += 1
        
        print("\nAverage Predicted Scores:")
        for action in ACTIONS:
            if score_counts[action] > 0:
                avg_score = score_sums[action] / score_counts[action]
                print(f"  {action:<20} {avg_score:+.4f}")
        
        return {
            "score_sums": score_sums,
            "score_counts": score_counts
        }
    
    def analyze_failure_transitions(self, episodes=1000, seed=42):
        """Analyze which actions lead to failures."""
        print("\n" + "=" * 80)
        print("DIAGNOSTIC 5: Failure Transitions")
        print("=" * 80)
        
        random.seed(seed)
        failures = defaultdict(int)
        total_by_scenario = defaultdict(int)
        
        for _ in range(episodes):
            env_state = self.env.reset()
            state = env_state["state"]
            scenario = env_state["scenario"]
            
            action_idx = self.bandit.select_action(state, training=False)
            action = ACTIONS[action_idx]
            
            reward, done, info = self.env.step(action, scenario)
            
            scenario_type = scenario["scenario_type"]
            total_by_scenario[scenario_type] += 1
            
            if action != scenario_type:
                failures[(scenario_type, action)] += 1
        
        print("\nFailure Transitions (Scenario -> Wrong Action):")
        for (scenario, action), count in sorted(failures.items(), key=lambda x: -x[1]):
            total = total_by_scenario[scenario]
            pct = count / total if total > 0 else 0
            print(f"  {scenario:<20} -> {action:<20} {count:4d}/{total} ({pct:.1%})")
        
        return {
            "failures": dict(failures),
            "total_by_scenario": dict(total_by_scenario)
        }
    
    def run_all_diagnostics(self, episodes=1000, seed=42):
        """Run all diagnostic analyses."""
        print("=" * 80)
        print("NEXUS V0.3 BASELINE DIAGNOSTICS")
        print("=" * 80)
        print(f"Episodes: {episodes}")
        print(f"Random seed: {seed}")
        
        results = {}
        
        results["reward_distribution"] = self.analyze_reward_distribution(episodes, seed)
        results["action_frequency"] = self.analyze_action_selection_frequency(episodes, seed)
        results["state_distribution"] = self.analyze_state_distribution_by_action(episodes, seed)
        results["predicted_scores"] = self.analyze_predicted_scores(episodes, seed)
        results["failure_transitions"] = self.analyze_failure_transitions(episodes, seed)
        
        return results


def run_baseline_diagnostics():
    """Run diagnostics on the baseline V0.3 model."""
    # Load baseline model
    print("Loading baseline V0.3 model...")
    bandit = NeuralContextualBandit.load("nexus_brain_v03.json")
    env = RealisticEnvironment(seed=42)
    
    # Run diagnostics
    diagnostics = Diagnostics(bandit, env)
    results = diagnostics.run_all_diagnostics(episodes=1000, seed=42)
    
    # Save results (convert tuple keys to strings for JSON)
    def convert_keys(obj):
        if isinstance(obj, dict):
            return {str(k): convert_keys(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_keys(item) for item in obj]
        else:
            return obj
    
    json_results = convert_keys(results)
    
    with open("v03_1_baseline_diagnostics.json", "w") as f:
        json.dump(json_results, f, indent=2)
    
    print("\n" + "=" * 80)
    print("Diagnostics saved to: v03_1_baseline_diagnostics.json")
    print("=" * 80)
    
    return results


if __name__ == "__main__":
    results = run_baseline_diagnostics()
