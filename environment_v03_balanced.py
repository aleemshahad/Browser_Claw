"""
NEXUS V0.3.1 - Environment with Balanced Rewards
================================================

Experiment D: Baseline with balanced reward structure.

The baseline reward structure may be causing action imbalance.
This version uses balanced rewards to encourage all actions.
"""

import random
from typing import Dict, List, Tuple, Optional
from environment_v03_baseline import RealisticEnvironment, ACTIONS, FEATURE_NAMES


class BalancedRewardEnvironment(RealisticEnvironment):
    """
    Environment with balanced reward structure.
    
    Changes from baseline:
    - All correct actions get +1.0 (instead of variable)
    - All wrong actions get -0.5 (instead of variable/zero)
    - No zero-reward neutral actions
    - This provides stronger, more balanced learning signal
    """
    
    def _compute_reward(self, action: str, scenario: Dict) -> float:
        """
        Compute balanced reward.
        
        Balanced structure:
        +1.0: Action matches scenario type
        -0.5: Action does not match scenario type
        
        No zero rewards - all actions provide clear feedback.
        """
        scenario_type = scenario.get("scenario_type", "unknown")
        
        if action == scenario_type:
            return 1.0
        else:
            return -0.5


def test_balanced_reward():
    """Test the balanced reward environment."""
    from nexus_brain_v03_baseline import NeuralContextualBandit, train_bandit, evaluate_bandit
    
    print("=" * 80)
    print("EXPERIMENT D: BALANCED REWARD")
    print("=" * 80)
    
    # Train with balanced reward environment
    print("\nTraining with balanced reward environment...")
    random.seed(42)
    env = BalancedRewardEnvironment(seed=42)
    
    # We need to modify the training to use the new environment
    # For now, let's just test the reward structure
    
    print("\nTesting reward distribution...")
    rewards = []
    correct_count = 0
    total_count = 0
    
    for _ in range(1000):
        env_state = env.reset()
        scenario = env_state["scenario"]
        
        # Test correct action
        reward, _, _ = env.step(scenario["scenario_type"], scenario)
        rewards.append(reward)
        correct_count += 1
        total_count += 1
        
        # Test wrong action
        wrong_action = random.choice([a for a in ACTIONS if a != scenario["scenario_type"]])
        reward, _, _ = env.step(wrong_action, scenario)
        rewards.append(reward)
        total_count += 1
    
    print(f"Correct actions: {correct_count}/{total_count}")
    print(f"Average reward for correct: {sum(r for i, r in enumerate(rewards) if i % 2 == 0) / correct_count:.2f}")
    print(f"Average reward for wrong: {sum(r for i, r in enumerate(rewards) if i % 2 == 1) / (total_count - correct_count):.2f}")
    
    return BalancedRewardEnvironment


if __name__ == "__main__":
    test_balanced_reward()
