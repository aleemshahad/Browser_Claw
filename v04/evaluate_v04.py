"""
Evaluate V0.4 agent per-scenario with detailed metrics.
"""

import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'v01'))

from environment_v04 import MultiStepEnvironmentV04, ACTION_NAMES, MAX_STEPS
from scenarios_v04 import get_scenario_list
from q_learning_v04 import QLearningAgentV04
from train_v04 import train_single_seed, random_baseline, greedy_baseline


def detailed_evaluation():
    seed = 42
    agent = QLearningAgentV04(n_bins=5, gamma=0.95,
                               epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.998,
                               learning_rate=0.2, seed=seed)
    env = MultiStepEnvironmentV04(seed=seed, noise_level=0.1)

    for ep in range(5000):
        state = env.reset()
        for step in range(MAX_STEPS):
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            if done:
                break

    print("Per-Scenario Evaluation (seed 42):")
    eval_env = MultiStepEnvironmentV04(seed=542, noise_level=0.1)
    for scenario in get_scenario_list():
        successes = 0
        steps_list = []
        for _ in range(30):
            state = eval_env.reset(scenario=scenario)
            for step in range(MAX_STEPS):
                action = agent.greedy_action(state)
                state, reward, done, info = env.step(action)
                if done:
                    break
            if info["result"] == "success":
                successes += 1
                steps_list.append(info["steps"])
        avg_steps = np.mean(steps_list) if steps_list else 0
        print(f"  {scenario:25s}: {successes}/30 = {successes/30:.2%}  avg_steps={avg_steps:.1f}")


if __name__ == "__main__":
    detailed_evaluation()