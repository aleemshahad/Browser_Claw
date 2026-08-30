"""
NEXUS V0.3 — Evaluation Script

Evaluates trained RL brain and compares against random policy.
"""

import sys
import os
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'v01'))

from environment_v03 import RLEnvironmentV03
from brain_v03 import RLBrainV03
from environment_v01 import ACTION_NAMES, NUM_ACTIONS


def evaluate_trained(brain, eval_env, n_eval=500):
    """Evaluate trained brain accuracy."""
    eval_episodes = eval_env.generate_episode_batch(n_eval)
    correct = 0
    for state, correct_action, name in eval_episodes:
        pred = brain.predict(state)
        if pred == correct_action:
            correct += 1
    return correct / n_eval


def main():
    from train_v03 import train_rl
    results = train_rl(seed=42, episodes=1000)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
