"""
NEXUS Tiny AI Automation Brain V0.3 - Neural Contextual Bandit
================================================================

Phase D: Implement V0.3 as an interactive environment using the simplest
valid reinforcement learning algorithm.

Algorithm Choice: Neural Contextual Bandit
- Continuous state space (8 features)
- Discrete action space (5 actions)
- Single-step decisions (no sequential state transitions)
- Learns from rewards, not supervised labels
- Simpler than full policy gradient
- Maintains scratch-built philosophy
"""

import random
import math
from typing import Dict, List, Tuple, Optional
import json
from pathlib import Path

# Import environment
from environment_v03 import RealisticEnvironment, ACTIONS, FEATURE_NAMES


# ============================================================
# ACTIVATION FUNCTIONS (from V0.2, with gradient fix)
# ============================================================

def relu(x):
    """Return the ReLU activation value."""
    return max(0.0, x)


def relu_derivative(x):
    """Return the derivative of ReLU."""
    return 1.0 if x > 0.0 else 0.0


def softmax(values):
    """Convert raw action scores into probabilities."""
    max_value = max(values)
    exp_values = [math.exp(value - max_value) for value in values]
    total = sum(exp_values)
    return [value / total for value in exp_values]


# ============================================================
# NEURAL NETWORK (from V0.2, with gradient fix)
# ============================================================

class TinyNeuralNetwork:
    """
    A simple fully connected neural network.
    
    Architecture: Input (8) → Hidden (24) → Output (5)
    Uses ReLU activation and MSE loss with proper gradient computation.
    """
    
    def __init__(self, input_size=8, hidden_size=24, output_size=5):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Xavier-style initialization
        limit1 = math.sqrt(6 / (input_size + hidden_size))
        limit2 = math.sqrt(6 / (hidden_size + output_size))
        
        # Input -> Hidden weights
        self.w1 = [
            [random.uniform(-limit1, limit1) for _ in range(hidden_size)]
            for _ in range(input_size)
        ]
        
        # Hidden layer biases
        self.b1 = [0.0 for _ in range(hidden_size)]
        
        # Hidden -> Output weights
        self.w2 = [
            [random.uniform(-limit2, limit2) for _ in range(output_size)]
            for _ in range(hidden_size)
        ]
        
        # Output layer biases
        self.b2 = [0.0 for _ in range(output_size)]
    
    def forward(self, inputs):
        """Run one forward pass through the network."""
        # Calculate hidden layer before activation
        hidden_raw = []
        for hidden_index in range(self.hidden_size):
            value = self.b1[hidden_index]
            for input_index in range(self.input_size):
                value += inputs[input_index] * self.w1[input_index][hidden_index]
            hidden_raw.append(value)
        
        # Apply ReLU activation
        hidden = [relu(value) for value in hidden_raw]
        
        # Calculate output action scores
        outputs = []
        for output_index in range(self.output_size):
            value = self.b2[output_index]
            for hidden_index in range(self.hidden_size):
                value += hidden[hidden_index] * self.w2[hidden_index][output_index]
            outputs.append(value)
        
        return hidden_raw, hidden, outputs
    
    def predict(self, inputs):
        """Return the raw score for every action."""
        _, _, outputs = self.forward(inputs)
        return outputs
    
    def train(self, inputs, target, learning_rate=0.01):
        """
        Train the network using Mean Squared Error and manual backpropagation.
        
        FIXED: Proper MSE gradient with 2/n factor.
        """
        hidden_raw, hidden, outputs = self.forward(inputs)
        
        # Calculate output error with FIXED MSE gradient
        # MSE gradient: dLoss/dOutput = (2/n) * (output - target)
        output_error = [
            (2.0 / self.output_size) * (outputs[index] - target[index])
            for index in range(self.output_size)
        ]
        
        # Save current output weights before updating them
        old_w2 = [row[:] for row in self.w2]
        
        # Update Hidden -> Output weights
        for hidden_index in range(self.hidden_size):
            for output_index in range(self.output_size):
                gradient = hidden[hidden_index] * output_error[output_index]
                self.w2[hidden_index][output_index] -= learning_rate * gradient
        
        # Update output biases
        for output_index in range(self.output_size):
            self.b2[output_index] -= learning_rate * output_error[output_index]
        
        # Calculate hidden layer error
        hidden_error = [0.0] * self.hidden_size
        for hidden_index in range(self.hidden_size):
            error = 0.0
            for output_index in range(self.output_size):
                error += output_error[output_index] * old_w2[hidden_index][output_index]
            hidden_error[hidden_index] = error * relu_derivative(hidden_raw[hidden_index])
        
        # Update Input -> Hidden weights
        for input_index in range(self.input_size):
            for hidden_index in range(self.hidden_size):
                gradient = inputs[input_index] * hidden_error[hidden_index]
                self.w1[input_index][hidden_index] -= learning_rate * gradient
        
        # Update hidden biases
        for hidden_index in range(self.hidden_size):
            self.b1[hidden_index] -= learning_rate * hidden_error[hidden_index]
    
    def save(self, filename="nexus_brain_v03.json"):
        """Save the trained neural network."""
        data = {
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "output_size": self.output_size,
            "actions": ACTIONS,
            "w1": self.w1,
            "b1": self.b1,
            "w2": self.w2,
            "b2": self.b2,
        }
        Path(filename).write_text(json.dumps(data), encoding="utf-8")
    
    @classmethod
    def load(cls, filename="nexus_brain_v03.json"):
        """Load a previously trained neural network."""
        data = json.loads(Path(filename).read_text(encoding="utf-8"))
        network = cls(
            input_size=data["input_size"],
            hidden_size=data["hidden_size"],
            output_size=data["output_size"],
        )
        network.w1 = data["w1"]
        network.b1 = data["b1"]
        network.w2 = data["w2"]
        network.b2 = data["b2"]
        return network


# ============================================================
# NEURAL CONTEXTUAL BANDIT
# ============================================================

class NeuralContextualBandit:
    """
    Neural network-based contextual bandit for action selection.
    
    This is the simplest valid RL algorithm for this problem:
    - Continuous state space (8 features)
    - Discrete action space (5 actions)
    - Single-step decisions (state → action → reward)
    - Learns from reward feedback, not supervised labels
    
    Algorithm:
    1. Observe state
    2. Select action using ε-greedy policy
    3. Receive reward from environment
    4. Update network using reward-based target
    5. Decay exploration rate
    """
    
    def __init__(
        self,
        input_size=8,
        hidden_size=24,
        output_size=5,
        learning_rate=0.01,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.05
    ):
        self.network = TinyNeuralNetwork(input_size, hidden_size, output_size)
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.actions = ACTIONS
    
    def select_action(self, state, training=True):
        """
        Select action using ε-greedy policy.
        
        During training: explore with probability ε
        During evaluation: always exploit (greedy)
        """
        if training and random.random() < self.epsilon:
            # Explore: random action
            return random.randint(0, len(self.actions) - 1)
        
        # Exploit: select action with highest score
        scores = self.network.predict(state)
        return scores.index(max(scores))
    
    def update(self, state, action, reward):
        """
        Update network using reward feedback.
        
        This is a simplified policy gradient approach:
        - If reward is positive, increase probability of taken action
        - If reward is negative, decrease probability of taken action
        - If reward is neutral, make minimal adjustment
        
        Target vector:
        - Taken action: reward value
        - Other actions: 0.0 (baseline)
        """
        # Create target vector based on reward
        target = [0.0] * len(self.actions)
        target[action] = reward
        
        # Train network with this target
        self.network.train(state, target, self.learning_rate)
        
        # Decay exploration rate
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def get_action_probabilities(self, state):
        """
        Get action probabilities using softmax.
        
        Returns uncalibrated action probabilities (not true confidence).
        """
        scores = self.network.predict(state)
        return softmax(scores)
    
    def save(self, filename="nexus_brain_v03.json"):
        """Save the bandit (network + hyperparameters)."""
        self.network.save(filename)
        # Save hyperparameters separately
        hyperparams = {
            "learning_rate": self.learning_rate,
            "epsilon": self.epsilon,
            "epsilon_decay": self.epsilon_decay,
            "epsilon_min": self.epsilon_min,
        }
        Path("nexus_brain_v03_hyperparams.json").write_text(
            json.dumps(hyperparams), encoding="utf-8"
        )
    
    @classmethod
    def load(cls, filename="nexus_brain_v03.json"):
        """Load a previously trained bandit."""
        network = TinyNeuralNetwork.load(filename)
        bandit = cls()
        bandit.network = network
        
        # Load hyperparameters if available
        try:
            hyperparams = json.loads(
                Path("nexus_brain_v03_hyperparams.json").read_text(encoding="utf-8")
            )
            bandit.learning_rate = hyperparams["learning_rate"]
            bandit.epsilon = hyperparams["epsilon"]
            bandit.epsilon_decay = hyperparams["epsilon_decay"]
            bandit.epsilon_min = hyperparams["epsilon_min"]
        except:
            pass  # Use defaults if file doesn't exist
        
        return bandit


# ============================================================
# TRAINING LOOP
# ============================================================

def train_bandit(
    episodes=10000,
    report_every=1000,
    seed=42,
    learning_rate=0.01,
    hidden_size=24
):
    """
    Train the neural contextual bandit using reward feedback.
    
    Training loop:
    1. Environment.reset() → state
    2. Bandit.select_action(state) → action
    3. Environment.step(action) → reward
    4. Bandit.update(state, action, reward)
    5. Repeat
    """
    print("=" * 80)
    print("TRAINING NEURAL CONTEXTUAL BANDIT - V0.3")
    print("=" * 80)
    print(f"Episodes: {episodes}")
    print(f"Learning rate: {learning_rate}")
    print(f"Hidden size: {hidden_size}")
    print(f"Random seed: {seed}")
    print()
    
    # Set random seed for reproducibility
    random.seed(seed)
    
    # Initialize bandit and environment
    bandit = NeuralContextualBandit(
        learning_rate=learning_rate,
        hidden_size=hidden_size
    )
    env = RealisticEnvironment(seed=seed)
    
    # Training metrics
    total_reward = 0.0
    recent_rewards = []
    correct_actions = 0
    total_actions = 0
    
    for episode in range(1, episodes + 1):
        # Reset environment
        env_state = env.reset()
        state = env_state["state"]
        scenario = env_state["scenario"]
        
        # Select action (with exploration)
        action_idx = bandit.select_action(state, training=True)
        action = ACTIONS[action_idx]
        
        # Execute action and get reward
        reward, done, info = env.step(action, scenario)
        
        # Update bandit
        bandit.update(state, action_idx, reward)
        
        # Track metrics
        total_reward += reward
        recent_rewards.append(reward)
        if len(recent_rewards) > 1000:
            recent_rewards.pop(0)
        
        # Track accuracy (action matches scenario type)
        if action == scenario["scenario_type"]:
            correct_actions += 1
        total_actions += 1
        
        # Report progress
        if episode % report_every == 0:
            avg_reward = sum(recent_rewards) / len(recent_rewards)
            accuracy = correct_actions / total_actions if total_actions > 0 else 0
            print(
                f"Episode {episode:6d} | "
                f"Avg Reward: {avg_reward:+.4f} | "
                f"Accuracy: {accuracy:.2%} | "
                f"Epsilon: {bandit.epsilon:.4f}"
            )
    
    # Final report
    final_accuracy = correct_actions / total_actions if total_actions > 0 else 0
    print()
    print("=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"Total episodes: {episodes}")
    print(f"Final accuracy: {final_accuracy:.2%}")
    print(f"Total reward: {total_reward:+.2f}")
    print(f"Final epsilon: {bandit.epsilon:.4f}")
    
    # Save model
    bandit.save()
    print("Model saved as: nexus_brain_v03.json")
    
    return bandit


# ============================================================
# EVALUATION
# ============================================================

def evaluate_bandit(bandit, episodes=1000, seed=43):
    """
    Evaluate the trained bandit on held-out test data.
    
    Returns comprehensive metrics including accuracy, reward distribution,
    and action probabilities.
    """
    print("=" * 80)
    print("EVALUATING TRAINED BANDIT")
    print("=" * 80)
    print(f"Episodes: {episodes}")
    print(f"Random seed: {seed}")
    print()
    
    random.seed(seed)
    env = RealisticEnvironment(seed=seed)
    
    # Metrics
    correct_actions = 0
    total_actions = 0
    total_reward = 0.0
    rewards_by_action = {action: [] for action in ACTIONS}
    confusion_matrix = {actual: {predicted: 0 for predicted in ACTIONS} for actual in ACTIONS}
    
    for _ in range(episodes):
        # Reset environment
        env_state = env.reset()
        state = env_state["state"]
        scenario = env_state["scenario"]
        
        # Select action (no exploration during evaluation)
        action_idx = bandit.select_action(state, training=False)
        action = ACTIONS[action_idx]
        
        # Execute action and get reward
        reward, done, info = env.step(action, scenario)
        
        # Track metrics
        total_reward += reward
        rewards_by_action[action].append(reward)
        
        # Track accuracy
        correct_action = scenario["scenario_type"]
        confusion_matrix[correct_action][action] += 1
        if action == correct_action:
            correct_actions += 1
        total_actions += 1
    
    # Compute metrics
    accuracy = correct_actions / total_actions if total_actions > 0 else 0
    avg_reward = total_reward / episodes
    
    # Per-action metrics
    print(f"Overall Accuracy: {accuracy:.2%}")
    print(f"Average Reward: {avg_reward:+.4f}")
    print()
    
    print("Rewards by Action:")
    for action in ACTIONS:
        if rewards_by_action[action]:
            action_avg = sum(rewards_by_action[action]) / len(rewards_by_action[action])
            print(f"  {action:<20} Avg Reward: {action_avg:+.4f} Count: {len(rewards_by_action[action])}")
    
    print()
    print("Confusion Matrix (Actual -> Predicted):")
    print("-" * 80)
    # Header
    print(f"{'':<20}", end="")
    for action in ACTIONS:
        print(f"{action[:10]:>10}", end="")
    print()
    
    # Rows
    for actual in ACTIONS:
        print(f"{actual:<20}", end="")
        for predicted in ACTIONS:
            print(f"{confusion_matrix[actual][predicted]:>10}", end="")
        print()
    
    return {
        "accuracy": accuracy,
        "avg_reward": avg_reward,
        "rewards_by_action": rewards_by_action,
        "confusion_matrix": confusion_matrix,
    }


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    # Train the bandit
    trained_bandit = train_bandit(
        episodes=10000,
        report_every=1000,
        seed=42,
        learning_rate=0.01,
        hidden_size=24
    )
    
    # Evaluate on held-out test data
    print()
    metrics = evaluate_bandit(trained_bandit, episodes=1000, seed=43)
