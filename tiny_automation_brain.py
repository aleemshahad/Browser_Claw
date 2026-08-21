"""
NEXUS Tiny Automation Brain v0.1
---------------------------------
Scratch-built tiny neural network + Q-learning style training.

No LLM
No pretrained model
No API
No PyTorch required

Goal:
Learn which recovery action is best when browser automation fails.
"""

import random
import math
import json
from pathlib import Path


# ============================================================
# 1. ACTIONS
# ============================================================

ACTIONS = [
    "RETRY",
    "WAIT",
    "RELOAD",
    "SEARCH_TEXT",
    "SEARCH_ARIA",
    "SEARCH_CLASS",
    "SCROLL",
    "REFIND_ELEMENT",
    "ALTERNATIVE_SELECTOR",
    "STOP",
]

ACTION_COUNT = len(ACTIONS)

# ============================================================
# 2. SIMPLE MATH FUNCTIONS
# ============================================================

def relu(x):
    return max(0.0, x)


def relu_derivative(x):
    return 1.0 if x > 0 else 0.0


def softmax(values):
    maximum = max(values)
    exps = [math.exp(v - maximum) for v in values]

    total = sum(exps)

    return [x / total for x in exps]


def random_weight():
    return random.uniform(-0.5, 0.5)


# ============================================================
# 3. TINY NEURAL NETWORK
# ============================================================

class TinyNeuralNetwork:

    def __init__(self, input_size=10, hidden_size=16, output_size=10):

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Input -> Hidden
        self.w1 = [
            [random_weight() for _ in range(hidden_size)]
            for _ in range(input_size)
        ]

        self.b1 = [0.0 for _ in range(hidden_size)]

        # Hidden -> Output
        self.w2 = [
            [random_weight() for _ in range(output_size)]
            for _ in range(hidden_size)
        ]

        self.b2 = [0.0 for _ in range(output_size)]

    # --------------------------------------------------------
    # Forward pass
    # --------------------------------------------------------

    def forward(self, inputs):

        hidden_raw = []

        for j in range(self.hidden_size):

            value = self.b1[j]

            for i in range(self.input_size):
                value += inputs[i] * self.w1[i][j]

            hidden_raw.append(value)

        hidden = [relu(x) for x in hidden_raw]

        outputs = []

        for k in range(self.output_size):

            value = self.b2[k]

            for j in range(self.hidden_size):
                value += hidden[j] * self.w2[j][k]

            outputs.append(value)

        return hidden_raw, hidden, outputs

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    def predict(self, inputs):

        _, _, outputs = self.forward(inputs)

        return outputs

    # --------------------------------------------------------
    # Train using simple gradient update
    # --------------------------------------------------------

    def train(self, inputs, target, learning_rate=0.01):

        hidden_raw, hidden, outputs = self.forward(inputs)

        # Output error
        output_error = [
            outputs[i] - target[i]
            for i in range(self.output_size)
        ]

        # Save old weights for backprop
        old_w2 = [row[:] for row in self.w2]

        # Update output layer
        for j in range(self.hidden_size):

            for k in range(self.output_size):

                gradient = hidden[j] * output_error[k]

                self.w2[j][k] -= learning_rate * gradient

        for k in range(self.output_size):

            self.b2[k] -= learning_rate * output_error[k]

        # Hidden error
        hidden_error = [0.0] * self.hidden_size

        for j in range(self.hidden_size):

            error = 0.0

            for k in range(self.output_size):

                error += output_error[k] * old_w2[j][k]

            hidden_error[j] = (
                error * relu_derivative(hidden_raw[j])
            )

        # Update input layer
        for i in range(self.input_size):

            for j in range(self.hidden_size):

                gradient = inputs[i] * hidden_error[j]

                self.w1[i][j] -= learning_rate * gradient

        for j in range(self.hidden_size):

            self.b1[j] -= learning_rate * hidden_error[j]

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    def save(self, filename="tiny_brain.json"):

        data = {
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "output_size": self.output_size,
            "w1": self.w1,
            "b1": self.b1,
            "w2": self.w2,
            "b2": self.b2,
        }

        Path(filename).write_text(
            json.dumps(data),
            encoding="utf-8"
        )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    @classmethod
    def load(cls, filename="tiny_brain.json"):

        data = json.loads(
            Path(filename).read_text(
                encoding="utf-8"
            )
        )

        brain = cls(
            data["input_size"],
            data["hidden_size"],
            data["output_size"]
        )

        brain.w1 = data["w1"]
        brain.b1 = data["b1"]
        brain.w2 = data["w2"]
        brain.b2 = data["b2"]

        return brain


# ============================================================
# 4. AUTOMATION STATE
# ============================================================

def create_state(
    error_type,
    page_loaded,
    element_visible,
    element_count,
    text_similarity,
    aria_similarity,
    previous_action,
    previous_success,
    retry_count,
    page_changed,
):
    """
    Convert browser situation into normalized AI input.
    """

    error_map = {
        "none": 0.0,
        "not_found": 1.0,
        "timeout": 0.8,
        "stale": 0.7,
        "not_clickable": 0.6,
    }

    action_map = {
        "NONE": 0.0,
        "RETRY": 0.1,
        "WAIT": 0.2,
        "RELOAD": 0.3,
        "SEARCH_TEXT": 0.4,
        "SEARCH_ARIA": 0.5,
        "SEARCH_CLASS": 0.6,
        "SCROLL": 0.7,
        "REFIND_ELEMENT": 0.8,
        "ALTERNATIVE_SELECTOR": 0.9,
        "STOP": 1.0,
    }

    return [
        error_map.get(error_type, 0.0),

        float(page_loaded),

        float(element_visible),

        min(element_count / 20.0, 1.0),

        float(text_similarity),

        float(aria_similarity),

        action_map.get(previous_action, 0.0),

        float(previous_success),

        min(retry_count / 10.0, 1.0),

        float(page_changed),
    ]


# ============================================================
# 5. SIMULATED AUTOMATION ENVIRONMENT
# ============================================================

class AutomationEnvironment:

    def reset(self):

        scenarios = [

            # Element disappeared but text still exists
            {
                "error": "not_found",
                "page_loaded": 1.0,
                "visible": 1.0,
                "count": 5,
                "text": 0.95,
                "aria": 0.90,
                "page_changed": 0.0,
                "correct": "SEARCH_TEXT",
            },

            # ARIA is strongest
            {
                "error": "not_found",
                "page_loaded": 1.0,
                "visible": 1.0,
                "count": 8,
                "text": 0.70,
                "aria": 0.98,
                "page_changed": 0.0,
                "correct": "SEARCH_ARIA",
            },

            # Page still loading
            {
                "error": "timeout",
                "page_loaded": 0.3,
                "visible": 0.0,
                "count": 0,
                "text": 0.0,
                "aria": 0.0,
                "page_changed": 1.0,
                "correct": "WAIT",
            },

            # Stale element
            {
                "error": "stale",
                "page_loaded": 1.0,
                "visible": 1.0,
                "count": 10,
                "text": 0.8,
                "aria": 0.8,
                "page_changed": 0.5,
                "correct": "REFIND_ELEMENT",
            },

            # Element below viewport
            {
                "error": "not_clickable",
                "page_loaded": 1.0,
                "visible": 0.2,
                "count": 7,
                "text": 0.8,
                "aria": 0.8,
                "page_changed": 0.0,
                "correct": "SCROLL",
            },

            # Class is still useful
            {
                "error": "not_found",
                "page_loaded": 1.0,
                "visible": 1.0,
                "count": 4,
                "text": 0.4,
                "aria": 0.4,
                "page_changed": 0.0,
                "correct": "SEARCH_CLASS",
            },
        ]

        return random.choice(scenarios)


# ============================================================
# 6. REINFORCEMENT LEARNING AGENT
# ============================================================

class RLAgent:

    def __init__(self):

        self.brain = TinyNeuralNetwork(
            input_size=10,
            hidden_size=16,
            output_size=ACTION_COUNT,
        )

        self.learning_rate = 0.01

        # Exploration
        self.epsilon = 1.0

        # Minimum exploration
        self.epsilon_min = 0.05

        # Exploration decay
        self.epsilon_decay = 0.995

    # --------------------------------------------------------
    # Choose action
    # --------------------------------------------------------

    def choose_action(self, state):

        predictions = self.brain.predict(state)

        # Exploration
        if random.random() < self.epsilon:

            return random.randrange(ACTION_COUNT)

        # Exploitation
        return predictions.index(max(predictions))

    # --------------------------------------------------------
    # Learn
    # --------------------------------------------------------

    def learn(self, state, action, reward):

        prediction = self.brain.predict(state)

        target = prediction[:]

        # Reward-based update
        target[action] += reward

        self.brain.train(
            state,
            target,
            learning_rate=self.learning_rate
        )

        # Reduce exploration
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    def save(self):

        self.brain.save(
            "nexus_tiny_brain.json"
        )


# ============================================================
# 7. TRAINING
# ============================================================

def train(episodes=10000):

    env = AutomationEnvironment()
    agent = RLAgent()

    success = 0

    for episode in range(1, episodes + 1):

        scenario = env.reset()

        state = create_state(
            error_type=scenario["error"],
            page_loaded=scenario["page_loaded"],
            element_visible=scenario["visible"],
            element_count=scenario["count"],
            text_similarity=scenario["text"],
            aria_similarity=scenario["aria"],
            previous_action="NONE",
            previous_success=0.0,
            retry_count=0,
            page_changed=scenario["page_changed"],
        )

        action_index = agent.choose_action(state)

        action = ACTIONS[action_index]

        # Reward system
        if action == scenario["correct"]:

            reward = 10
            success += 1

        else:

            reward = -2

        agent.learn(
            state,
            action_index,
            reward
        )

        if episode % 1000 == 0:

            accuracy = success / episode * 100

            print(
                f"Episode: {episode:5d} | "
                f"Accuracy: {accuracy:6.2f}% | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

    agent.save()

    print("\nTraining complete.")
    print("Model saved as: nexus_tiny_brain.json")


# ============================================================
# 8. TEST THE BRAIN
# ============================================================

def test_brain():

    brain = TinyNeuralNetwork.load(
        "nexus_tiny_brain.json"
    )

    scenarios = [

        {
            "name": "Text Match",
            "state": create_state(
                "not_found",
                1.0,
                1.0,
                5,
                0.96,
                0.60,
                "NONE",
                0.0,
                0,
                0.0,
            )
        },

        {
            "name": "ARIA Match",
            "state": create_state(
                "not_found",
                1.0,
                1.0,
                5,
                0.55,
                0.98,
                "NONE",
                0.0,
                0,
                0.0,
            )
        },

        {
            "name": "Page Loading",
            "state": create_state(
                "timeout",
                0.25,
                0.0,
                0,
                0.0,
                0.0,
                "NONE",
                0.0,
                0,
                1.0,
            )
        },

    ]

    print("\n===== NEXUS TINY BRAIN =====\n")

    for scenario in scenarios:

        scores = brain.predict(
            scenario["state"]
        )

        probabilities = softmax(scores)

        best_index = probabilities.index(
            max(probabilities)
        )

        print(
            f"{scenario['name']:<20} "
            f"→ {ACTIONS[best_index]:<25} "
            f"confidence={probabilities[best_index]:.3f}"
        )


# ============================================================
# 9. MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("NEXUS Tiny AI Automation Brain")
    print("=" * 60)

    train(10000)

    test_brain()