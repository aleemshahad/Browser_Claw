"""
NEXUS Tiny AI Automation Brain V0.2
===================================

A small AI decision model built from scratch.

No pretrained model.
No API.
No PyTorch.
No TensorFlow.

The goal is to teach the AI which recovery action to choose
when browser automation encounters different types of problems.

Actions:
1. WAIT
2. SEARCH_TEXT
3. SEARCH_ARIA
4. SCROLL
5. REFIND_ELEMENT
"""

import random
import math
import json
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_SIZE = 8
HIDDEN_SIZE = 24
OUTPUT_SIZE = 5

LEARNING_RATE = 0.01
MODEL_FILE = "nexus_tiny_brain_v02.json"

ACTIONS = [
    "WAIT",
    "SEARCH_TEXT",
    "SEARCH_ARIA",
    "SCROLL",
    "REFIND_ELEMENT",
]


# ============================================================
# ACTIVATION FUNCTIONS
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

    exp_values = [
        math.exp(value - max_value)
        for value in values
    ]

    total = sum(exp_values)

    return [
        value / total
        for value in exp_values
    ]


# ============================================================
# TINY NEURAL NETWORK
# ============================================================

class TinyNeuralNetwork:
    """
    A simple fully connected neural network.

    Architecture:

    Input Layer
        ->
    Hidden Layer
        ->
    Output Layer

    The output contains one score for each possible action.
    """

    def __init__(
        self,
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        output_size=OUTPUT_SIZE
    ):

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Xavier-style small random initialization
        limit1 = math.sqrt(6 / (input_size + hidden_size))
        limit2 = math.sqrt(6 / (hidden_size + output_size))

        # Input -> Hidden weights
        self.w1 = [
            [
                random.uniform(-limit1, limit1)
                for _ in range(hidden_size)
            ]
            for _ in range(input_size)
        ]

        # Hidden layer biases
        self.b1 = [
            0.0
            for _ in range(hidden_size)
        ]

        # Hidden -> Output weights
        self.w2 = [
            [
                random.uniform(-limit2, limit2)
                for _ in range(output_size)
            ]
            for _ in range(hidden_size)
        ]

        # Output layer biases
        self.b2 = [
            0.0
            for _ in range(output_size)
        ]

    def forward(self, inputs):
        """
        Run one forward pass through the network.
        """

        # Calculate hidden layer before activation
        hidden_raw = []

        for hidden_index in range(self.hidden_size):

            value = self.b1[hidden_index]

            for input_index in range(self.input_size):

                value += (
                    inputs[input_index]
                    * self.w1[input_index][hidden_index]
                )

            hidden_raw.append(value)

        # Apply ReLU activation
        hidden = [
            relu(value)
            for value in hidden_raw
        ]

        # Calculate output action scores
        outputs = []

        for output_index in range(self.output_size):

            value = self.b2[output_index]

            for hidden_index in range(self.hidden_size):

                value += (
                    hidden[hidden_index]
                    * self.w2[hidden_index][output_index]
                )

            outputs.append(value)

        return hidden_raw, hidden, outputs

    def predict(self, inputs):
        """
        Return the raw score for every action.
        """

        _, _, outputs = self.forward(inputs)

        return outputs

    def train(self, inputs, target):
        """
        Train the network using Mean Squared Error
        and manual backpropagation.
        """

        hidden_raw, hidden, outputs = self.forward(inputs)

        # ----------------------------------------------------
        # Calculate output error
        # ----------------------------------------------------
        
        # MSE gradient: dLoss/dOutput = (2/n) * (output - target)
        # where n is the number of outputs
        output_error = [
            (2.0 / self.output_size) * (outputs[index] - target[index])
            for index in range(self.output_size)
        ]

        # Save current output weights before updating them
        old_w2 = [
            row[:]
            for row in self.w2
        ]

        # ----------------------------------------------------
        # Update Hidden -> Output weights
        # ----------------------------------------------------

        for hidden_index in range(self.hidden_size):

            for output_index in range(self.output_size):

                gradient = (
                    hidden[hidden_index]
                    * output_error[output_index]
                )

                self.w2[hidden_index][output_index] -= (
                    LEARNING_RATE * gradient
                )

        # Update output biases
        for output_index in range(self.output_size):

            self.b2[output_index] -= (
                LEARNING_RATE
                * output_error[output_index]
            )

        # ----------------------------------------------------
        # Calculate hidden layer error
        # ----------------------------------------------------

        hidden_error = [
            0.0
            for _ in range(self.hidden_size)
        ]

        for hidden_index in range(self.hidden_size):

            error = 0.0

            for output_index in range(self.output_size):

                error += (
                    output_error[output_index]
                    * old_w2[hidden_index][output_index]
                )

            hidden_error[hidden_index] = (
                error
                * relu_derivative(
                    hidden_raw[hidden_index]
                )
            )

        # ----------------------------------------------------
        # Update Input -> Hidden weights
        # ----------------------------------------------------

        for input_index in range(self.input_size):

            for hidden_index in range(self.hidden_size):

                gradient = (
                    inputs[input_index]
                    * hidden_error[hidden_index]
                )

                self.w1[input_index][hidden_index] -= (
                    LEARNING_RATE * gradient
                )

        # Update hidden biases
        for hidden_index in range(self.hidden_size):

            self.b1[hidden_index] -= (
                LEARNING_RATE
                * hidden_error[hidden_index]
            )

    def save(self, filename=MODEL_FILE):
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

        Path(filename).write_text(
            json.dumps(data),
            encoding="utf-8"
        )

    @classmethod
    def load(cls, filename=MODEL_FILE):
        """Load a previously trained neural network."""

        data = json.loads(
            Path(filename).read_text(
                encoding="utf-8"
            )
        )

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
# AUTOMATION ENVIRONMENT
# ============================================================

class AutomationEnvironment:
    """
    Creates randomized automation failure scenarios.

    Each scenario contains browser-like information
    and one correct recovery action.
    """

    def create_scenario(self):

        scenario_type = random.choice(ACTIONS)

        # ----------------------------------------------------
        # Scenario: WAIT
        # The page is still loading or the content is delayed.
        # ----------------------------------------------------

        if scenario_type == "WAIT":

            return {
                "page_loaded": random.uniform(0.0, 0.65),
                "element_visible": random.uniform(0.0, 0.30),
                "text_similarity": random.uniform(0.0, 0.50),
                "aria_similarity": random.uniform(0.0, 0.50),
                "element_count": random.randint(0, 2) / 10,
                "page_changed": random.uniform(0.60, 1.0),
                "stale_error": 0.0,
                "not_clickable": random.uniform(0.0, 0.30),
                "correct_action": "WAIT",
            }

        # ----------------------------------------------------
        # Scenario: SEARCH_TEXT
        # Strong visible text similarity exists.
        # ----------------------------------------------------

        if scenario_type == "SEARCH_TEXT":

            return {
                "page_loaded": random.uniform(0.80, 1.0),
                "element_visible": random.uniform(0.70, 1.0),
                "text_similarity": random.uniform(0.80, 1.0),
                "aria_similarity": random.uniform(0.20, 0.70),
                "element_count": random.randint(2, 10) / 10,
                "page_changed": random.uniform(0.0, 0.40),
                "stale_error": 0.0,
                "not_clickable": random.uniform(0.0, 0.30),
                "correct_action": "SEARCH_TEXT",
            }

        # ----------------------------------------------------
        # Scenario: SEARCH_ARIA
        # Strong ARIA label similarity exists.
        # ----------------------------------------------------

        if scenario_type == "SEARCH_ARIA":

            return {
                "page_loaded": random.uniform(0.80, 1.0),
                "element_visible": random.uniform(0.70, 1.0),
                "text_similarity": random.uniform(0.20, 0.70),
                "aria_similarity": random.uniform(0.80, 1.0),
                "element_count": random.randint(2, 10) / 10,
                "page_changed": random.uniform(0.0, 0.40),
                "stale_error": 0.0,
                "not_clickable": random.uniform(0.0, 0.30),
                "correct_action": "SEARCH_ARIA",
            }

        # ----------------------------------------------------
        # Scenario: SCROLL
        # The element likely exists below the viewport.
        # ----------------------------------------------------

        if scenario_type == "SCROLL":

            return {
                "page_loaded": random.uniform(0.85, 1.0),
                "element_visible": random.uniform(0.0, 0.35),
                "text_similarity": random.uniform(0.60, 1.0),
                "aria_similarity": random.uniform(0.60, 1.0),
                "element_count": random.randint(3, 10) / 10,
                "page_changed": random.uniform(0.0, 0.30),
                "stale_error": 0.0,
                "not_clickable": random.uniform(0.70, 1.0),
                "correct_action": "SCROLL",
            }

        # ----------------------------------------------------
        # Scenario: REFIND_ELEMENT
        # A stale element reference was detected.
        # ----------------------------------------------------

        return {
            "page_loaded": random.uniform(0.80, 1.0),
            "element_visible": random.uniform(0.60, 1.0),
            "text_similarity": random.uniform(0.40, 1.0),
            "aria_similarity": random.uniform(0.40, 1.0),
            "element_count": random.randint(3, 10) / 10,
            "page_changed": random.uniform(0.50, 1.0),
            "stale_error": random.uniform(0.80, 1.0),
            "not_clickable": random.uniform(0.0, 0.40),
            "correct_action": "REFIND_ELEMENT",
        }


# ============================================================
# CONVERT SCENARIO TO AI STATE
# ============================================================

def scenario_to_state(scenario):
    """
    Convert scenario data into normalized neural network input.
    """

    return [
        scenario["page_loaded"],
        scenario["element_visible"],
        scenario["text_similarity"],
        scenario["aria_similarity"],
        scenario["element_count"],
        scenario["page_changed"],
        scenario["stale_error"],
        scenario["not_clickable"],
    ]


# ============================================================
# CREATE TARGET OUTPUT
# ============================================================

def create_target(correct_action):
    """
    Create a target vector.

    Correct action = +1
    All other actions = -1

    Example for SEARCH_TEXT:

    [-1, +1, -1, -1, -1]
    """

    target = [-1.0] * OUTPUT_SIZE

    correct_index = ACTIONS.index(correct_action)

    target[correct_index] = 1.0

    return target


# ============================================================
# TRAINING
# ============================================================

def train_model(epochs=20000, report_every=1000):

    print("\nStarting training...\n")

    network = TinyNeuralNetwork()
    environment = AutomationEnvironment()

    recent_results = []

    for epoch in range(1, epochs + 1):

        scenario = environment.create_scenario()

        state = scenario_to_state(scenario)

        correct_action = scenario["correct_action"]

        # Get the model prediction before training
        scores = network.predict(state)

        predicted_index = scores.index(max(scores))

        predicted_action = ACTIONS[predicted_index]

        # Check whether the decision was correct
        is_correct = (
            predicted_action == correct_action
        )

        recent_results.append(is_correct)

        # Keep only the latest 1000 results
        if len(recent_results) > 1000:
            recent_results.pop(0)

        # Train toward the correct action
        target = create_target(correct_action)

        network.train(
            state,
            target
        )

        # Print recent accuracy
        if epoch % report_every == 0:

            accuracy = (
                sum(recent_results)
                / len(recent_results)
                * 100
            )

            print(
                f"Epoch: {epoch:6d} | "
                f"Recent Accuracy: {accuracy:6.2f}% | "
                f"Last {len(recent_results)} decisions"
            )

    network.save()

    print("\nTraining complete.")
    print(f"Model saved as: {MODEL_FILE}")

    return network


# ============================================================
# TESTING
# ============================================================

def test_model(network, tests=2000):

    print("\n" + "=" * 60)
    print("TESTING NEXUS TINY BRAIN V0.2")
    print("=" * 60 + "\n")

    environment = AutomationEnvironment()

    correct_count = 0

    action_stats = {
        action: {
            "correct": 0,
            "total": 0,
        }
        for action in ACTIONS
    }

    for _ in range(tests):

        scenario = environment.create_scenario()

        state = scenario_to_state(scenario)

        correct_action = scenario["correct_action"]

        scores = network.predict(state)

        predicted_index = scores.index(max(scores))

        predicted_action = ACTIONS[predicted_index]

        action_stats[correct_action]["total"] += 1

        if predicted_action == correct_action:

            correct_count += 1

            action_stats[correct_action]["correct"] += 1

    overall_accuracy = (
        correct_count / tests * 100
    )

    print(
        f"Overall Test Accuracy: "
        f"{overall_accuracy:.2f}%\n"
    )

    print("Accuracy by Scenario:\n")

    for action in ACTIONS:

        total = action_stats[action]["total"]
        correct = action_stats[action]["correct"]

        accuracy = (
            correct / total * 100
            if total > 0 else 0
        )

        print(
            f"{action:<20} "
            f"{accuracy:6.2f}% "
            f"({correct}/{total})"
        )


# ============================================================
# MANUAL REAL-LIKE TESTS
# ============================================================

def run_manual_tests(network):

    print("\n" + "=" * 60)
    print("MANUAL DECISION TESTS")
    print("=" * 60 + "\n")

    tests = [
        {
            "name": "Strong Text Match",
            "state": [
                0.95,
                0.90,
                0.98,
                0.40,
                0.60,
                0.10,
                0.00,
                0.10,
            ],
        },

        {
            "name": "Strong ARIA Match",
            "state": [
                0.95,
                0.90,
                0.40,
                0.98,
                0.60,
                0.10,
                0.00,
                0.10,
            ],
        },

        {
            "name": "Page Still Loading",
            "state": [
                0.20,
                0.10,
                0.10,
                0.10,
                0.00,
                0.95,
                0.00,
                0.10,
            ],
        },

        {
            "name": "Element Below Viewport",
            "state": [
                0.98,
                0.10,
                0.90,
                0.90,
                0.60,
                0.10,
                0.00,
                0.95,
            ],
        },

        {
            "name": "Stale Element",
            "state": [
                0.95,
                0.90,
                0.80,
                0.80,
                0.60,
                0.90,
                0.98,
                0.20,
            ],
        },
    ]

    for test in tests:

        scores = network.predict(test["state"])

        probabilities = softmax(scores)

        best_index = probabilities.index(
            max(probabilities)
        )

        best_action = ACTIONS[best_index]

        confidence = probabilities[best_index]

        print(
            f"{test['name']:<30} "
            f"-> {best_action:<18} "
            f"Confidence: {confidence:.3f}"
        )


# ============================================================
# MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("NEXUS Tiny AI Automation Brain V0.2")
    print("Scratch-Built Neural Decision Model")
    print("=" * 60)

    # Train the model
    trained_network = train_model(
        epochs=20000,
        report_every=1000
    )

    # Test the model on new randomized scenarios
    test_model(
        trained_network,
        tests=2000
    )

    # Run a few human-readable tests
    run_manual_tests(
        trained_network
    )