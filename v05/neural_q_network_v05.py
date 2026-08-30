"""NEXUS V0.5 Neural Q-Network

Scratch-built neural network for Q-value approximation.
Architecture: 13 -> 24 (ReLU) -> 24 (ReLU) -> 5 (Linear)

No PyTorch or TensorFlow.
"""

import numpy as np
from typing import Dict, Tuple
import json
import os


def relu(x):
    return np.maximum(0, x)


def relu_derivative(x):
    return (x > 0).astype(np.float64)


class NeuralQNetworkV05:
    def __init__(self, input_size=13, hidden1=24, hidden2=24, output_size=5, seed=42):
        self.input_size = input_size
        self.hidden1_size = hidden1
        self.hidden2_size = hidden2
        self.output_size = output_size
        self.rng = np.random.RandomState(seed)
        self.W1 = self.rng.randn(input_size, hidden1) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros(hidden1)
        self.W2 = self.rng.randn(hidden1, hidden2) * np.sqrt(2.0 / hidden1)
        self.b2 = np.zeros(hidden2)
        self.W3 = self.rng.randn(hidden2, output_size) * np.sqrt(2.0 / hidden2)
        self.b3 = np.zeros(output_size)
        self.cache = {}

    def forward(self, X):
        self.cache["X"] = X
        Z1 = X @ self.W1 + self.b1
        self.cache["Z1"] = Z1
        A1 = relu(Z1)
        self.cache["A1"] = A1
        Z2 = A1 @ self.W2 + self.b2
        self.cache["Z2"] = Z2
        A2 = relu(Z2)
        self.cache["A2"] = A2
        Z3 = A2 @ self.W3 + self.b3
        self.cache["Z3"] = Z3
        return Z3

    def predict(self, X):
        q = self.forward(X)
        return np.argmax(q, axis=1)

    def compute_loss(self, predicted_q, target_q, actions):
        bs = predicted_q.shape[0]
        q_pred = predicted_q[np.arange(bs), actions]
        return float(np.mean((q_pred - target_q) ** 2))

    def backward(self, actions, target_q):
        bs = actions.shape[0]
        X = self.cache["X"]
        A1 = self.cache["A1"]
        Z1 = self.cache["Z1"]
        A2 = self.cache["A2"]
        Z2 = self.cache["Z2"]
        Z3 = self.cache["Z3"]
        dZ3 = np.zeros_like(Z3)
        q_vals = Z3[np.arange(bs), actions]
        dQ = 2.0 * (q_vals - target_q) / bs
        dZ3[np.arange(bs), actions] = dQ
        dW3 = A2.T @ dZ3
        db3 = np.sum(dZ3, axis=0)
        dA2 = dZ3 @ self.W3.T
        dZ2 = dA2 * relu_derivative(Z2)
        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0)
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * relu_derivative(Z1)
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}

    def update(self, grads, lr):
        self.W1 -= lr * grads["W1"]
        self.b1 -= lr * grads["b1"]
        self.W2 -= lr * grads["W2"]
        self.b2 -= lr * grads["b2"]
        self.W3 -= lr * grads["W3"]
        self.b3 -= lr * grads["b3"]

    def copy_from(self, other):
        for p in ["W1", "b1", "W2", "b2", "W3", "b3"]:
            setattr(self, p, getattr(other, p).copy())

    def count_parameters(self):
        return int(np.prod(self.W1.shape) + np.prod(self.b1.shape) +
                   np.prod(self.W2.shape) + np.prod(self.b2.shape) +
                   np.prod(self.W3.shape) + np.prod(self.b3.shape))

    def save(self, filepath):
        data = {k: v.tolist() for k, v in self.get_parameters().items()}
        data["config"] = {"input_size": self.input_size, "hidden1": self.hidden1_size,
                         "hidden2": self.hidden2_size, "output_size": self.output_size}
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(data, f)

    def get_parameters(self):
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2,
                "W3": self.W3, "b3": self.b3}

    def load(self, filepath):
        with open(filepath, "r") as f:
            data = json.load(f)
        for k in ["W1", "b1", "W2", "b2", "W3", "b3"]:
            setattr(self, k, np.array(data[k]))
