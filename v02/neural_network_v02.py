"""
NEXUS V0.2 — Scratch-Built Neural Network

A fully hand-implemented neural network using only NumPy.
No PyTorch, TensorFlow, Keras, JAX, or scikit-learn models.

Architecture: 8 inputs → 24 hidden (ReLU) → 5 outputs (softmax)
Implements: forward pass, cross-entropy loss, backpropagation,
gradient descent, prediction.
"""

import numpy as np
from typing import Tuple, Dict, Optional
import json
import os


def relu(x: np.ndarray) -> np.ndarray:
    """ReLU activation: max(0, x)."""
    return np.maximum(0, x)


def relu_derivative(x: np.ndarray) -> np.ndarray:
    """Derivative of ReLU: 1 if x > 0, else 0."""
    return (x > 0).astype(np.float64)


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    # Subtract max for numerical stability
    shifted = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def cross_entropy_loss(predictions: np.ndarray, targets: np.ndarray) -> float:
    """
    Cross-entropy loss for classification.

    Args:
        predictions: (batch, n_classes) softmax probabilities
        targets: (batch,) integer class labels

    Returns:
        Average cross-entropy loss
    """
    batch_size = predictions.shape[0]
    # Clip to avoid log(0)
    clipped = np.clip(predictions, 1e-12, 1.0 - 1e-12)
    # Select the probability of the correct class for each sample
    correct_probs = clipped[np.arange(batch_size), targets]
    loss = -np.mean(np.log(correct_probs))
    return float(loss)


class NeuralNetworkV02:
    """
    Scratch-built neural network for classification.

    Architecture:
        Input (8) → Hidden (24, ReLU) → Output (5, Softmax)

    Training: SGD with cross-entropy loss.
    """

    def __init__(self, input_size: int = 8, hidden_size: int = 24, output_size: int = 5, seed: int = 42):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.rng = np.random.RandomState(seed)

        # Initialize weights with Xavier/He initialization
        # W1: (input_size, hidden_size)
        self.W1 = self.rng.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        # b1: (hidden_size,)
        self.b1 = np.zeros(hidden_size)
        # W2: (hidden_size, output_size)
        self.W2 = self.rng.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        # b2: (output_size,)
        self.b2 = np.zeros(output_size)

        # Cache for backpropagation
        self.cache: Dict[str, np.ndarray] = {}

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward pass through the network.

        Args:
            X: (batch_size, input_size) input data

        Returns:
            (batch_size, output_size) softmax probabilities
        """
        # Hidden layer: Z1 = X @ W1 + b1, A1 = relu(Z1)
        self.cache['X'] = X
        Z1 = X @ self.W1 + self.b1
        self.cache['Z1'] = Z1
        A1 = relu(Z1)
        self.cache['A1'] = A1

        # Output layer: Z2 = A1 @ W2 + b2, A2 = softmax(Z2)
        Z2 = A1 @ self.W2 + self.b2
        self.cache['Z2'] = Z2
        A2 = softmax(Z2)
        self.cache['A2'] = A2

        return A2

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.

        Args:
            X: (batch_size, input_size) input data

        Returns:
            (batch_size,) predicted class indices
        """
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

    def loss(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        """Compute cross-entropy loss."""
        return cross_entropy_loss(predictions, targets)

    def backward(self, targets: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Backpropagation through the network.

        Args:
            targets: (batch_size,) integer class labels

        Returns:
            Dictionary of gradients for all parameters
        """
        batch_size = targets.shape[0]
        A2 = self.cache['A2']  # (batch, output_size)
        A1 = self.cache['A1']  # (batch, hidden_size)
        Z1 = self.cache['Z1']  # (batch, hidden_size)
        X = self.cache['X']    # (batch, input_size)

        # Output layer gradient: dL/dZ2 = A2 - one_hot(targets)
        one_hot = np.zeros_like(A2)
        one_hot[np.arange(batch_size), targets] = 1.0
        dZ2 = (A2 - one_hot) / batch_size  # (batch, output_size)

        # Gradients for W2 and b2
        dW2 = A1.T @ dZ2  # (hidden, output)
        db2 = np.sum(dZ2, axis=0)  # (output,)

        # Hidden layer gradient
        dA1 = dZ2 @ self.W2.T  # (batch, hidden)
        dZ1 = dA1 * relu_derivative(Z1)  # (batch, hidden)

        # Gradients for W1 and b1
        dW1 = X.T @ dZ1  # (input, hidden)
        db1 = np.sum(dZ1, axis=0)  # (hidden,)

        return {
            'W1': dW1, 'b1': db1,
            'W2': dW2, 'b2': db2
        }

    def update(self, grads: Dict[str, np.ndarray], lr: float) -> None:
        """
        Update parameters using gradient descent.

        Args:
            grads: Dictionary of gradients
            lr: Learning rate
        """
        self.W1 -= lr * grads['W1']
        self.b1 -= lr * grads['b1']
        self.W2 -= lr * grads['W2']
        self.b2 -= lr * grads['b2']

    def get_parameters(self) -> Dict[str, np.ndarray]:
        """Get all parameters as a dictionary."""
        return {
            'W1': self.W1.copy(), 'b1': self.b1.copy(),
            'W2': self.W2.copy(), 'b2': self.b2.copy()
        }

    def set_parameters(self, params: Dict[str, np.ndarray]) -> None:
        """Set all parameters from a dictionary."""
        self.W1 = params['W1'].copy()
        self.b1 = params['b1'].copy()
        self.W2 = params['W2'].copy()
        self.b2 = params['b2'].copy()

    def count_parameters(self) -> int:
        """Count total number of trainable parameters."""
        return int(np.prod(self.W1.shape) + np.prod(self.b1.shape) +
                   np.prod(self.W2.shape) + np.prod(self.b2.shape))

    def save(self, filepath: str) -> None:
        """Save model parameters to JSON file."""
        params = self.get_parameters()
        serializable = {k: v.tolist() for k, v in params.items()}
        serializable['config'] = {
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'output_size': self.output_size
        }
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(serializable, f, indent=2)

    def load(self, filepath: str) -> None:
        """Load model parameters from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        params = {k: np.array(v) for k, v in data.items() if k != 'config'}
        self.set_parameters(params)
