"""BrowserClaw V0.6 — Neural Network Components (FROZEN COPY FOR V0.7)

This is an exact copy of the V0.6 neural network for use in V0.7 browser integration.
The learning algorithm is FROZEN. Only inference is used in V0.7.

Dueling DQN: Q(s,a) = V(s) + (A(s,a) - mean_a A(s,a))
Architecture: 13 -> [24, 24] shared (ReLU) -> V(1) + A(5)
Parameters: 1,086
"""

import numpy as np


def relu(x):
    return np.maximum(0, x)


def relu_deriv(z):
    return (z > 0).astype(np.float64)


class DuelingQNetwork:
    """Dueling DQN: shared hidden layers, then Value + Advantage streams.

    Q(s,a) = V(s) + (A(s,a) - mean_a A(s,a))
    """

    def __init__(self, input_size=13, hidden_sizes=None, output_size=5, seed=42,
                 output_init='uniform', output_scale=0.01):
        if hidden_sizes is None:
            hidden_sizes = [24, 24]
        self.rng = np.random.RandomState(seed)
        self.input_size = input_size
        self.hidden_sizes = list(hidden_sizes)
        self.output_size = output_size
        self.shared_w, self.shared_b = [], []
        sizes = [input_size] + hidden_sizes
        for i in range(len(hidden_sizes)):
            fi, fo = sizes[i], sizes[i + 1]
            self.shared_w.append(self.rng.randn(fi, fo) * np.sqrt(2.0 / fi))
            self.shared_b.append(np.zeros(fo))
        h = hidden_sizes[-1]
        if output_init == 'uniform':
            self.W_V = self.rng.uniform(-output_scale, output_scale, (h, 1))
            self.W_A = self.rng.uniform(-output_scale, output_scale, (h, output_size))
        elif output_init == 'zero':
            self.W_V, self.W_A = np.zeros((h, 1)), np.zeros((h, output_size))
        elif output_init == 'xavier':
            self.W_V = self.rng.randn(h, 1) * np.sqrt(2.0 / (h + 1))
            self.W_A = self.rng.randn(h, output_size) * np.sqrt(2.0 / (h + output_size))
        else:
            self.W_V = self.rng.randn(h, 1) * np.sqrt(2.0 / h)
            self.W_A = self.rng.randn(h, output_size) * np.sqrt(2.0 / h)
        self.b_V = np.zeros(1)
        self.b_A = np.zeros(output_size)
        self.cache = {}

    def forward(self, X):
        """Forward pass. Input: (batch, 13). Output: (batch, 5) Q-values."""
        self.cache['X'] = X
        A = X
        for i, (W, b) in enumerate(zip(self.shared_w, self.shared_b)):
            Z = A @ W + b
            A = relu(Z)
            self.cache[f'SZ{i}'] = Z
            self.cache[f'SA{i}'] = A
        self.cache['shared'] = A
        V = A @ self.W_V + self.b_V
        Adv = A @ self.W_A + self.b_A
        Q = V + (Adv - np.mean(Adv, axis=1, keepdims=True))
        self.cache['V'], self.cache['Adv'], self.cache['Q'] = V, Adv, Q
        return Q

    def predict(self, X):
        """Return argmax action indices."""
        return np.argmax(self.forward(X), axis=1)

    def get_parameters(self):
        return (list(self.shared_w) + [self.W_V, self.W_A],
                list(self.shared_b) + [self.b_V, self.b_A])

    def set_parameters(self, weights, biases):
        n = len(self.shared_w)
        self.shared_w = list(weights[:n])
        self.shared_b = list(biases[:n])
        self.W_V, self.W_A = weights[n], weights[n + 1]
        self.b_V, self.b_A = biases[n], biases[n + 1]

    def copy_from(self, other):
        self.shared_w = [w.copy() for w in other.shared_w]
        self.shared_b = [b.copy() for b in other.shared_b]
        self.W_V = other.W_V.copy()
        self.W_A = other.W_A.copy()
        self.b_V = other.b_V.copy()
        self.b_A = other.b_A.copy()

    def count_parameters(self):
        t = sum(w.size + b.size for w, b in zip(self.shared_w, self.shared_b))
        return t + self.W_V.size + self.b_V.size + self.W_A.size + self.b_A.size
