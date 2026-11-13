"""BrowserClaw V0.6 - Neural Network Components

Standard Q-Network and Dueling Q-Network with configurable initialization.
Scratch-built with NumPy only. No external ML frameworks.
"""

import numpy as np


def relu(x):
    return np.maximum(0, x)


def relu_deriv(z):
    return (z > 0).astype(np.float64)


class QNetwork:
    """Standard fully-connected Q-network.

    Architecture: input -> [hidden (ReLU)]* -> output (linear)
    Supports configurable weight initialization per layer.
    """

    def __init__(self, layer_sizes, seed=42, output_init='uniform', output_scale=0.01):
        """
        Args:
            layer_sizes: e.g. [13, 24, 24, 5]
            seed: random seed
            output_init: 'he' | 'xavier' | 'zero' | 'uniform'
            output_scale: scale for 'uniform' output init
        """
        self.rng = np.random.RandomState(seed)
        self.layer_sizes = list(layer_sizes)
        self.n_layers = len(layer_sizes) - 1
        self.weights = []
        self.biases = []

        for i in range(self.n_layers):
            fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
            is_output = (i == self.n_layers - 1)

            if is_output and output_init == 'uniform':
                W = self.rng.uniform(-output_scale, output_scale, (fan_in, fan_out))
            elif is_output and output_init == 'zero':
                W = np.zeros((fan_in, fan_out))
            elif is_output and output_init == 'xavier':
                W = self.rng.randn(fan_in, fan_out) * np.sqrt(2.0 / (fan_in + fan_out))
            else:
                W = self.rng.randn(fan_in, fan_out) * np.sqrt(2.0 / fan_in)

            self.weights.append(W)
            self.biases.append(np.zeros(fan_out))
        self.cache = {}

    def forward(self, X):
        self.cache['X'] = X
        A = X
        for i in range(self.n_layers - 1):
            Z = A @ self.weights[i] + self.biases[i]
            A = relu(Z)
            self.cache[f'Z{i+1}'] = Z
            self.cache[f'A{i+1}'] = A
        Z = A @ self.weights[-1] + self.biases[-1]
        self.cache['Q'] = Z
        self.cache['A_last'] = A
        return Z

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)

    def backward(self, actions, target_q, weights=None):
        bs = actions.shape[0]
        Q = self.cache['Q']
        q_pred = Q[np.arange(bs), actions]
        dQ = 2.0 * (q_pred - target_q) / bs
        if weights is not None:
            dQ = dQ * weights
        dZ = np.zeros_like(Q)
        dZ[np.arange(bs), actions] = dQ
        grads_w, grads_b = [], []
        A_prev = self.cache['A_last']
        dw = A_prev.T @ dZ
        db = np.sum(dZ, axis=0)
        grads_w.insert(0, dw)
        grads_b.insert(0, db)
        dA = dZ @ self.weights[-1].T
        for i in range(self.n_layers - 2, -1, -1):
            Z = self.cache[f'Z{i+1}']
            dZ = dA * relu_deriv(Z)
            A_prev = self.cache[f'A{i}'] if i > 0 else self.cache['X']
            dw = A_prev.T @ dZ
            db = np.sum(dZ, axis=0)
            grads_w.insert(0, dw)
            grads_b.insert(0, db)
            if i > 0:
                dA = dZ @ self.weights[i].T
        return grads_w, grads_b

    def get_parameters(self):
        return list(self.weights), list(self.biases)

    def set_parameters(self, weights, biases):
        self.weights = list(weights)
        self.biases = list(biases)

    def copy_from(self, other):
        self.weights = [w.copy() for w in other.weights]
        self.biases = [b.copy() for b in other.biases]

    def count_parameters(self):
        return sum(w.size + b.size for w, b in zip(self.weights, self.biases))


class DuelingQNetwork:
    """Dueling DQN: shared hidden layers, then Value + Advantage streams.

    Q(s,a) = V(s) + (A(s,a) - mean_a A(s,a))
    """

    def __init__(self, input_size, hidden_sizes, output_size, seed=42,
                 output_init='uniform', output_scale=0.01):
        self.rng = np.random.RandomState(seed)
        self.input_size = input_size
        self.hidden_sizes = list(hidden_sizes)
        self.output_size = output_size
        self.shared_w, self.shared_b = [], []
        sizes = [input_size] + hidden_sizes
        for i in range(len(hidden_sizes)):
            fi, fo = sizes[i], sizes[i+1]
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
        return np.argmax(self.forward(X), axis=1)

    def backward(self, actions, target_q, weights=None):
        bs = actions.shape[0]
        Q = self.cache['Q']
        q_pred = Q[np.arange(bs), actions]
        dQ = 2.0 * (q_pred - target_q) / bs
        if weights is not None:
            dQ = dQ * weights
        dQ_full = np.zeros_like(Q)
        dQ_full[np.arange(bs), actions] = dQ
        dV = np.sum(dQ_full, axis=1, keepdims=True)
        dAdv = dQ_full - np.mean(dQ_full, axis=1, keepdims=True)
        shared = self.cache['shared']
        dW_V = shared.T @ dV
        db_V = np.sum(dV, axis=0)
        dW_A = shared.T @ dAdv
        db_A = np.sum(dAdv, axis=0)
        dA = dV @ self.W_V.T + dAdv @ self.W_A.T
        sg_w, sg_b = [], []
        for i in range(len(self.shared_w) - 1, -1, -1):
            Z = self.cache[f'SZ{i}']
            dZ = dA * relu_deriv(Z)
            A_prev = self.cache[f'SA{i-1}'] if i > 0 else self.cache['X']
            sg_w.insert(0, A_prev.T @ dZ)
            sg_b.insert(0, np.sum(dZ, axis=0))
            if i > 0:
                dA = dZ @ self.shared_w[i].T
        all_gw = sg_w + [dW_V, dW_A]
        all_gb = sg_b + [db_V, db_A]
        return all_gw, all_gb

    def get_parameters(self):
        return (list(self.shared_w) + [self.W_V, self.W_A],
                list(self.shared_b) + [self.b_V, self.b_A])

    def set_parameters(self, weights, biases):
        n = len(self.shared_w)
        self.shared_w = list(weights[:n])
        self.shared_b = list(biases[:n])
        self.W_V, self.W_A = weights[n], weights[n+1]
        self.b_V, self.b_A = biases[n], biases[n+1]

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
