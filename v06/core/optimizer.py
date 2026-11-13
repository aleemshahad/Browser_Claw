"""BrowserClaw V0.6 - Adam Optimizer

Properly implemented Adam (Kingma & Ba 2015) with optional gradient clipping.
Scratch-built. No external ML frameworks.
"""

import numpy as np


class Adam:
    """Adam optimizer with bias correction and optional gradient clipping."""

    def __init__(self, lr=0.00025, beta1=0.9, beta2=0.999, eps=1e-8,
                 clip_norm=None):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.clip_norm = clip_norm
        self.t = 0
        self.m_w = None
        self.v_w = None
        self.m_b = None
        self.v_b = None

    def _init(self, weights, biases):
        self.m_w = [np.zeros_like(w) for w in weights]
        self.v_w = [np.zeros_like(w) for w in weights]
        self.m_b = [np.zeros_like(b) for b in biases]
        self.v_b = [np.zeros_like(b) for b in biases]

    def step(self, weights, biases, grads_w, grads_b):
        if self.m_w is None:
            self._init(weights, biases)

        # Gradient clipping
        if self.clip_norm is not None:
            total = 0.0
            for gw, gb in zip(grads_w, grads_b):
                total += np.sum(gw ** 2) + np.sum(gb ** 2)
            total = np.sqrt(total)
            if total > self.clip_norm:
                s = self.clip_norm / total
                grads_w = [g * s for g in grads_w]
                grads_b = [g * s for g in grads_b]

        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        new_w, new_b = [], []
        for i in range(len(weights)):
            self.m_w[i] = self.beta1 * self.m_w[i] + (1 - self.beta1) * grads_w[i]
            self.v_w[i] = self.beta2 * self.v_w[i] + (1 - self.beta2) * grads_w[i] ** 2
            mh = self.m_w[i] / bc1
            vh = self.v_w[i] / bc2
            new_w.append(weights[i] - self.lr * mh / (np.sqrt(vh) + self.eps))
        for i in range(len(biases)):
            self.m_b[i] = self.beta1 * self.m_b[i] + (1 - self.beta1) * grads_b[i]
            self.v_b[i] = self.beta2 * self.v_b[i] + (1 - self.beta2) * grads_b[i] ** 2
            mh = self.m_b[i] / bc1
            vh = self.v_b[i] / bc2
            new_b.append(biases[i] - self.lr * mh / (np.sqrt(vh) + self.eps))
        return new_w, new_b
