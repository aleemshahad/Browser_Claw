"""BrowserClaw V0.6 — Model Loader for V0.7

Loads a frozen V0.6 Dueling DQN from JSON and wraps it for inference.
DO NOT modify the learning algorithm.
"""

import json
import os
import numpy as np
from .model import DuelingQNetwork


# V0.6 action mapping (identical to V0.1-V0.6)
WAIT = 0
SEARCH_TEXT = 1
SEARCH_ARIA = 2
SCROLL = 3
REFIND_ELEMENT = 4

ACTION_NAMES = ["WAIT", "SEARCH_TEXT", "SEARCH_ARIA", "SCROLL", "REFIND_ELEMENT"]
NUM_ACTIONS = 5

# V0.6 13-feature state vector
FEATURE_NAMES = [
    "text_similarity",      # 0: How well text matches target (0-1)
    "aria_similarity",      # 1: How well ARIA labels match (0-1)
    "page_loaded",          # 2: Page load completion (0-1)
    "element_visible",      # 3: Target element in viewport (0-1)
    "element_count",        # 4: Number of matching elements, normalized (0-1)
    "stale_error",          # 5: Stale element error flag (0-1)
    "page_changed",         # 6: Page DOM changed unexpectedly (0-1)
    "not_clickable",        # 7: Element not clickable (0-1)
    "scroll_position",      # 8: Scroll progress (0-1)
    "retry_count",          # 9: Number of retries, normalized (0-1)
    "time_elapsed",         # 10: Time since episode start, normalized (0-1)
    "consecutive_failures", # 11: Consecutive wrong actions, normalized (0-1)
    "element_type_match",   # 12: Element type/tag match (0-1)
]

NUM_FEATURES = 13


def normalize_state(state):
    """Clip all features to [0, 1]. Required for V0.6 input."""
    return np.clip(state, 0.0, 1.0)


def load_model(model_path: str) -> DuelingQNetwork:
    """Load a frozen V0.6 model from JSON.

    Args:
        model_path: Path to browserclaw_brain_v06.json

    Returns:
        DuelingQNetwork with loaded weights

    Raises:
        FileNotFoundError: If model file doesn't exist
        ValueError: If model format is invalid
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    with open(model_path, 'r') as f:
        data = json.load(f)

    config = data.get('config', {})
    input_size = config.get('input_size', 13)
    hidden_sizes = config.get('hidden_sizes', [24, 24])
    output_size = config.get('output_size', 5)

    # Create network with dummy seed (weights will be overwritten)
    net = DuelingQNetwork(
        input_size=input_size,
        hidden_sizes=hidden_sizes,
        output_size=output_size,
        seed=0,
        output_init='uniform',
        output_scale=0.01
    )

    # Load shared weights and biases
    shared_w = [np.array(w) for w in data['shared_w']]
    shared_b = [np.array(b) for b in data['shared_b']]
    W_V = np.array(data['W_V'])
    W_A = np.array(data['W_A'])
    b_V = np.array(data['b_V'])
    b_A = np.array(data['b_A'])

    weights = shared_w + [W_V, W_A]
    biases = shared_b + [b_V, b_A]
    net.set_parameters(weights, biases)

    # Verify parameter count
    actual = net.count_parameters()
    expected = config.get('n_params', 1086)
    if actual != expected:
        raise ValueError(
            f"Parameter count mismatch: loaded {actual}, expected {expected}"
        )

    return net


def get_default_model_path() -> str:
    """Return the default model path relative to the project root."""
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
    return os.path.join(base, 'models', 'browserclaw_brain_v06.json')
