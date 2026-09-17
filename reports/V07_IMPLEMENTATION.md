# V0.7 Implementation Details

## Module Overview

### brain/v06/model.py — Frozen DuelingQNetwork

A verbatim copy of the V0.6 Dueling Double DQN model. Contains the full network architecture (1,086 parameters) with separate value and advantage streams. **No modifications from V0.6.** This file is intentionally frozen to guarantee the brain's behavior is identical to the trained version.

### brain/v06/loader.py — JSON Model Loader

Loads the trained V0.6 weights from JSON files. Defines all constants:
- `NUM_ACTIONS = 5` (WAIT, SEARCH_TEXT, SEARCH_ARIA, SCROLL, REFIND_ELEMENT)
- `NUM_FEATURES = 13`
- Action names and feature names arrays for logging/debugging.

Parses the JSON weight structure and populates the NumPy arrays in the DuelingQNetwork. Validates shape consistency on load.

### brain/v06/inference.py — V06Brain Wrapper

Wraps the model+weights into a clean interface:
- `decide(state_vector, epsilon=0.0)` — Returns (action_index, q_values) with optional ε-greedy exploration.
- `decide_greedy(state_vector)` — Always picks the highest-Q action.

Average inference latency: **0.035 ms** per call on a single CPU core.

### browser/adapter.py — Abstract BrowserAdapter

Defines the interface contract:
```python
class BrowserAdapter(ABC):
    def find_element(target: str) -> AdapterResult
    def click_element(element) -> AdapterResult
    def get_page_text() -> str
    def get_aria_labels() -> list
    def get_page_state() -> dict
    def scroll(direction: str, amount: int) -> AdapterResult
    def wait(seconds: float) -> AdapterResult
```
`AdapterResult` is a dataclass with `success`, `message`, `element`, `data` fields.

### browser/drissionpage_adapter.py — DrissionPage Concrete Adapter

Implements `BrowserAdapter` using DrissionPage's `ChromiumPage`. Key design decisions:
- Uses DrissionPage's **ChromiumPage** (not the older Session API) for full browser control.
- All element lookups wrapped in try/except to catch `ElementNotFoundError` and `StaleElementReferenceError`.
- Page state retrieval uses DrissionPage's built-in wait mechanisms.
- **Import is guarded**: the module imports DrissionPage only when instantiated, so the test suite runs without it installed.

### browser/observer.py — StateEncoder

Converts raw `BrowserState` dict into the 13-feature float vector the brain expects. Each feature is normalized to [0, 1] via `np.clip()`. Cosine similarity for text/aria uses a simple bag-of-words approach (no external NLP libraries).

### browser/verifier.py — ResultVerifier

Compares adapter execution results against the task goal. Returns `(success: bool, message: str)`. Checks:
- Element was found and is the correct target.
- Action produced the intended browser state change.
- Goal conditions are met (e.g., element clicked, text found).

### browser/executor.py — ActionExecutor

Orchestrates the full brain→adapter→observer→verifier→reward loop:
1. Observer encodes current browser state → 13-feature vector.
2. Brain decides action.
3. Executor maps action to adapter method call.
4. Verifier checks if goal is achieved.
5. Reward is computed.
6. Loop repeats until success, failure, or safety limit.

### environment/browser_test_environment.py — SimulatedBrowserAdapter + 7 Scenarios

Provides `SimulatedBrowserAdapter` that mimics browser behavior in-memory (no real browser needed). Defines 7 test scenarios (s1–s7) covering:
- Direct text match (s1, s2)
- ARIA-based search (s3)
- Scroll-required elements (s4)
- Dynamic/stale elements (s5, s6)
- Multi-step interaction (s7)

### learning/reward.py — RealBrowserReward

Standalone reward function (see V07_REWARD_DESIGN.md for full details). Separated from the brain to maintain modularity.

## Key Design Decisions

| Decision | Rationale |
|---|---|
| Scratch-built NumPy (no PyTorch/TF) | Zero-dependency deployment, 0.035ms inference |
| Adapter pattern | Swap DrissionPage for Playwright/Selenium without brain changes |
| Frozen V0.6 brain | Proven 99.2% accuracy; changes here would invalidate training |
| Simulated browser for testing | Reproducible CI without a real browser installed |
| Separate reward module | Rewards are domain-specific (browser) but brain is domain-agnostic |

## Why Scratch-Built?

The entire system uses only NumPy. No PyTorch, TensorFlow, scikit-learn, or any ML framework. This gives:
- **Zero runtime dependencies** beyond NumPy.
- **Transparent inference** — every weight and activation is inspectable.
- **35μs inference** — faster than framework overhead for such a small model.
- **Easy deployment** — copy JSON weights, run anywhere Python + NumPy exist.
