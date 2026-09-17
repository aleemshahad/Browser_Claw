# V0.7 Design Document — Real Browser Integration

## Objective

V0.7 bridges the gap between the V0.6 synthetic-world brain and real browser automation. The goal is to **integrate the trained Dueling Double DQN brain (1,086 params, 99.2% accuracy) with live browser interaction** without modifying the brain's learned weights or architecture.

## Architecture Overview

```
+-------+     decide(state_vec)     +----------+     execute(action)     +--------+
| Brain | -------------------------> | Adapter  | ----------------------> | Browser |
+-------+     returns action (0-4)  +----------+     returns result       +--------+
    ^                                    |                                  |
    |                                    v                                  v
+-------+     encode(result)        +----------+     verify(result,goal) +----------+
| Reward| <------------------------ | Observer | <----------------------- | Verifier |
+-------+     returns 13-float vec  +----------+     returns (bool,msg)   +----------+
```

**Loop:** Brain decides → Adapter executes → Observer encodes → Verifier checks → Reward signals → repeat until done or limit.

## Adapter Pattern Rationale

The **Adapter Pattern** decouples the brain from any specific browser library:

- **Abstract `BrowserAdapter`** defines the interface (`find_element`, `click_element`, `get_page_text`, etc.).
- **`DrissionPageAdapter`** is the concrete implementation using DrissionPage.
- **`SimulatedBrowserAdapter`** is a test harness that mimics browser behavior without a real browser.
- Future adapters (Playwright, Selenium, etc.) can be added with zero brain changes.

## Brain Independence Principle

The brain remains **completely agnostic** of browsers:
- No browser imports in brain modules (`model.py`, `loader.py`, `inference.py`).
- The brain only sees a 13-feature float vector and outputs an action index (0–4).
- All browser-specific logic lives in the adapter/observer/verifier layer.

## State Mapping (13 Features → Browser Signals)

| Feature | Browser Signal |
|---|---|
| text_similarity | Cosine sim between target text and page text |
| aria_similarity | Cosine sim between target ARIA and page ARIA |
| page_loaded | `document.readyState === 'complete'` |
| element_visible | `element.is_displayed()` |
| element_count | `len(page.all_elements)` |
| stale_error | Boolean: did `find_element` raise? |
| page_changed | URL or title changed since last step |
| not_clickable | Boolean: element exists but not clickable |
| scroll_position | Normalized `window.scrollY / document.height` |
| retry_count | Cumulative retries this episode |
| time_elapsed | Normalized elapsed time vs max timeout |
| consecutive_failures | Count of successive failed actions |
| element_type_match | Boolean: found element tag matches expected |

## Action Mapping

| Index | Action | Browser Behavior |
|---|---|---|
| 0 | WAIT | `time.sleep(1)`, wait for page load |
| 1 | SEARCH_TEXT | `find_element(by=text, target)` |
| 2 | SEARCH_ARIA | `find_element(by=aria-label, target)` |
| 3 | SCROLL | `window.scrollBy(0, 300)` |
| 4 | REFIND_ELEMENT | Retry find with relaxed selectors |

## Reward Design Philosophy

Rewards follow a **sparse-positive, dense-negative** strategy. The brain receives small positive signals only on genuine progress and meaningful penalties for wasted steps, timeouts, and failures. This encourages efficiency over exploration.

## Safety Limits

- **Max 20 steps** per episode (hard abort).
- **Max 60 seconds** per episode (timeout abort).
- All browser actions wrapped in try/except with timeouts.
- `consecutive_failures` feature triggers escalation behavior.

## File Structure

```
v07/
├── brain/v06/
│   ├── model.py              # Frozen DuelingQNetwork
│   ├── loader.py             # JSON model loader
│   └── inference.py          # V06Brain wrapper
├── browser/
│   ├── adapter.py            # Abstract BrowserAdapter
│   ├── drissionpage_adapter.py  # DrissionPage impl
│   ├── observer.py           # StateEncoder
│   ├── verifier.py           # ResultVerifier
│   └── executor.py           # ActionExecutor loop
├── environment/
│   └── browser_test_environment.py  # SimulatedBrowser + scenarios
├── learning/
│   └── reward.py             # RealBrowserReward
└── evaluation/
    └── evaluate_v07.py       # Full evaluation suite
```