# V0.7 Browser State Mapping — Feature Documentation

## Overview

The `StateEncoder` in `browser/observer.py` maps raw browser signals to a **13-feature float vector** normalized to [0, 1]. This vector is the brain's only window into browser state. The brain never sees DOM, HTML, screenshots, or raw text — only these 13 numbers.

## Complete Feature Mapping Table

| # | Feature Name | Browser Signal Source | Normalization Method | Range | Meaning |
|---|---|---|---|---|---|
| 0 | `text_similarity` | Cosine similarity between target text and all visible page text (bag-of-words) | Raw cosine output (already [−1, 1], clipped to [0, 1]) | 0.0–1.0 | How well the target text appears on the current page. 0 = not found at all, 1 = exact match. |
| 1 | `aria_similarity` | Cosine similarity between target ARIA label and all `aria-label`/`aria-name` attributes on the page | Raw cosine output, clipped to [0, 1] | 0.0–1.0 | How well the target's ARIA label matches page ARIA labels. Useful when text is inside interactive elements. |
| 2 | `page_loaded` | `document.readyState` or equivalent DrissionPage page load check | Boolean → float (0.0 or 1.0) | 0.0 or 1.0 | Whether the page has finished loading. Critical for deciding WAIT vs. action. |
| 3 | `element_visible` | `element.is_displayed()` or computed style `visibility !== hidden` | Boolean → float (0.0 or 1.0) | 0.0 or 1.0 | Whether the found element is visible to the user. False means element exists but can't be interacted with. |
| 4 | `element_count` | `len(page.query_selector_all('*'))` or adapter equivalent | `count / max_expected_count` where `max_expected_count` = 500 | 0.0–1.0 | Relative number of elements on the page. Helps brain distinguish simple vs. complex pages. |
| 5 | `stale_error` | Whether the last `find_element` raised an exception (StaleElement, NotFound, etc.) | Boolean → float (0.0 or 1.0) | 0.0 or 1.0 | Signals that the previously found element no longer exists. Triggers REFIND_ELEMENT. |
| 6 | `page_changed` | Current URL or title differs from previous step | Boolean → float (0.0 or 1.0) | 0.0 or 1.0 | Detects navigation events (clicks that open new pages, redirects). |
| 7 | `not_clickable` | Element exists but `element.is_enabled()` is false, or element is obscured | Boolean → float (0.0 or 1.0) | 0.0 or 1.0 | Element is present but cannot be clicked. May need scroll or wait. |
| 8 | `scroll_position` | `window.scrollY / max(1, document.body.scrollHeight - window.innerHeight)` | Division ratio | 0.0–1.0 | How far down the page the viewport is. 0 = top, 1 = bottom. |
| 9 | `retry_count` | Cumulative number of retries/failures in this episode | `count / max_retries` where `max_retries` = 10 | 0.0–1.0 | How many times the brain has already retried. High values indicate the brain should try a different strategy. |
| 10 | `time_elapsed` | `time.time() - episode_start` | `elapsed / max_episode_time` where `max_episode_time` = 60s | 0.0–1.0 | Fraction of the time budget consumed. Approaching 1.0 means the brain should act urgently. |
| 11 | `consecutive_failures` | Number of failed actions in a row (resets on any success) | `count / max_consecutive` where `max_consecutive` = 5 | 0.0–1.0 | Escalation indicator. High values mean the current approach isn't working. |
| 12 | `element_type_match` | Found element's tag matches the expected tag (e.g., `button` vs. `div`) | Boolean → float (0.0 or 1.0) | 0.0 or 1.0 | Whether the located element is the right type. Prevents clicking the wrong element. |

## Observation in Real Browser vs. Simulation

| Feature | Real Browser (DrissionPage) | Simulated Browser |
|---|---|---|
| text_similarity | Computed from `page.text` using bag-of-words | Pre-defined similarity values per scenario step |
| aria_similarity | Computed from `element.get_attribute('aria-label')` scan | Pre-defined per scenario |
| page_loaded | `page.ready_state` check | Always returns 1.0 after initial "load" |
| element_visible | `element.is_displayed()` | Boolean flag per scenario step |
| element_count | `len(page.eles('tag:*'))` | Fixed count per scenario |
| stale_error | Caught exception in try/except | Pre-defined per scenario step |
| page_changed | URL/title comparison between steps | Pre-defined per scenario step |
| not_clickable | `element.is_enabled()` + intersection check | Boolean flag per scenario step |
| scroll_position | `page.scroll.down()` tracking | Numeric value updated on SCROLL action |
| retry_count | Incremented on any adapter exception | Incremented on simulated failure |
| time_elapsed | `time.time()` delta | Simulated step counter / max |
| consecutive_failures | Counter reset on success | Counter reset on simulated success |
| element_type_match | `element.tag` comparison | Pre-defined per scenario |

## Design Notes

- All features are clipped to [0, 1] via `np.clip()` before being passed to the brain. This prevents out-of-distribution inputs that could cause unpredictable Q-value outputs.
- Features 9, 10, and 11 are **episode-level** (accumulate over time), while features 0–8 are **step-level** (reflect current browser state). This mix gives the brain both situational awareness and strategic context.
- The bag-of-words cosine similarity is intentionally simple — no TF-IDF, no embeddings. This keeps dependencies at zero and inference fast.