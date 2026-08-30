# NEXUS V0.1 — Basic Decision Brain

## Purpose
Establish the foundational state representation, action space, environment,
and deterministic baseline for the NEXUS automation brain.

## Components

### State Representation (8 features, normalized 0-1)
| Feature | Description | Range |
|---|---|---|
| text_similarity | Text locator match quality | 0.0–1.0 |
| aria_similarity | ARIA locator match quality | 0.0–1.0 |
| page_loaded | Page load status | 0.0 or 1.0 |
| element_visible | Target element visibility | 0.0 or 1.0 |
| element_count | Matching element count (normalized) | 0.0–1.0 |
| stale_error | Stale element error flag | 0.0 or 1.0 |
| page_changed | Unexpected page change flag | 0.0 or 1.0 |
| not_clickable | Element not clickable flag | 0.0 or 1.0 |

### Action Space (5 actions)
| Index | Action | Description |
|---|---|---|
| 0 | WAIT | Wait and re-check state |
| 1 | SEARCH_TEXT | Search using text-based locator |
| 2 | SEARCH_ARIA | Search using ARIA-based locator |
| 3 | SCROLL | Scroll the page to find element |
| 4 | REFIND_ELEMENT | Re-find element after staleness |

### Environment Scenarios (10 types)
1. page_not_loaded → WAIT
2. text_search_success → SEARCH_TEXT
3. aria_search_success → SEARCH_ARIA
4. element_not_visible_scroll → SCROLL
5. stale_element_refind → REFIND_ELEMENT
6. page_changed_wait → WAIT
7. not_clickable_wait → WAIT
8. many_elements_text_search → SEARCH_TEXT
9. strong_aria_search → SEARCH_ARIA
10. no_match_scroll → SCROLL

### Decision Brain
Rule-based heuristic system with priority-ordered rules.
No learning — purely deterministic baseline.

## Results
- Baseline test accuracy: **100%** (rules match environment design)
- Random test accuracy: **21%** (expected ~20% for 5 classes)
- Gate: **PASS**

## Files
- `environment_v01.py` — State, actions, environment
- `brain_v01.py` — Baseline and random brains
- `evaluate_v01.py` — Evaluation pipeline
- `tests/test_v01.py` — 12 unit tests
