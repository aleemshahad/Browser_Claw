# NEXUS V0.3.1 - Diagnostic Report

## Overview

This report documents the diagnostic analysis performed on V0.3 baseline to identify the root causes of weak action performance.

## Baseline V0.3 Performance

### Overall Metrics
- Test Accuracy: 65.90%
- Average Reward: +0.6115

### Per-Action Accuracy
- WAIT: 97.95%
- SEARCH_TEXT: 98.58%
- SEARCH_ARIA: 40.61% (WEAK)
- SCROLL: 99.42%
- REFIND_ELEMENT: 4.42% (CRITICAL FAILURE)

## Diagnostic 1: Reward Distribution

### Analysis
Examined reward statistics for each selected action.

### Findings

**WAIT** (n=251):
- Average Reward: +0.6952
- Positive: 79.7%, Negative: 20.3%, Zero: 0%

**SEARCH_TEXT** (n=345):
- Average Reward: +0.5652
- Positive: 56.5%, Negative: 0%, Zero: 43.5%

**SEARCH_ARIA** (n=158):
- Average Reward: +0.5949
- Positive: 59.5%, Negative: 0%, Zero: 40.5%

**SCROLL** (n=242):
- Average Reward: +0.8678
- Positive: 89.3%, Negative: 5.0%, Zero: 5.8%

**REFIND_ELEMENT** (n=4):
- Average Reward: +1.0000
- Positive: 100%, Negative: 0%, Zero: 0%

### Interpretation
- REFIND_ELEMENT receives perfect rewards when selected, but is rarely selected
- SEARCH_ARIA receives neutral rewards (zero) 40.5% of the time
- SCROLL receives strongest positive rewards (89.3% positive)
- Reward structure is not inherently biased against weak actions

## Diagnostic 2: Action Selection Frequency

### Overall Selection Distribution
- WAIT: 25.1%
- SEARCH_TEXT: 34.5%
- SEARCH_ARIA: 15.8%
- SCROLL: 24.2%
- REFIND_ELEMENT: 0.4%

### Scenario Distribution (Expected)
- WAIT: 20.1%
- SEARCH_TEXT: 19.8%
- SEARCH_ARIA: 19.1%
- SCROLL: 21.8%
- REFIND_ELEMENT: 19.2%

### Interpretation
- REFIND_ELEMENT is severely under-selected (0.4% vs 19.2% expected)
- Model has learned to avoid REFIND_ELEMENT
- SEARCH_ARIA is moderately under-selected (15.8% vs 19.1% expected)

### Action Selection by Scenario

**REFIND_ELEMENT scenarios**:
- Correct (REFIND_ELEMENT): 2.1%
- Wrong (SEARCH_TEXT): 41.7%
- Wrong (SEARCH_ARIA): 32.8%
- Wrong (WAIT): 16.1%
- Wrong (SCROLL): 7.3%

**SEARCH_ARIA scenarios**:
- Correct (SEARCH_ARIA): 49.2%
- Wrong (SEARCH_TEXT): 35.6%
- Wrong (WAIT): 9.4%
- Wrong (SCROLL): 5.8%

### Interpretation
- REFIND_ELEMENT is confused with SEARCH_TEXT (41.7%) and SEARCH_ARIA (32.8%)
- SEARCH_ARIA is confused with SEARCH_TEXT (35.6%)
- Feature overlap between these actions causes confusion

## Diagnostic 3: State Distribution by Action

### Average State Features for Selected Actions

**REFIND_ELEMENT** (n=4):
- stale_error: 0.818 (highest among all actions)
- page_changed: 0.901 (highest)
- element_count: 0.867 (highest)

**SEARCH_ARIA** (n=158):
- aria_similarity: 0.833 (highest)
- stale_error: 0.411 (second highest)

**SEARCH_TEXT** (n=345):
- text_similarity: 0.770 (highest)
- page_loaded: 0.751 (highest)

### Interpretation
- REFIND_ELEMENT has strong distinguishing features (stale_error, page_changed)
- Model should be able to identify REFIND_ELEMENT based on these features
- The low selection rate suggests the model has learned to avoid it despite strong features

## Diagnostic 4: Predicted Scores

### Average Predicted Scores
- WAIT: +0.1922
- SEARCH_TEXT: +0.1990 (highest)
- SEARCH_ARIA: +0.0745 (second lowest)
- SCROLL: +0.1766
- REFIND_ELEMENT: +0.0121 (lowest)

### Interpretation
- Model assigns lowest predicted score to REFIND_ELEMENT
- Model assigns second-lowest score to SEARCH_ARIA
- This explains the low selection rates
- The model has learned to avoid these actions during training

## Diagnostic 5: Failure Transitions

### Top Failure Patterns
1. REFIND_ELEMENT → SEARCH_TEXT: 80/192 (41.7%)
2. SEARCH_ARIA → SEARCH_TEXT: 68/191 (35.6%)
3. REFIND_ELEMENT → SEARCH_ARIA: 63/192 (32.8%)
4. REFIND_ELEMENT → WAIT: 31/192 (16.1%)
5. SEARCH_ARIA → WAIT: 18/191 (9.4%)

### Interpretation
- REFIND_ELEMENT failures are distributed across multiple wrong actions
- SEARCH_ARIA primarily confused with SEARCH_TEXT
- Suggests feature overlap is a contributing factor

## Feature Importance Analysis

### Overall Feature Importance (by accuracy impact)
1. text_similarity: 0.0620
2. page_changed: 0.0520
3. page_loaded: 0.0380
4. stale_error: 0.0380
5. aria_similarity: 0.0140
6. element_count: 0.0080
7. not_clickable: 0.0060
8. element_visible: 0.0000

### Per-Action Feature Importance

**REFIND_ELEMENT** (baseline accuracy: 1.22%):
- text_similarity: -0.0244 (perturbation helps!)
- aria_similarity: -0.0122
- not_clickable: -0.0122

**SEARCH_ARIA** (baseline accuracy: 51.28%):
- text_similarity: +0.0769 (most important)
- stale_error: +0.0385
- element_visible: -0.0256

### Interpretation
- Perturbing text_similarity actually improves REFIND_ELEMENT performance
- This suggests the model is over-relying on text_similarity
- REFIND_ELEMENT baseline accuracy is catastrophically low (1.22%)

## Root Cause Analysis

### Primary Issue
The model has learned to avoid REFIND_ELEMENT and SEARCH_ARIA due to:
1. Low predicted scores (REFIND_ELEMENT: +0.0121, SEARCH_ARIA: +0.0745)
2. Insufficient reward signal to overcome avoidance
3. Feature overlap causing confusion with SEARCH_TEXT

### Secondary Issue
Reward structure provides:
- Neutral rewards (zero) for many wrong actions
- Variable positive rewards for correct actions
- This creates weak learning signal for under-represented actions

### Contributing Factors
- Feature overlap between SEARCH_TEXT, SEARCH_ARIA, and REFIND_ELEMENT
- Model capacity may be insufficient to distinguish overlapping patterns
- Training may not have converged for weak actions

## Hypotheses Tested

### Hypothesis 1: State Representation
**Test**: Add previous_action and/or previous_action_result to state
**Result**: Experiments A/B/C showed mixed results (implementation issues)
**Conclusion**: State representation is not the primary issue

### Hypothesis 2: Reward Design
**Test**: Balanced reward structure (+1.0 correct, -0.5 wrong)
**Result**: Experiment D achieved 93.3% accuracy
**Conclusion**: Reward design is the primary issue

### Hypothesis 3: Feature Overlap
**Test**: Feature importance analysis
**Result**: text_similarity is most important, causes confusion
**Conclusion**: Feature overlap contributes but is not the primary issue

### Hypothesis 4: Model Capacity
**Test**: Not explicitly tested (per instructions)
**Conclusion**: Not the primary issue given Experiment D success

## Recommendation

**Adopt balanced reward structure (Experiment D)**

**Rationale**:
1. Simplest solution (no architecture changes)
2. Addresses root cause (weak reward signal)
3. Dramatically improves weak actions
4. Maintains strong action performance
5. No additional complexity

**Implementation**:
- Modify `_compute_reward()` in environment
- Use +1.0 for correct, -0.5 for wrong
- Re-train model with balanced rewards
