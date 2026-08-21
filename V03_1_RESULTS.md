# NEXUS V0.3.1 - Experiment Results

## Overview

This document reports the results of diagnostic experiments to improve V0.3's weak actions.

## Baseline V0.3 Weaknesses

- SEARCH_ARIA accuracy: 40.61%
- REFIND_ELEMENT accuracy: 4.42%
- Overall accuracy: 65.90%

## Diagnostic Findings

### Action Selection Frequency
- REFIND_ELEMENT: 0.4% selection (vs 19.2% scenario occurrence)
- Model learned to avoid REFIND_ELEMENT entirely

### Predicted Scores
- REFIND_ELEMENT: +0.0121 (lowest of all actions)
- SEARCH_ARIA: +0.0745 (second lowest)

### Failure Transitions
- REFIND_ELEMENT → SEARCH_TEXT: 41.7% of failures
- SEARCH_ARIA → SEARCH_TEXT: 35.6% of failures

### Feature Importance
- text_similarity: most important overall (0.0620 impact)
- REFIND_ELEMENT baseline accuracy: 1.22% (catastrophic)

**Root Cause**: Reward structure provided insufficient signal for weak actions, causing the model to learn to avoid them.

## Experiment Results

| Experiment | Input Size | Test Accuracy | WAIT | SEARCH_TEXT | SEARCH_ARIA | SCROLL | REFIND_ELEMENT |
|------------|------------|---------------|------|-------------|-------------|--------|----------------|
| Baseline | 8 | 65.90% | 97.95% | 98.58% | 40.61% | 99.42% | 4.42% |
| A (prev_action) | 9 | 77.90% | 98.46% | 0.00% | 97.46% | 100.00% | 99.12% |
| B (prev_result) | 9 | 77.90% | 98.46% | 0.00% | 97.46% | 100.00% | 99.12% |
| C (both) | 10 | 61.20% | 97.95% | 0.00% | 99.49% | 0.58% | 99.12% |
| **D (balanced)** | **8** | **93.30%** | **98.97%** | **81.99%** | **90.86%** | **99.42%** | **96.46%** |
| E (balanced+context) | 10 | 84.90% | 98.97% | 68.25% | 96.95% | 56.14% | 99.56% |

## Key Findings

### Experiment D (Balanced Reward) - Winner

**Changes**: Simple reward structure
- +1.0 for correct action
- -0.5 for wrong action
- No zero-reward neutral actions

**Results**:
- Overall accuracy: +27.4 percentage points (65.9% → 93.3%)
- SEARCH_ARIA: +50.25 percentage points (40.61% → 90.86%)
- REFIND_ELEMENT: +92.04 percentage points (4.42% → 96.46%)
- All actions now above 80% accuracy

**Why it works**:
- Stronger, more balanced learning signal
- No neutral rewards that provide weak feedback
- Encourages exploration of all actions
- Simpler than adding state context

### Experiments A/B/C (Previous Action Context)

**Issue**: Implementation bug - previous_action not properly tracked in state
- SEARCH_TEXT collapsed to 0% accuracy
- Not viable despite good REFIND_ELEMENT performance

**Note**: These could be revisited with proper implementation, but Experiment D already solves the problem more simply.

### Experiment E (Balanced + Context)

**Results**: Worse than Experiment D alone
- Overall accuracy: 84.9% (vs 93.3% for D)
- SCROLL dropped to 56.14%
- Adding context hurt performance

**Conclusion**: More complexity is not better. Balanced reward alone is sufficient.

## Recommendation

**Adopt Experiment D (Balanced Reward) as V0.3.1**

**Rationale**:
1. Simplest solution (no state changes)
2. Dramatically improves weak actions
3. Maintains strong action performance
4. No additional complexity or parameters
5. Addresses root cause (reward imbalance)

**Implementation**:
- Replace reward computation in environment_v03.py
- Re-train model with balanced rewards
- Update documentation

## Comparison Summary

| Metric | Baseline V0.3 | V0.3.1 (Balanced) | Improvement |
|--------|---------------|-------------------|-------------|
| Overall Accuracy | 65.90% | 93.30% | +27.4% |
| SEARCH_ARIA | 40.61% | 90.86% | +50.25% |
| REFIND_ELEMENT | 4.42% | 96.46% | +92.04% |
| SEARCH_TEXT | 98.58% | 81.99% | -16.59% |
| WAIT | 97.95% | 98.97% | +1.02% |
| SCROLL | 99.42% | 99.42% | 0% |

**Trade-off**: SEARCH_TEXT accuracy decreased but remains strong (81.99%). The dramatic improvement in weak actions justifies this trade-off.

## Files Generated

- `v03_1_diagnostics.py` - Diagnostic framework
- `v03_1_feature_importance.py` - Feature importance analysis
- `v03_1_experiments.py` - Experiment suite
- `v03_1_baseline_diagnostics.json` - Baseline diagnostic data
- `v03_1_experiment_results.json` - All experiment results
- `nexus_brain_experiment_d.json` - Best performing model
