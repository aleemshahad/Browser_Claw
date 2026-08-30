# NEXUS V0.1 Results Report

## Experiment Setup
- **Seed**: 42
- **Training samples**: 500
- **Test samples**: 200 (seed 1042)
- **State features**: 8
- **Action space**: 5

## Results

### Baseline Brain (Rule-Based)
- **Train accuracy**: 100.00%
- **Test accuracy**: 100.00%
- **Per-action accuracy**: All actions 100%

### Random Brain
- **Test accuracy**: 21.00%

### Action Distribution (Test)
| Action | Count | Percentage |
|---|---|---|
| WAIT | 75 | 37.5% |
| SEARCH_TEXT | 42 | 21.0% |
| SEARCH_ARIA | 32 | 16.0% |
| SCROLL | 33 | 16.5% |
| REFIND_ELEMENT | 18 | 9.0% |

## Gate Status: **PASS**

Environment and action system works correctly. The rule-based baseline
achieves perfect accuracy because the rules mirror the environment logic.
This establishes the foundation for learned decision-making in V0.2+.

## Key Observations
1. All 5 actions are represented in the dataset
2. WAIT is the most common action (~37.5%) due to multiple scenarios mapping to it
3. REFIND_ELEMENT is the least common (~9%) with only one scenario type
4. The 10 scenario types provide good diversity for future learning

## Reproducibility
- Same seed produces identical datasets (verified by test)
- Train/test split uses different seeds to prevent leakage
