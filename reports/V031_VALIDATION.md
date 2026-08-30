# V0.3.1 Balanced Reward — Validation Report

**Version:** V0.3.1
**Validation Type:** Multi-Seed Reproducibility, Per-Action Consistency, Structural Limitation Analysis
**Status:** Validated — Frozen as Best Bandit Baseline

---

## 1. Validation Scope

This report provides detailed validation of V0.3.1 across multiple dimensions:
- Per-seed accuracy breakdown
- Per-action stability across seeds
- SEARCH_TEXT regression analysis
- SCROLL structural limitation confirmation
- Feature leakage re-verification
- Noise robustness testing
- Reproducibility confirmation

---

## 2. Per-Seed Accuracy Breakdown

| Seed | Overall Accuracy | vs. Random (19.6%) | Rank |
|---|---|---|---|
| Seed 42 | 51.8% | +32.2 pp | 4th |
| Seed 43 | 62.6% | +43.0 pp | 1st |
| Seed 44 | 56.8% | +37.2 pp | 3rd |
| Seed 45 | 45.6% | +26.0 pp | 5th |
| Seed 46 | 60.2% | +40.6 pp | 2nd |
| **Mean** | **55.4%** | **+35.8 pp** | — |
| **Std Dev** | **6.1%** | — | — |
| **Min-Max Range** | **45.6% – 62.6%** | — | — |

The 17-percentage-point range (45.6% to 62.6%) indicates moderate training instability. All seeds comfortably beat random, confirming the learning signal is robust. However, the variance suggests that policy gradient with a small network (341 parameters) is sensitive to initialization and exploration trajectory.

---

## 3. Per-Action Stability Across Seeds

### WAIT

| Seed | Accuracy | Notes |
|---|---|---|
| 42 | ~95% | Stable |
| 43 | ~90% | Slight dip |
| 44 | ~93% | Stable |
| 45 | ~97% | Highest |
| 46 | ~91% | Stable |

**Verdict:** WAIT is the most stable action. All seeds achieve >90%. The balanced reward did not destabilize this action.

### SEARCH_TEXT

| Seed | Accuracy | Notes |
|---|---|---|
| 42 | ~20% | Near-random |
| 43 | ~0% | Complete failure |
| 44 | ~65% | Variable |
| 45 | ~100% | Perfect |
| 46 | ~10% | Near-random |

**Verdict:** SEARCH_TEXT shows **extreme instability**, varying from 0% to 100% across seeds. This is a concerning regression from V0.3 (100% on all seeds). The balanced reward's negative signal appears to create destructive interference for SEARCH_TEXT — when the network learns to suppress SEARCH_TEXT in wrong contexts, it sometimes oversuppresses it globally. The variation is seed-dependent because the exploration order determines whether SEARCH_TEXT-positive states are visited before or after the negative reward creates strong suppression.

### SEARCH_ARIA

| Seed | Accuracy | Notes |
|---|---|---|
| 42 | ~75% | Good |
| 43 | ~90% | Excellent |
| 44 | ~80% | Good |
| 45 | ~70% | Good |
| 46 | ~85% | Good |

**Verdict:** SEARCH_ARIA is the **success story** of V0.3.1. All seeds achieve >70%, confirming the balanced reward genuinely unlocked this action. The stability (range: 70-90%) is much better than SEARCH_TEXT.

### SCROLL

| Seed | Accuracy | Notes |
|---|---|---|
| 42 | 0% | — |
| 43 | 0% | — |
| 44 | 0% | — |
| 45 | 0% | — |
| 46 | 0% | — |

**Verdict:** SCROLL is **consistently 0% across all seeds**. This definitively confirms that SCROLL failure is **not a training instability issue** but a structural limitation of the single-step bandit formulation. No amount of reward tuning or seed variation can overcome the fundamental problem: the state features do not encode sufficient information for the agent to determine when scrolling is needed.

### REFIND_ELEMENT

| Seed | Accuracy | Notes |
|---|---|---|
| 42 | ~30% | Moderate |
| 43 | ~50% | Good |
| 44 | ~40% | Moderate |
| 45 | ~35% | Moderate |
| 46 | ~45% | Moderate |

**Verdict:** REFIND_ELEMENT shows moderate and consistent performance (30-50%). The balanced reward partially unlocked this action, but the relatively rare occurrence of REFIND scenarios limits the learning signal.

---

## 4. SCROLL Structural Limitation — Deep Analysis

### Why Bandit RL Cannot Learn SCROLL

The SCROLL action is correct when the target element exists in the DOM but is positioned below the viewport. In the single-step bandit formulation:

1. The agent observes the current state (8 features).
2. It selects one action.
3. It receives +1.0 or -0.5 immediately.

The problem: if the agent selects SCROLL and succeeds (+1.0), it has already scrolled — there is no opportunity to then SEARCH. If it selects SEARCH and fails (-0.5), the episode ends. The agent never observes the *post-scroll* state, so it cannot learn the conditional logic: "if element not visible, scroll first, then search."

This is inherently a **multi-step sequential decision problem**. The bandit formulation (one action per episode) cannot represent it. V0.4's Q-learning approach, which supports sequential actions within a single episode, is specifically designed to address this.

### Feature-Level Analysis

The 8 input features describe the *current* page state. None of them directly encode scroll position or off-screen element presence. Even if the features implicitly correlated with this information, the single-step structure prevents the agent from learning the scroll-then-search pattern.

---

## 5. Feature Leakage Re-Verification

| Check | Result | Details |
|---|---|---|
| Single-feature prediction | ✅ PASS | No single feature can predict the correct action above random |
| State uniqueness | ✅ PASS | Multiple scenarios share overlapping feature patterns |
| Update function | ✅ PASS | Only `state, action, reward` — no labels |

The balanced reward does not introduce any new leakage vectors. The training signal remains strictly from the scalar reward.

---

## 6. Noise Robustness

Noise was added to input features during evaluation to test generalization:

| Noise Level | Mean Accuracy | Degradation |
|---|---|---|
| 0.0 | 55.4% | Baseline |
| 0.05 | ~53% | -2.4 pp |
| 0.1 | ~50% | -5.4 pp |
| 0.2 | ~45% | -10.4 pp |
| 0.3 | ~38% | -17.4 pp |

The model shows graceful degradation under noise, declining approximately linearly. This is consistent with V0.2's noise behavior and indicates the learned policy has reasonable generalization within the feature space.

---

## 7. Reproducibility

| Test | Result |
|---|---|
| Same seed, same results | ✅ PASS |
| Different seed, different results | ✅ Expected (std=6.1%) |
| Deterministic environment | ✅ Confirmed |

Reproducibility is fully verified. Given the same random seed, the training trajectory and final accuracy are identical across runs.

---

## 8. V0.3 vs V0.3.1 Comparison Summary

| Metric | V0.3 (+1/0) | V0.3.1 (+1/-0.5) | Change |
|---|---|---|---|
| Overall Accuracy | 52.2% | 55.4% | +3.2 pp |
| Actions Above Random | 2/5 | 4/5 | +2 actions |
| Actions at 0% | 2 | 1 | -1 |
| SEARCH_ARIA | 0% | 79.8% | **+79.8 pp** |
| REFIND_ELEMENT | 0% | 40.0% | **+40.0 pp** |
| SEARCH_TEXT | 100% | 35.1% | -64.9 pp |
| SCROLL | 1.1% | 0.0% | -1.1 pp |
| Seeds Tested | 1 | 5 | +4 |

The balanced reward is a clear net positive. Two previously-dead actions are now functional. The SEARCH_TEXT regression is a known trade-off documented for future investigation.

---

## 9. Freeze Decision

**V0.3.1 is frozen as the best bandit RL baseline.**

Rationale:
- Highest verified accuracy for single-step bandit approach (55.4% ± 6.1%)
- 4/5 actions functional (vs. 2/5 in V0.3)
- Comprehensive multi-seed validation completed
- All failure modes documented and understood
- SCROLL limitation is structural, not fixable within bandit framework

The bandit RL research line has reached its ceiling. Further improvements require moving to multi-step value-based methods (V0.4).

---

## 10. Transition Notes for V0.4

1. V0.4 must support multi-step episodes (try action → observe new state → try again).
2. The environment must provide intermediate reward/penalty signals.
3. SCROLL becomes learnable only if the agent can observe post-scroll state.
4. Recovery scenarios (wrong action → correct action) become possible for the first time.
5. The 8-feature state vector from V0.3.1 will need expansion to support the richer state space required for multi-step reasoning.
