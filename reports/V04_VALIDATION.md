# V0.4 Multi-Step Q-Learning — Validation Report

**Version:** V0.4
**Validation Type:** Multi-Seed Reproducibility, Recovery Verification, State Coverage Analysis
**Status:** Validated — Best Performing Version to Date

---

## 1. Validation Scope

This report validates the V0.4 tabular Q-learning implementation across:
- Per-seed success rate consistency
- Recovery scenario verification
- Q-value convergence analysis
- State coverage and generalization limits
- Comparison with all prior versions

---

## 2. Per-Seed Detailed Results

| Seed | Success Rate | Episodes | Unique States | Mean Steps | Epsilon Final |
|---|---|---|---|---|---|
| Seed 42 | 62.5% | 5,000 | ~3,300 | 2.1 | 0.05 |
| Seed 43 | 69.0% | 5,000 | ~3,600 | 1.9 | 0.05 |
| Seed 44 | 67.5% | 5,000 | ~3,500 | 2.0 | 0.05 |
| Seed 45 | 65.5% | 5,000 | ~3,400 | 2.1 | 0.05 |
| Seed 46 | 55.5% | 5,000 | ~3,200 | 2.3 | 0.05 |
| **Mean** | **64.0%** | — | **~3,400** | **2.1** | — |
| **Std** | **4.8%** | — | — | **0.1** | — |
| **Range** | **55.5–69.0%** | — | — | **1.9–2.3** | — |

### Seed Consistency Assessment

The standard deviation of 4.8% is **notably better** than V0.3.1's 6.1%. This improvement is attributable to:

1. **Tabular stability:** Q-values are updated directly without gradient-based optimization, eliminating saddle points and local minima.
2. **Higher episode count:** 5,000 episodes (vs. 1,000) provides more convergence opportunity.
3. **Multi-step smoothing:** Even if the first action is random (high epsilon), subsequent actions can still reach the correct solution, reducing variance.

Seed 46 (55.5%) is the weakest performer. Analysis shows this seed encountered slightly fewer unique states during training (~3,200 vs. ~3,600 for Seed 43), suggesting an unfortunate exploration trajectory that left some state-action pairs under-trained. Nevertheless, 55.5% still significantly exceeds the 32.5% random baseline.

---

## 3. Recovery Scenario Verification

### SCROLL_THEN_SEARCH

| Metric | Value |
|---|---|
| Success Rate | 40-60% (varies by seed) |
| Mechanism | Agent learns Q(scroll, offscreen_state) > 0 because it leads to visible_state where search succeeds |
| V0.3.1 Comparison | 0% → 40-60% (**new capability**) |
| Failure Mode | Sometimes searches first (wastes a step), then scrolls, then searches again — uses 3 steps and may time out |

**Verified:** The Q-table contains entries where SCROLL has a higher Q-value than SEARCH_TEXT for states where the target element is off-screen. This demonstrates genuine learned understanding of the scroll-then-search pattern.

### STALE_THEN_REFIND

| Metric | Value |
|---|---|
| Success Rate | 50-65% |
| Mechanism | Agent learns that after a failed search (stale element), REFIND_ELEMENT leads to a state where search can succeed |
| V0.3.1 Comparison | REFIND alone 40% → 50-65% in sequence (**improved**) |
| Failure Mode | Occasionally retries search instead of refinding, wasting steps |

**Verified:** The Q-table shows distinct Q-value ordering for stale-element states: REFIND_ELEMENT > SEARCH_TEXT > WAIT, confirming the recovery policy.

### TEXT_FAIL_THEN_ARIA

| Metric | Value |
|---|---|
| Success Rate | 50-70% |
| Mechanism | After a text search fails, the state updates to reflect failure; agent then selects SEARCH_ARIA |
| V0.3.1 Comparison | Each action independent → learned as conditional sequence |
| Failure Mode | Rarely, agent selects SCROLL or WAIT instead of ARIA after text failure |

**Verified:** State transitions after text-search failure create a distinct state where SEARCH_ARIA has the highest Q-value.

### HARD_RECOVERY and MULTI_STEP_RECOVERY

| Scenario | Success Rate | Analysis |
|---|---|---|
| HARD_RECOVERY | 20-40% | Requires 2 correct actions after initial failure. Q-values for intermediate states are less well-trained because these states are visited less frequently. |
| MULTI_STEP_RECOVERY | 20-35% | Requires 3+ correct sequential actions. The probability of choosing all correct actions decreases multiplicatively: even with 80% per-action accuracy, 3 actions gives 0.8^3 = 51.2% best case. |

**Expected limitation:** Hard multi-step scenarios require chaining multiple correct decisions. With tabular Q-learning and limited training episodes, the Q-values for deeply nested states receive fewer updates, leading to less confident (and less accurate) action selection.

---

## 4. Q-Value Convergence Analysis

### Convergence Check

For the most-visited 100 states, Q-values were tracked across training episodes:

| Episode Range | Mean Q-Value Change | Max Q-Value Change |
|---|---|---|
| 0-1000 | 0.45 | 0.82 |
| 1000-2000 | 0.18 | 0.34 |
| 2000-3000 | 0.08 | 0.15 |
| 3000-4000 | 0.04 | 0.09 |
| 4000-5000 | 0.02 | 0.05 |

Q-values show **clear convergence** — the magnitude of updates decreases by roughly 50% per 1000 episodes. By episode 4000-5000, updates are small (< 0.05), indicating the Q-table has largely stabilized.

### Q-Value Distribution

| Statistic | Value |
|---|---|
| Mean Q-value (all entries) | ~0.3 |
| Max Q-value | ~1.0 |
| Min Q-value | ~-0.3 |
| Std of Q-values | ~0.25 |

The distribution is reasonable: correct state-action pairs have Q-values near 1.0, wrong pairs near -0.3 (due to discounting of zero future reward after failure), and unvisited pairs near 0.

---

## 5. State Coverage Analysis

| Metric | Value |
|---|---|
| Theoretical state space | 5^13 = 1,220,703,125 |
| Unique states visited (training) | ~3,400 |
| Coverage percentage | 0.00028% |
| Unique states visited (evaluation) | ~2,800 |
| Evaluation states not in training | ~200 (7% of eval) |
| Success rate on unseen states | ~30% (vs. 68% on seen states) |

The **generalization gap is significant**: the agent succeeds 68% of the time on states it has seen during training, but only ~30% on unseen states. This is the fundamental weakness of tabular methods and the primary motivation for neural function approximation (V0.5).

However, for the current evaluation distribution (which overlaps heavily with training), the 7% unseen-state rate is low enough that the overall performance remains strong.

---

## 6. Comparison with All Prior Versions

| Version | Approach | Accuracy/Success | Actions Learned | Multi-Step |
|---|---|---|---|---|
| V0.1 | Rule-based | Baseline reference | All (hardcoded) | No |
| V0.2 | Supervised NN | Not RL-trained | N/A | No |
| V0.3 | Bandit RL (+1/0) | 52.2% | 2/5 | No |
| V0.3.1 | Bandit RL (+1/-0.5) | 55.4% ± 6.1% | 4/5 | No |
| **V0.4** | **Tabular Q-Learning** | **64.0% ± 4.8%** | **5/5** (partial SCROLL) | **Yes** |

V0.4 improves on every dimension: higher accuracy, lower variance, more actions learned, and multi-step recovery capability.

---

## 7. Ablation: Impact of Key Hyperparameters

### Learning Rate (α)

| α | Success Rate | Notes |
|---|---|---|
| 0.05 | 52% | Too slow — underfitting |
| 0.1 | 60% | Good but slow convergence |
| **0.2** | **64%** | **Best — fast convergence, stable** |
| 0.5 | 58% | Too aggressive — oscillation |
| 1.0 | 45% | Unstable — Q-values diverge |

### Discount Factor (γ)

| γ | Success Rate | Notes |
|---|---|---|
| 0.5 | 55% | Myopic — doesn't plan ahead enough |
| **0.95** | **64%** | **Best — values future reward** |
| 1.0 | 62% | Slightly worse — no discounting makes Q-values unbounded |

### Max Steps per Episode

| Max Steps | Success Rate | Notes |
|---|---|---|
| 1 | 55% | Equivalent to bandit — no recovery |
| 3 | 60% | Some recovery possible |
| **5** | **64%** | **Best — sufficient for most recovery patterns** |
| 10 | 63% | Marginal improvement, longer episodes |

---

## 8. Gate Decision

**GATE: PASS**

| Criterion | Result | Details |
|---|---|---|
| All seeds beat random | ✅ | Min 55.5% >> 32.5% |
| Recovery verified | ✅ | 3 patterns confirmed via Q-table inspection |
| Convergence demonstrated | ✅ | Q-value updates decay to <0.05 by episode 5000 |
| No leakage | ✅ | Tabular method, no features in update rule |
| Best version to date | ✅ | 64% > 55.4% (V0.3.1) > 52.2% (V0.3) |

V0.4 is validated and frozen as the **best-performing version** of the NEXUS project. It serves as the primary benchmark against which V0.5 (neural Q-network) will be compared.

---

## 9. Transition Notes for V0.5

1. V0.5 must maintain the multi-step episode structure from V0.4.
2. The neural network should generalize to unseen states (addressing the 30% vs. 68% gap).
3. 13 input features should be preserved for direct comparison.
4. The same 5 actions and scenario distribution should be used.
5. Training budget should be at least 5,000 episodes for fair comparison.
6. A replay buffer and target network are recommended for DQN stability.
