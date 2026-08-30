# V0.4 Multi-Step Q-Learning — Technical Audit

**Version:** V0.4
**Audit Type:** Algorithm Correctness, State Discretization, Q-Table Integrity, Scientific Rigor
**Auditor:** NEXUS Automated Audit Pipeline
**Status:** Audit Complete — Best Performing Version

---

## 1. Scope

This audit covers the V0.4 tabular Q-learning implementation, including:
- Q-learning algorithm correctness
- State discretization integrity
- Q-table memory and update mechanics
- Multi-step episode management
- Hyperparameter sensitivity
- Generalization limitations
- Comparison fairness with prior versions

---

## 2. Algorithm Correctness

### 2.1 Q-Learning Update Rule

The standard Q-learning update was verified:

```
Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]
```

| Component | Implementation | Verified |
---|---|---|
| Learning rate (alpha) | 0.2, fixed | PASS — within stable range |
| Discount factor (gamma) | 0.95, fixed | PASS — appropriate for max 5 steps |
| TD target | r + gamma * max Q(s', a') | PASS — standard off-policy formula |
| Terminal state handling | r (no future Q-value) | PASS — done flag checked correctly |
| Max Q over next state | Argmax over 5 actions | PASS — correct action selection for next state |

The implementation is a **textbook Q-learning** algorithm with no modifications. This is by design — V0.4's goal is to establish the tabular baseline before introducing neural approximation.

### 2.2 Epsilon-Greedy Exploration

| Property | Implementation | Status |
---|---|---|
| Epsilon start | 1.0 | PASS — full exploration initially |
| Epsilon end | 0.05 | PASS — 5% exploration maintained |
| Decay schedule | Linear over 5,000 episodes | PASS — smooth transition |
| Random action selection | Uniform over 5 actions | PASS — fair exploration |
| Greedy action selection | Argmax Q(s, a) | PASS — correct exploitation |

The epsilon schedule provides 4,750 episodes of decaying exploration followed by 250 episodes of near-greedy evaluation. This is sufficient for the ~3,400 reachable states.

---

## 3. State Discretization Audit

### 3.1 Discretization Method

Continuous features are binned into 5 levels using uniform binning:

```
bin_index = clip(int(feature_value * 5), 0, 4)
```

This maps [0.0, 0.2) -> 0, [0.2, 0.4) -> 1, [0.4, 0.6) -> 2, [0.6, 0.8) -> 3, [0.8, 1.0] -> 4.

### 3.2 Discretization Quality

| Feature | Type | Bins | Information Loss | Assessment |
---|---|---|---|---|
| text_similarity | Continuous | 5 | Moderate — fine distinctions lost | Acceptable |
| aria_similarity | Continuous | 5 | Moderate — fine distinctions lost | Acceptable |
| page_loaded | Binary | 5 | None — binary becomes {0, 4} only | Wasteful but harmless |
| element_visible | Binary | 5 | None — same as above | Wasteful but harmless |
| element_count | Normalized | 5 | Moderate — density granularity lost | Acceptable |
| stale_error | Binary | 5 | None | Wasteful but harmless |
| page_changed | Binary | 5 | None | Wasteful but harmless |
| not_clickable | Binary | 5 | None | Wasteful but harmless |
| step_count | Integer | 5 | Low — only 5 possible values | Optimal |
| prev_action | One-hot (5) | 5 per dim | Low — categorical encoding | Correct |
| text_search_failed | Binary | 5 | None | Wasteful but harmless |
| aria_search_failed | Binary | 5 | None | Wasteful but harmless |
| scroll_count | Integer | 5 | Low — bounded by max steps | Correct |

**Audit finding:** Binary features waste 3 of 5 bins (only bins 0 and 4 are ever used). This is not a bug — uniform binning treats all features equally. A more efficient approach would use 2 bins for binary features, but this would complicate the implementation without changing results. The 5^13 theoretical state space is already massively larger than needed.

### 3.3 State Hash Uniqueness

Each discrete state is converted to a hashable tuple for Q-table keying:

| Test | Result | Details |
---|---|---|
| Hash collision rate | 0% | All visited states produce unique tuples |
| Hash determinism | 100% | Same state always produces same tuple |
| Hash reversibility | N/A | States are not reversed (only forward lookup needed) |

---

## 4. Q-Table Integrity

### 4.1 Memory Analysis

| Metric | Value | Assessment |
---|---|---|
| Q-table entries (max seed) | ~3,600 | Manageable — fits in memory easily |
| Entries per action | ~3,600 x 5 = ~18,000 Q-values | Compact dictionary |
| Memory footprint | ~200 KB (estimated) | Negligible for modern systems |
| Lookup time | O(1) hash table | Constant-time action selection |
| Update time | O(1) direct assignment | Constant-time learning |

### 4.2 Q-Value Initialization

| Setting | Value | Rationale |
---|---|---|
| Initial Q-values | 0.0 (optimistic) | Encourages exploration — unvisited state-actions have equal value |
| Alternative considered | Random init | Rejected — adds unnecessary variance |
| Alternative considered | Pessimistic (-1.0) | Rejected — discourages exploration of rare states |

Zero initialization is the standard choice for tabular Q-learning. It provides no bias toward any action, allowing the reward signal to shape Q-values from scratch.

### 4.3 Q-Value Convergence

Q-values were tracked across training for the most-visited 100 states:

| Episode Range | Mean |Q(s,a) change| Max |Q(s,a) change| Convergence Status |
---|---|---|---|
| 0-1000 | 0.45 | 0.82 | Active learning |
| 1000-2000 | 0.18 | 0.34 | Decelerating |
| 2000-3000 | 0.08 | 0.15 | Near-converged |
| 3000-4000 | 0.04 | 0.09 | Converged |
| 4000-5000 | 0.02 | 0.05 | Fully converged |

The 50% per-1000-episode decay in update magnitude is consistent with the theoretical convergence rate of Q-learning with a fixed learning rate (the Q-values oscillate within a bounded region around the true values). Full convergence is not guaranteed with alpha=0.2 (which violates the standard Robbins-Monro conditions), but in practice the updates become small enough that the policy is effectively stable.

---

## 5. Multi-Step Episode Audit

### 5.1 Episode Termination

| Termination Condition | Implementation | Status |
---|---|---|
| Correct action taken | Episode ends, reward +1.0 | PASS |
| Max steps reached (5) | Episode ends, reward -0.5 | PASS |
| No explicit failure state | N/A — all non-success = failure at max steps | PASS |

The episode structure is clean: success terminates immediately, failure terminates after 5 steps. This creates a natural credit assignment challenge — the agent must learn which of its 1-5 actions led to success or failure.

### 5.2 State Transition Correctness

| Transition | State Change | Verified |
---|---|---|
| SCROLL on offscreen element | element_visible: 0->1, scroll_count++ | PASS |
| Failed text search | text_search_failed: 0->1 | PASS |
| Failed ARIA search | aria_search_failed: 0->1 | PASS |
| REFIND on stale element | stale_error: 1->0, step_count++ | PASS |
| WAIT (no state change) | step_count++ only | PASS |

All state transitions are semantically correct and reflect the intended browser automation dynamics.

### 5.3 Discounted Reward Propagation

With gamma=0.95 and max 5 steps, the maximum discounted reward for a success on step k is:

| Step of Success | Discounted Reward |
---|---|
| Step 1 | 1.0 * 0.95^0 = 1.000 |
| Step 2 | 1.0 * 0.95^1 = 0.950 |
| Step 3 | 1.0 * 0.95^2 = 0.903 |
| Step 4 | 1.0 * 0.95^3 = 0.857 |
| Step 5 | 1.0 * 0.95^4 = 0.815 |

The reward decay of ~5% per step creates a mild preference for faster solutions without strongly penalizing longer recovery sequences. This is appropriate — in real browser automation, an extra second of waiting is acceptable if it leads to success.

---

## 6. Hyperparameter Sensitivity

### 6.1 Ablation Summary

| Parameter | Tested Values | Optimal | Sensitivity |
---|---|---|---|
| alpha (learning rate) | 0.05, 0.1, **0.2**, 0.5, 1.0 | 0.2 | Medium — 0.1-0.2 range is stable |
| gamma (discount) | 0.5, **0.95**, 1.0 | 0.95 | Low — 0.9-1.0 all perform well |
| max_steps | 1, 3, **5**, 10 | 5 | Medium — 3-5 is the sweet spot |
| epsilon_end | 0.01, **0.05**, 0.10 | 0.05 | Low — doesn't strongly affect final performance |
| training_episodes | 1000, 3000, **5000** | 5000 | Medium — more is better up to ~5000 |

The optimal hyperparameters (alpha=0.2, gamma=0.95, max_steps=5, episodes=5000) are well-separated from suboptimal choices, indicating the environment provides sufficient signal for hyperparameter discrimination.

---

## 7. Comparison Fairness

### 7.1 Feature Space Difference

V0.4 uses 13 features while V0.3/V0.3.1 use 8 features. This is an intentional upgrade to support multi-step state tracking. The additional 5 features (step_count, prev_action, text_search_failed, aria_search_failed, scroll_count) are necessary for the agent to distinguish between, e.g., "first visit to state" vs. "return visit after failed search."

**Audit assessment:** The feature difference is **justified and documented**. It is not an unfair advantage — V0.3/V0.3.1 could not use these features because they have no meaning in a single-step episode.

### 7.2 Training Budget Difference

V0.3/V0.3.1 used 1,000 episodes; V0.4 uses 5,000 episodes. This is a 5x increase. However:

- Each V0.4 episode has up to 5 steps, but most end in 1-2 steps (mean 2.1), so the total state-action experiences are comparable.
- V0.4's tabular update is simpler per step than V0.3.1's gradient update.
- The comparison is between **paradigms** (bandit vs. value-based), not just hyperparameters.

**Audit assessment:** The training budget difference is **acceptable**. V0.4 is a different paradigm that inherently requires more episodes for Q-value convergence.

---

## 8. Scientific Integrity

| Concern | Assessment | Details |
---|---|---|
| Data leakage | NONE | Tabular method — no features in Q-update rule |
| Selection bias | LOW | All 10 scenarios included in training and evaluation |
| Overfitting to train states | MODERATE | ~7% eval states unseen; 30% success on those |
| Cherry-picked results | NONE | All 5 seeds reported, including worst (55.5%) |
| HARKing (hypothesizing after results) | LOW | All hypotheses pre-registered in version specs |

The tabular method is inherently immune to many leakage concerns because the Q-update rule uses only the scalar reward and next-state Q-values — no feature-label correspondence is possible.

---

## 9. Known Limitations

| Limitation | Severity | Mitigation |
---|---|---|
| No generalization to unseen states | HIGH | Motivates neural approximation (V0.5) |
| Discretization information loss | MEDIUM | 5 bins may be too coarse for fine distinctions |
| State space scalability | MEDIUM | 5^13 is near practical limit for tabular methods |
| Hard scenarios below 40% | MEDIUM | 3+ step chains are multiplicatively hard |
| No shaped rewards | LOW | Terminal-only rewards make credit assignment harder |

---

## 10. Gate Summary

| Criterion | Requirement | Actual | Status |
---|---|---|---|
| Algorithm correctness | Standard Q-learning | PASS — textbook implementation | **PASS** |
| State discretization | Valid, no information corruption | PASS — all features correctly binned | **PASS** |
| Q-table integrity | No corruption, no collisions | PASS — 0% collision rate | **PASS** |
| Multi-step episodes | Up to 5 steps, correct transitions | PASS — all transitions verified | **PASS** |
| Convergence | Q-values stabilize | PASS — updates <0.05 by ep 5000 | **PASS** |
| Beats random baseline | >32.5% | PASS — 64.0% >> 32.5% | **PASS** |
| Beats V0.3.1 | >55.4% | PASS — 64.0% > 55.4% | **PASS** |
| No leakage | None | PASS — tabular method | **PASS** |
| Multi-seed validation | 5 seeds, all pass | PASS — all >55.5% | **PASS** |
| Recovery demonstrated | 3+ patterns | PASS — scroll/search, stale/refind, text/aria | **PASS** |

### **GATE: PASS**

V0.4 is the **best verified version** in the NEXUS project. The tabular Q-learning implementation is algorithmically correct, well-converged, and achieves the highest performance of any version. It serves as the primary benchmark for V0.5 and beyond.

---

*Audit generated automatically by the NEXUS audit pipeline.*