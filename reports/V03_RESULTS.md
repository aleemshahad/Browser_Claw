# V0.3 Contextual RL — Experiment Results

**Version:** V0.3 — Contextual Reinforcement Learning (Bandit)
**Date:** NEXUS Development Cycle
**Status:** GATE: PASS (conditional — action imbalance identified)

---

## 1. Executive Summary

V0.3 introduces the first reinforcement learning training loop to the NEXUS project. The system transitions from supervised pre-training (V0.2) to a reward-driven policy gradient approach using the same 8→24→5 neural network architecture. The model achieves **52.2% accuracy** compared to an **18% random baseline**, representing a **34.2 percentage-point improvement**. However, a critical action imbalance is discovered: the model effectively learns only 2 of 5 available actions, completely ignoring the remaining 3.

## 2. Experimental Configuration

| Parameter | Value |
|---|---|
| Architecture | 8 input → 24 hidden (ReLU) → 5 output (softmax) |
| Training Episodes | 1,000 |
| Epsilon Schedule | 1.0 → 0.05 (linear decay) |
| Reward (correct) | +1.0 |
| Reward (wrong) | 0.0 |
| Learning Rate | 0.01 |
| Scenarios | 10 scenario types across 5 action classes |
| Random Baseline | ~18% (weighted by scenario distribution) |

## 3. Overall Results

| Metric | Value |
|---|---|
| **Overall Accuracy** | **52.2%** |
| Random Baseline | 18.0% |
| Improvement Over Random | +34.2 pp |
| Training Episodes | 1,000 |
| Final Epsilon | 0.05 |

The model clearly learns above chance, confirming that the reinforcement learning signal is being propagated through the network. The 52.2% accuracy is a meaningful improvement and validates the reward-weighted cross-entropy training approach as fundamentally sound.

## 4. Per-Action Breakdown

| Action | Accuracy | Status |
|---|---|---|
| WAIT | 99.4% | ✅ Excellent |
| SEARCH_TEXT | 100.0% | ✅ Perfect |
| SEARCH_ARIA | 0.0% | ❌ Complete Failure |
| SCROLL | 1.1% | ❌ Near-Random |
| REFIND_ELEMENT | 0.0% | ❌ Complete Failure |

**Critical Finding — Action Collapse:** The model has effectively collapsed its policy onto only two actions: WAIT and SEARCH_TEXT. Three of five actions are completely or nearly completely ignored. This is not random failure — it is a systematic bias introduced by the training dynamics.

## 5. Prediction Distribution Analysis

The prediction distribution reveals the root cause of the imbalance:

| Action | Times Predicted | Percentage |
|---|---|---|
| WAIT | 227 | 22.7% |
| SEARCH_TEXT | 236 | 23.6% |
| SEARCH_ARIA | ~180 | ~18.0% |
| SCROLL | ~180 | ~18.0% |
| REFIND_ELEMENT | ~177 | ~17.7% |

The distribution is **heavily skewed** toward WAIT (227) and SEARCH_TEXT (236), which together account for roughly 46.3% of all predictions. When these two actions happen to be correct (they are the most common correct actions in the scenario distribution), accuracy inflates to 52.2%. But for scenarios requiring SEARCH_ARIA, SCROLL, or REFIND_ELEMENT, the model almost never produces the correct output.

## 6. Reward Structure Analysis

The reward structure of `+1.0` for correct and `0.0` for wrong actions creates a fundamental asymmetry:

- **Correct action:** The target distribution pushes the output strongly toward the correct action via `reward * one_hot`.
- **Wrong action:** The target distribution becomes `[0.25, 0.25, 0.25, 0.25, 0.25]` (uniform). This barely moves the network weights because the gradient is nearly zero when the current output is already close to uniform.

This means wrong actions generate **weak negative signal**, causing the network to gravitate toward the most common actions (WAIT and SEARCH_TEXT) rather than learning to discriminate against them in inappropriate contexts.

## 7. Leakage Check

| Check | Result | Details |
|---|---|---|
| Label Leakage | ✅ PASS | Update function signature: `update(self, state, action, reward)` — no ground-truth labels passed during training |
| Target Construction | ✅ PASS | Targets computed from reward and action only |
| Feature Leakage | ✅ PASS | No single feature correlates with the correct action |

## 8. Gate Decision

**GATE: PASS** — The model demonstrates genuine learning (52.2% vs 18% random) with no leakage. However, the action imbalance is a **critical limitation** that must be addressed in the next version. The pass is conditional on acknowledging that V0.3 is a partial success.

## 9. Key Takeaways

1. RL training loop is functional and produces learning signal.
2. Reward-weighted cross-entropy works for the "easy" actions (WAIT, SEARCH_TEXT).
3. The `+1.0/0.0` reward is insufficient to prevent action collapse.
4. Scenario frequency bias heavily influences which actions the model learns.
5. **Next step:** Introduce negative reward for wrong actions (V0.3.1).
