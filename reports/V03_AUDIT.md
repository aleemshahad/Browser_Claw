# V0.3 Contextual RL — Technical Audit

**Version:** V0.3
**Audit Type:** Architecture, Training Dynamics, Leakage Verification
**Auditor:** NEXUS Automated Audit Pipeline
**Status:** Audit Complete — Issues Identified

---

## 1. Scope

This audit covers the V0.3 contextual reinforcement learning implementation, including:
- Network architecture correctness
- Training loop integrity and reward signal propagation
- Label leakage verification
- Action collapse root cause analysis
- Target distribution construction

---

## 2. Architecture Verification

**Confirmed Architecture:**
```
Input (8 features) → Dense(24, ReLU) → Dense(5, Softmax) → Action Probabilities
```

| Component | Specification | Status |
|---|---|---|
| Input Layer | 8 features (normalized state vector) | ✅ Correct |
| Hidden Layer | 24 neurons, ReLU activation | ✅ Correct |
| Output Layer | 5 neurons, softmax activation | ✅ Correct |
| Weight Initialization | Not specified (defaults) | ⚠️ Noted |
| Total Parameters | 8×24 + 24 + 24×5 + 5 = 341 | ✅ Matches V0.2 |

The architecture is identical to V0.2 (the supervised learning version). This is intentional — V0.3 uses the same network but replaces supervised cross-entropy with reward-weighted cross-entropy. The architectural consistency allows direct comparison of learning paradigms.

---

## 3. Label Leakage Verification

**Result: ✅ PASS — No Label Leakage Detected**

The `update` method signature was verified:
```python
def update(self, state, action, reward):
    # ... constructs target from action and reward only
    # ... no access to ground-truth labels
```

**Detailed findings:**
- No ground-truth label is passed to the update function during RL training.
- The target distribution is computed as: `target = reward * one_hot(action) + (1 - reward) * uniform(5)`
- The only inputs to the learning step are `state`, `action`, and `reward`.
- The environment's internal scenario type is never exposed to the agent.

**Conclusion:** The RL agent has no information advantage. All learning comes from the scalar reward signal alone.

---

## 4. Target Distribution Analysis (Critical Finding)

This is the most important finding of the audit.

### Correct Action (reward = 1.0)
```python
target = 1.0 * [0, 1, 0, 0, 0] + 0.0 * [0.2, 0.2, 0.2, 0.2, 0.2]
       = [0.0, 1.0, 0.0, 0.0, 0.0]  # Strong push toward action
```
The gradient is large and directional. The network receives a clear learning signal.

### Wrong Action (reward = 0.0)
```python
target = 0.0 * [0, 1, 0, 0, 0] + 1.0 * [0.2, 0.2, 0.2, 0.2, 0.2]
       = [0.2, 0.2, 0.2, 0.2, 0.2]  # Uniform — barely moves weights
```
**This is the problem.** When the agent takes a wrong action, the target becomes a uniform distribution. If the network's current output is already near-uniform (which it is early in training), the gradient from this target is nearly zero. The network receives almost no signal to *avoid* the wrong action.

### Quantified Impact

Consider a network outputting `[0.25, 0.30, 0.20, 0.15, 0.10]` for a state where action 2 (SEARCH_ARIA) was wrong:

- Target: `[0.20, 0.20, 0.20, 0.20, 0.20]`
- The gradient pushes the output toward 0.20 for all actions.
- The net effect on the argmax (action 1 at 0.30) is a *tiny* reduction.
- Compare to a correct action signal: target `[0, 0, 1, 0, 0]` would create a massive gradient.

**The asymmetry is approximately 5:1 in gradient magnitude** between correct and wrong signals, depending on the current output distribution.

---

## 5. Action Collapse Root Cause

The action collapse to WAIT and SEARCH_TEXT is explained by three converging factors:

### Factor 1: Scenario Frequency Bias
WAIT and SEARCH_TEXT are the correct actions for the most common scenario types in the training distribution. The agent encounters these scenarios more frequently, generating more positive reward signal for those actions.

### Factor 2: Weak Negative Signal (Primary Cause)
As analyzed in Section 4, wrong actions produce near-zero gradients due to the uniform target distribution. The network cannot learn to *suppress* WAIT and SEARCH_TEXT in contexts where they are wrong.

### Factor 3: Softmax Competition
With 5 actions and softmax normalization, when WAIT and SEARCH_TEXT receive frequent positive updates, their logits grow. The softmax then *further suppresses* the less-updated actions (SEARCH_ARIA, SCROLL, REFIND_ELEMENT), creating a positive feedback loop.

---

## 6. Known Limitations (Documented)

| Limitation | Severity | Description |
|---|---|---|
| Action collapse | **HIGH** | 3/5 actions at 0-1% accuracy |
| Single-step only | MEDIUM | No multi-step planning or recovery |
| No exploration bonus | LOW | Standard epsilon-greedy without intrinsic motivation |
| Reward sparsity | MEDIUM | Binary 0/1 reward provides no gradient magnitude signal |
| No replay | LOW | Each experience used once, no replay buffer |

---

## 7. Fix Recommendation

**Primary Fix: Negative Reward**

Change the reward structure from `+1.0 / 0.0` to `+1.0 / -0.5`. This ensures:
```python
# Wrong action with reward = -0.5
target = -0.5 * [0, 1, 0, 0, 0] + 1.5 * [0.2, 0.2, 0.2, 0.2, 0.2]
       = [0.3, -0.1, 0.3, 0.3, 0.3]  # Active suppression of wrong action
```

The negative component at the taken action position creates a genuine *push away* signal. This is the planned fix for V0.3.1.

**Secondary Fixes (for future versions):**
- Introduce experience replay for sample efficiency
- Add entropy regularization to prevent premature collapse
- Consider multi-step returns for sequential scenarios

---

## 8. Audit Conclusion

The V0.3 implementation is **architecturally correct** and **leakage-free**. The action collapse is a direct, mathematically traceable consequence of the `+1.0/0.0` reward structure combined with reward-weighted cross-entropy target construction. The fix is straightforward: introduce negative reward for wrong actions. V0.3 serves as a valid proof-of-concept that RL training works, while clearly identifying the reward structure as the primary bottleneck.

**Audit Status: ✅ PASSED** (with documented action items for V0.3.1)
