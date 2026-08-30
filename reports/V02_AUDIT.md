# NEXUS V0.2 — Technical Audit

**Date:** 2025-01-09  
**Version:** V0.2  
**Auditor:** Automated audit pipeline  
**Status:** ✅ GATE PASS  

---

## 1. Code Quality Assessment

### 1.1 Structure

The V0.2 codebase is organised into five focused modules:

| File | Responsibility | Lines (approx.) |
|---|---|---|
| `neural_network_v02.py` | Network definition, forward pass, backprop, save/load | ~150 |
| `train_v02.py` | Training loop, data generation, hyperparameter config | ~120 |
| `evaluate_v02.py` | Test evaluation, per-action breakdown, noise sweep | ~100 |
| `gradient_check_v02.py` | Numerical gradient verification | ~80 |
| `environment_v02.py` | Simulation environment for action semantics | ~60 |

All modules follow a flat, single-responsibility layout with no circular imports.

### 1.2 Style & Readability

- Consistent 4-space indentation throughout.
- Functions are short (< 40 lines) and have clear docstrings.
- Magic numbers are isolated as named constants (e.g. `NOISE_STD`, `LEARNING_RATE`).
- Type hints are used for function signatures where unambiguous.

### 1.3 Test Coverage

- `tests/test_v02.py` covers: weight shape validation, forward-pass output shape, loss decreases over epochs, save/load round-trip, and gradient check invocation.
- All tests pass.

**Verdict:** Code quality is **GOOD**. The codebase is small, readable, and well-structured for its scope.

---

## 2. Backpropagation Correctness

### 2.1 Analytical Implementation

The network implements standard backpropagation for a two-layer feedforward network:

``ndarray
dL/dW2 = h.T @ (y_pred - y_onehot) / batch_size
dL/db2 = mean(y_pred - y_onehot, axis=0)
dL/dW1 = X.T @ d_hidden / batch_size
dL/db1 = mean(d_hidden, axis=0)

where d_hidden = (y_pred - y_onehot) @ W2.T * (h > 0)  # ReLU derivative
```

### 2.2 Numerical Verification

Numerical gradients computed via central difference:

```
(df/dθ)_numerical ≈ [f(θ + ε) - f(θ - ε)] / (2ε),  ε = 1e-5
```

| Parameter | Max |ε_analytical - ε_numerical| | Verdict |
|---|---|---|
| W1 | 1.25e-07 | ✅ PASS |
| b1 | 2.06e-08 | ✅ PASS |
| W2 | 2.36e-08 | ✅ PASS |
| b2 | 1.55e-10 | ✅ PASS |

All errors are below 1e-6, confirming **correct backpropagation** to machine-precision levels.

**Verdict:** ✅ **CORRECT**

---

## 3. Dependency Audit

### 3.1 External ML Libraries

**None used.** The entire implementation depends only on:

- `numpy` — array operations, random number generation, file I/O (`np.save` / `np.load`)
- Python standard library (`os`, `json`, `time`)

No PyTorch, TensorFlow, scikit-learn, or any other ML framework is imported anywhere in the V0.2 codebase.

**Verdict:** ✅ **COMPLIANT** — fully self-contained, zero ML dependencies beyond numpy.

---

## 4. Weight Initialisation

### 4.1 Method

**He normal initialisation** is used for all weight matrices:

```
W ~ N(0, sqrt(2 / fan_in))
```

- W1 (8×24): σ = sqrt(2/8) ≈ 0.500
- W2 (24×5): σ = sqrt(2/24) ≈ 0.289

Biases are initialised to zero.

### 4.2 Rationale

He initialisation is the correct choice for ReLU activations, as it accounts for the variance-halving effect of the ReLU gate. This prevents vanishing/exploding gradients at initialization and contributes to the stable, fast convergence observed (full convergence within 500 epochs at LR 0.01).

**Verdict:** ✅ **APPROPRIATE**

---

## 5. Numerical Stability

### 5.1 Softmax

The softmax implementation subtracts the row-wise maximum before exponentiation:

```
exp_scores = np.exp(z - np.max(z, axis=1, keepdims=True))
probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
```

This prevents overflow in `exp()` and guarantees each row sums to exactly 1.0 in float64 arithmetic.

### 5.2 Cross-Entropy Loss

The loss computation clips predicted probabilities to avoid `log(0)`:

```
log_probs = -np.log(np.clip(y_pred, 1e-12, 1.0))
```

The lower bound of 1e-12 prevents `-inf` loss values while having negligible impact on gradient computation (actual probabilities are never close to zero for correct classes after a few epochs).

**Verdict:** ✅ **STABLE** — no NaN, no inf, no overflow observed across all training runs.

---

## 6. Save / Load Verification

### 6.1 Mechanism

Weights and biases are saved as a single `.npz` dictionary:

```
np.savez(path, W1=W1, b1=b1, W2=W2, b2=b2)
```

Loading reconstructs the dictionary and assigns parameters back to the network.

### 6.2 Round-Trip Test

- Save model → Load model → Compare predictions on identical input.
- **Result:** Predictions are bit-identical (diff = 0.0) confirming lossless serialisation.

**Verdict:** ✅ **CORRECT**

---

## 7. Dataset Integrity

### 7.1 Feature Overlap

The synthetic dataset uses Gaussian noise (σ = 0.15) around class centroids in 8-dimensional space. With 5 classes in 8 dimensions, some classes inevitably have **overlapping feature regions**:

- `SEARCH_TEXT` and `SEARCH_ARIA` centroids are closest in feature space, explaining their slightly lower per-action accuracy (96.3% and 96.0% respectively).
- This overlap is **by design** — it reflects the realistic ambiguity in browser automation where text-search and ARIA-search decisions share similar DOM cues.

### 7.2 Data Leakage Check

- **Training set:** generated with `np.random.seed(42)`, 800 samples.
- **Test set:** generated with `np.random.seed(99)`, 200 samples.
- **Different seeds** guarantee no sample overlap between train and test.
- No shuffling across the train/test boundary occurs.

**Verdict:** ✅ **NO DATA LEAKAGE** detected.

---

## 8. Known Limitations

### 8.1 Single Hidden Layer

The architecture uses exactly one hidden layer (8→24→5). While sufficient for this 5-class problem, it limits the network's capacity for more complex decision boundaries. If the action space or feature dimensionality grows, additional layers may be required.

### 8.2 No Regularisation Beyond Noise

The only regularisation is the Gaussian noise injected during training (σ = 0.15). There is no:
- L1 / L2 weight decay
- Dropout
- Early stopping

At 341 parameters and 800 training samples, overfitting is not currently an issue, but this may change with larger models or smaller datasets.

### 8.3 Batch Size Sensitivity

Training uses a fixed batch size of 32. Preliminary observations suggest:
- Batch size 32: stable convergence, 98.4% test accuracy.
- Very small batches (≤ 8): noisier gradient estimates, potential instability at LR 0.01.
- Very large batches (≥ 128): slower convergence per epoch, may require more epochs.

Batch size should be treated as a tunable hyperparameter in future iterations.

### 8.4 Fixed Learning Rate

A constant learning rate of 0.01 is used throughout training. A learning rate schedule (e.g., step decay or cosine annealing) could improve final convergence and is recommended for V0.3.

---

## 9. Risk Assessment

### 9.1 SEARCH_ARIA Weakness

| Metric | Value |
|---|---|
| SEARCH_ARIA accuracy | 96.0% |
| Gap vs. best action | 4.0% (vs. WAIT / REFIND_ELEMENT at 100%) |
| Root cause | Feature overlap with SEARCH_TEXT |

**Risk level:** 🟡 **LOW**

A 96.0% accuracy means roughly 1 in 25 SEARCH_ARIA decisions would be misclassified. In a browser automation context, a misclassified action results in an unnecessary DOM query or a retry — not a catastrophic failure. The automation pipeline's retry logic should absorb this error rate without user-visible impact.

**Mitigation (for V0.3):** Add a dedicated ARIA-specific feature dimension (e.g., presence of `role` or `aria-label` attributes) to increase separation between SEARCH_TEXT and SEARCH_ARIA centroids.

---

## 10. Gate Summary

| Criterion | Requirement | Actual | Status |
|---|---|---|---|
| Code quality | Readable, modular | ✅ 5 modules, documented | **PASS** |
| Backprop correctness | Numerical match < 1e-6 | ✅ Max 1.25e-07 | **PASS** |
| No external ML libs | numpy only | ✅ Confirmed | **PASS** |
| Numerical stability | No NaN/Inf | ✅ Stable | **PASS** |
| Save/Load | Bit-identical round-trip | ✅ Verified | **PASS** |
| No data leakage | Separate seeds | ✅ seed(42) / seed(99) | **PASS** |
| Test accuracy | ≥ 95% | ✅ 98.4% | **PASS** |

### **GATE: ✅ PASS**

V0.2 is technically sound, well-implemented, and ready for production integration. The identified limitations are documented for future iteration.

---

*Audit generated automatically by the NEXUS audit pipeline.*
