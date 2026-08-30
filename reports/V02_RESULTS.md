# NEXUS V0.2 — Results Report

**Date:** 2025-01-09  
**Version:** V0.2  
**Status:** ✅ GATE PASS  

---

## 1. Architecture

| Parameter | Value |
|---|---|
| Input dimension | 8 |
| Hidden layer | 24 units, ReLU activation |
| Output layer | 5 units, Softmax activation |
| Total parameters | **341** (192 W1 + 24 b1 + 120 W2 + 5 b2) |

```
Input (8) ──► Dense(24, ReLU) ──► Dense(5, Softmax) ──► Action
```

---

## 2. Training Configuration

| Hyperparameter | Value |
|---|---|
| Epochs | 500 |
| Learning rate | 0.01 |
| Batch size | 32 |
| Gaussian noise (σ) | 0.15 |
| Training samples | 800 |
| Test samples | 200 |
| Total dataset | 1 000 |
| Optimizer | SGD with mini-batch |
| Loss function | Categorical cross-entropy |
| Weight init | He normal |

---

## 3. Final Accuracy

| Metric | Value |
|---|---|
| Training accuracy | **98.0%** |
| Evaluation (test) accuracy | **98.4%** |

The evaluation accuracy marginally exceeds the training accuracy, indicating **no overfitting** and strong generalisation from the noisy training regime.

---

## 4. Per-Action Accuracy

| # | Action | Accuracy |
|---|---|---|
| 0 | `WAIT` | **100.0%** |
| 1 | `SEARCH_TEXT` | **96.3%** |
| 2 | `SEARCH_ARIA` | **96.0%** |
| 3 | `SCROLL` | **99.0%** |
| 4 | `REFIND_ELEMENT` | **100.0%** |

> **Observation:** `SEARCH_TEXT` and `SEARCH_ARIA` share overlapping feature patterns (both are search-oriented actions), making them the most confusable pair. `WAIT` and `REFIND_ELEMENT` have distinct signatures and achieve perfect classification.

---

## 5. Gradient Check

Numerical gradient verification against analytical backpropagation (ε = 1e-5):

| Parameter | Max Absolute Error | Verdict |
|---|---|---|
| W1 (8×24) | 1.25e-07 | ✅ PASS |
| b1 (24) | 2.06e-08 | ✅ PASS |
| W2 (24×5) | 2.36e-08 | ✅ PASS |
| b2 (5) | 1.55e-10 | ✅ PASS |

**Overall: ALL PASS** — backpropagation implementation is mathematically correct to at least 7 decimal places.

---

## 6. Noise Robustness

Test accuracy at various inference-time noise levels (Gaussian σ):

| Noise σ | Test Accuracy |
|---|---|
| 0.00 | **100.0%** |
| 0.05 | **100.0%** |
| 0.10 | **99.5%** |
| 0.15 | **98.5%** |
| 0.20 | **92.5%** |
| 0.30 | **79.0%** |

> The model is robust up to σ = 0.15 (matching training noise), with graceful degradation beyond that threshold. At the training noise level the model retains 98.5% accuracy — confirming effective noise regularisation.

---

## 7. Inference Latency

| Metric | Value |
|---|---|
| Single forward pass | **0.015 ms** |
| Throughput (approx.) | ~66 700 inferences/sec |

The 341-parameter model is lightweight enough for real-time browser automation decision-making with negligible overhead.

---

## 8. Gate Decision

| Criterion | Status |
|---|---|
| Test accuracy ≥ 95% | ✅ 98.4% |
| Gradient check all pass | ✅ ALL PASS |
| Noise robustness at σ=0.15 ≥ 95% | ✅ 98.5% |
| Inference < 1 ms | ✅ 0.015 ms |

### **GATE: ✅ PASS**

V0.2 meets all quality gates and is approved for integration into the NEXUS automation pipeline.

---

*Report generated automatically by the NEXUS evaluation harness.*
