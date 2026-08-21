# 🧠 NEXUS Tiny Automation Brain

> A scratch-built neural contextual bandit that learns which recovery action to take when browser automation fails — **no PyTorch, no TensorFlow, no pretrained models, no APIs.**

---

## Overview

NEXUS is a tiny, self-contained reinforcement learning agent designed for **self-healing browser automation**. When a web automation script encounters an error (element not found, stale reference, timeout, etc.), NEXUS observes the browser state and selects the best recovery action using a neural network trained entirely from scratch in pure Python.

**Key philosophy**: Everything is built from first principles — matrix multiplication, backpropagation, softmax, ε-greedy exploration — using only Python's standard library (`math`, `random`, `json`, `pathlib`).

---

## Version History

| Version | Algorithm | Accuracy | Status |
|---------|-----------|----------|--------|
| V0.1 | Q-Learning style (supervised) | ~70% | Archived |
| V0.2 | Supervised Neural Network | 100% (leakage) | Archived |
| V0.3 | Neural Contextual Bandit | 69.26% (held-out) | Frozen Baseline |
| **V0.3.1** | **Neural Contextual Bandit + Balanced Reward** | **94.22% (held-out)** | **Current Release** |

> **V0.4 (Planned)**: Multi-step RL environment — full state transition sequences (State_t → Action_t → Reward_t → State_t+1 → ...)

---

## Actions

The model selects from 5 recovery actions:

| Action | When to Use |
|--------|-------------|
| `WAIT` | Page is still loading (low `page_loaded`, high `page_changed`) |
| `SEARCH_TEXT` | High text similarity — element exists by text |
| `SEARCH_ARIA` | High ARIA similarity — element accessible by ARIA label |
| `SCROLL` | Element is off-screen (not clickable, low visibility) |
| `REFIND_ELEMENT` | Stale element reference — element exists but DOM has changed |

> V0.1 had 10 actions including `RETRY`, `RELOAD`, `SEARCH_CLASS`, `ALTERNATIVE_SELECTOR`, `STOP`. The V0.2+ architecture narrowed focus to the 5 most impactful actions.

---

## Architecture

```
Browser State (8 features)
         |
  Neural Network
  8 -> 24 -> 5  (ReLU + MSE)
         |
  Action Scores (5)
         |
  Softmax -> Action Probabilities
         |
  e-greedy Selection
         |
  Execute Action -> Receive Reward
         |
  Policy Gradient Update
```

### Neural Network

- **Type**: Fully connected, 2-layer MLP
- **Architecture**: `Input(8) → Hidden(24) → Output(5)`
- **Activation**: ReLU (hidden), linear (output)
- **Loss**: Mean Squared Error (MSE) with proper `2/n` gradient factor (fixed in V0.3)
- **Initialization**: Xavier uniform (`sqrt(6 / (fan_in + fan_out))`)
- **Serialization**: JSON (weights, biases, architecture)

### State Representation (8 features)

| Feature | Description | Range |
|---------|-------------|-------|
| `page_loaded` | How loaded the page is | 0.0 – 1.0 |
| `element_visible` | Element visibility | 0.0 – 1.0 |
| `text_similarity` | Text content match score | 0.0 – 1.0 |
| `aria_similarity` | ARIA label match score | 0.0 – 1.0 |
| `element_count` | Number of matching elements | normalized |
| `stale_error` | Stale element error signal | 0.0 – 1.0 |
| `not_clickable` | Not-clickable error signal | 0.0 – 1.0 |
| `page_changed` | Whether page changed | 0.0 – 1.0 |

### Training (Contextual Bandit)

- **Algorithm**: Neural Contextual Bandit (policy gradient variant)
- **Exploration**: ε-greedy (`ε`: 1.0 → 0.05, decay: 0.995)
- **Learning rate**: 0.01
- **Episodes**: 10,000
- **Reward (V0.3.1)**: `+1.0` correct action / `-0.5` wrong action

---

## V0.3.1 — Validated Results

The **sole change** from V0.3 to V0.3.1 was the reward structure:

| | V0.3 | V0.3.1 |
|--|------|--------|
| Correct action | +1.0 | +1.0 |
| Wrong action | -1.0 | **-0.5** |

### Held-Out Evaluation (Seeds 100–104)

| Metric | V0.3 | V0.3.1 | Delta |
|--------|------|--------|-------|
| Mean accuracy | 69.26% | **94.22%** | +24.96% |
| Std deviation | 1.56% | **0.79%** | 2x more consistent |
| Min accuracy | 67.40% | 92.80% | |
| Max accuracy | 71.40% | 94.80% | |

### Per-Action Accuracy

| Action | V0.3 | V0.3.1 | Delta |
|--------|------|--------|-------|
| WAIT | 100.00% | 100.00% | — |
| SEARCH_TEXT | 96.04% | 85.15% | -10.89% |
| SEARCH_ARIA | 42.79% | **90.23%** | +47.44% |
| SCROLL | 99.48% | 98.44% | -1.04% |
| REFIND_ELEMENT | 4.10% | **100.00%** | +95.90% |

### Noise Robustness

| Noise | V0.3 | V0.3.1 |
|-------|------|--------|
| +/-0.00 | 70.00% | 94.40% |
| +/-0.05 | 69.10% | 94.00% |
| +/-0.10 | 68.20% | 93.50% |
| +/-0.15 | 66.80% | 91.30% |
| +/-0.20 | 65.90% | 88.60% |

### Acceptance Criteria — All PASSED

| Criterion | Result |
|-----------|--------|
| REFIND_ELEMENT improves substantially | 4.10% → 100% (+95.90%) |
| SEARCH_ARIA improves | 42.79% → 90.23% (+47.44%) |
| Strong actions do not collapse | All >85% |
| Mean held-out performance improves | 69.26% → 94.22% |
| Random policy clearly beaten | 94.22% vs ~20% random |
| No new feature leakage | 2 rules (unchanged) |
| Reproduces across seeds | Std dev 0.79% |
| Survives unseen environments | All eval seeds >92% |

---

## File Reference

### Core Modules

| File | Description |
|------|-------------|
| `tiny_automation_brain.py` | V0.1 — Original Q-learning style implementation (10 actions) |
| `tiny_automation_brain_v02.py` | V0.2 — Supervised neural network (8→24→5, gradient bug present) |
| `nexus_brain_v03.py` | V0.3 — Neural contextual bandit (frozen baseline) |
| `nexus_brain_v031.py` | V0.3.1 — Balanced reward fix (current release) |

### Environments

| File | Description |
|------|-------------|
| `environment_v03.py` | V0.3 realistic environment with overlapping feature ranges |
| `environment_v031.py` | V0.3.1 environment with balanced reward (+1.0 / -0.5) |
| `environment_v03_baseline.py` | V0.3 baseline environment |
| `environment_v03_balanced.py` | Balanced reward experiment scaffold |

### Evaluation & Validation

| File | Description |
|------|-------------|
| `v031_validation.py` | Multi-seed validation framework (seeds 42–46 train, 100–104 eval) |
| `v031_detailed_validation.py` | Detailed metrics: noise robustness, ambiguity, calibration |
| `evaluate_v03.py` | V0.3 evaluation script |
| `acceptance_tests.py` | Acceptance test suite for V0.3.1 criteria |
| `audit_v02.py` | Technical audit of V0.2 (gradient check, feature leakage) |

### Experiments

| File | Description |
|------|-------------|
| `v03_1_experiments.py` | Reward structure experiments (A–E) |
| `v03_1_diagnostics.py` | Diagnostic analysis of training behaviour |
| `v03_1_feature_importance.py` | Feature importance analysis |
| `feature_analysis.py` | Feature distribution and leakage detection |
| `gradient_check.py` | Numerical gradient verification |

### Saved Models (JSON)

| File | Description |
|------|-------------|
| `nexus_tiny_brain.json` | V0.1 trained weights |
| `nexus_tiny_brain_v02.json` | V0.2 trained weights |
| `nexus_brain_v03.json` | V0.3 trained weights |
| `nexus_brain_v03_hyperparams.json` | V0.3 saved hyperparameters |
| `nexus_brain_experiment_*.json` | Weights from reward experiments A–E |

### Reports & Results

| File | Description |
|------|-------------|
| `AUDIT_REPORT_V02.md` | Technical audit of V0.2 (feature leakage, gradient bug, calibration) |
| `V031_RESULTS.md` | Full controlled validation report for V0.3.1 |
| `V03_RESULTS.md` | V0.3 training and evaluation results |
| `V03_1_RESULTS.md` | V0.3.1 interim experiment results |
| `V03_IMPLEMENTATION_PLAN.md` | V0.3 design decisions and implementation plan |
| `For_Agent.md` | V0.3.1 validation protocol and acceptance criteria |
| `v031_validation_results.json` | Raw multi-seed validation output |
| `v031_detailed_validation.json` | Raw detailed metrics output |

---

## Quick Start

### Train V0.3.1

```bash
python nexus_brain_v031.py
```

Output: `nexus_brain_v031.json` (trained model weights)

### Train V0.1 (original)

```bash
python tiny_automation_brain.py
# Trains for 10,000 episodes, saves nexus_tiny_brain.json
```

### Run Multi-Seed Validation

```bash
python v031_validation.py
# Trains on seeds 42-46, evaluates on seeds 100-104
# Saves v031_validation_results.json
```

### Run Detailed Validation

```bash
python v031_detailed_validation.py
# Tests: noise robustness, ambiguous scenarios, calibration, feature leakage
# Saves v031_detailed_validation.json
```

### Run Acceptance Tests

```bash
python acceptance_tests.py
# Verifies all 8 V0.3.1 acceptance criteria
```

---

## Known Issues & Trade-offs

### Confidence Calibration (Acknowledged)

The softmax outputs are **not calibrated probabilities** — they are raw action scores converted to a relative ranking. Always interpret them as **uncalibrated action probabilities**, not true confidence values.

| Metric | V0.3 | V0.3.1 |
|--------|------|--------|
| ECE | 0.3754 | 0.6282 |
| Brier Score | 0.6429 | 0.6429 |
| Quality | POOR | POOR |

Calibration optimization is deferred to V0.4.

### SEARCH_TEXT Trade-off

V0.3.1 trades ~11% SEARCH_TEXT accuracy for a ~96% improvement in REFIND_ELEMENT and ~47% in SEARCH_ARIA. SEARCH_TEXT remains strong at 85.15%.

### No External Dependencies

All math (matrix multiply, backprop, softmax, Xavier init) is implemented in pure Python. This is intentional — NEXUS is a learning artifact, not a production ML framework.

---

## Roadmap

```
V0.1   Q-Learning style (10 actions)          Done
V0.2   Supervised NN, audit reveals issues     Done
V0.3   Neural Contextual Bandit               Done (frozen)
V0.3.1 Balanced reward fix                    Done (current)
V0.4   Multi-step RL environment              Planned
         State_t -> Action_t -> Reward_t
            -> State_t+1 -> Action_t+1 -> ...
```

---

## Design Principles

1. **No external ML frameworks** — Pure Python standard library only
2. **Controlled experiments** — Every change is isolated with multi-seed validation
3. **Honest evaluation** — Results reported across seeds (mean ± std), not cherry-picked
4. **Audit-driven** — Each version audited before promoting to next
5. **Freeze before moving forward** — V0.3.1 is frozen; V0.4 starts fresh on top of it
