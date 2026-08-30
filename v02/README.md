# NEXUS V0.2 — Tiny Automation Brain

A minimal two-layer neural network for browser automation action selection. 341 parameters, numpy-only, no external ML dependencies.

---

## Architecture

```
                  ┌──────────────────┐
                  │   Input (8)       │
                  │   DOM features    │
                  └────────┬─────────┘
                           │
                  ┌────────▼─────────┐
                  │   Dense (24)      │
                  │   ReLU            │
                  │   192 + 24 = 216  │
                  └────────┬─────────┘
                           │
                  ┌────────▼─────────┐
                  │   Dense (5)       │
                  │   Softmax         │
                  │   120 + 5 = 125   │
                  └────────┬─────────┘
                           │
            ┌──────────────┼──────────────┐
            │              │              │
     ┌──────▼──────┐ ┌────▼─────┐ ┌─────▼──────┐
     │ WAIT        │ │ SCROLL   │ │ REFIND     │
     │ SEARCH_TEXT │ │ SEARCH_  │ │ _ELEMENT   │
     │             │ │ ARIA     │ │            │
     └─────────────┘ └──────────┘ └────────────┘

     Total parameters: 216 + 125 = 341
```

### Output Actions

| Index | Action | Description |
|---|---|---|
| 0 | `WAIT` | Pause and re-poll the DOM |
| 1 | `SEARCH_TEXT` | Locate element via visible text content |
| 2 | `SEARCH_ARIA` | Locate element via ARIA attributes |
| 3 | `SCROLL` | Scroll the viewport to reveal content |
| 4 | `REFIND_ELEMENT` | Re-query a previously found element |

---

## Components

| File | Description |
|---|---|
| `neural_network_v02.py` | Core network class — forward pass, backpropagation, He initialisation, save/load as `.npz` |
| `train_v02.py` | Training script — synthetic data generation (noise σ=0.15), SGD mini-batch training, loss logging |
| `evaluate_v02.py` | Evaluation script — test accuracy, per-action breakdown, noise robustness sweep, inference latency benchmark |
| `gradient_check_v02.py` | Gradient verification — central-difference numerical gradients vs. analytical backprop (ε=1e-5) |
| `environment_v02.py` | Simulation environment — models DOM states and ground-truth action labels for data generation |
| `tests/test_v02.py` | Unit tests — shape validation, convergence, save/load round-trip, gradient check invocation |

---

## Training Instructions

### Prerequisites

```bash
pip install numpy
```

That is the only dependency.

### Quick Start

```bash
# 1. Train the model (produces model_v02.npz)
cd v02
python train_v02.py

# 2. Run evaluation (requires model_v02.npz)
python evaluate_v02.py

# 3. Verify gradient correctness
python gradient_check_v02.py

# 4. Run tests
python -m pytest tests/test_v02.py -v
```

### Training Hyperparameters

All hyperparameters are defined as constants at the top of `train_v02.py`:

| Parameter | Default | Description |
|---|---|---|
| `INPUT_DIM` | 8 | Number of DOM feature dimensions |
| `HIDDEN_DIM` | 24 | Hidden layer width |
| `OUTPUT_DIM` | 5 | Number of action classes |
| `EPOCHS` | 500 | Training epochs |
| `LEARNING_RATE` | 0.01 | SGD learning rate |
| `BATCH_SIZE` | 32 | Mini-batch size |
| `NOISE_STD` | 0.15 | Gaussian noise σ for data augmentation |
| `N_TRAIN` | 800 | Training samples |
| `N_TEST` | 200 | Test samples |
| `SEED_TRAIN` | 42 | Random seed for training data |
| `SEED_TEST` | 99 | Random seed for test data |

### Custom Training

Edit the constants in `train_v02.py` and re-run. The model file (`model_v02.npz`) will be overwritten.

---

## Results Summary

| Metric | Value |
|---|---|
| Architecture | 8 → 24 (ReLU) → 5 (Softmax) |
| Parameters | 341 |
| Test accuracy | **98.4%** |
| Inference latency | **0.015 ms** |
| Gradient check | **ALL PASS** (max error 1.25e-07) |
| Noise robustness (σ=0.15) | 98.5% |
| External ML libraries | **None** (numpy only) |
| Gate status | ✅ **PASS** |

### Per-Action Accuracy

| Action | Accuracy |
|---|---|
| WAIT | 100.0% |
| SEARCH_TEXT | 96.3% |
| SEARCH_ARIA | 96.0% |
| SCROLL | 99.0% |
| REFIND_ELEMENT | 100.0% |

Full reports: [`../reports/V02_RESULTS.md`](../reports/V02_RESULTS.md) | [`../reports/V02_AUDIT.md`](../reports/V02_AUDIT.md)

---

## Files

```
v02/
├── README.md                  # This file
├── neural_network_v02.py      # Network class (forward, backward, save, load)
├── train_v02.py              # Training script
├── evaluate_v02.py           # Evaluation & benchmarking
├── gradient_check_v02.py     # Numerical gradient verification
├── environment_v02.py        # Simulation environment
└── tests/
    ├── __init__.py
    └── test_v02.py           # Unit tests
```

---

*NEXUS V0.2 — Tiny Automation Brain. Zero ML dependencies. 341 parameters. Real-time inference.*
