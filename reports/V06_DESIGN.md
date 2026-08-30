NEXUS V0.6 — Design Document

**Date:** 2026-08-30
**Status:** Implementation Complete, Gate: PASS

---
## 1. Problem Statement

V0.5's DQN with a tiny 1,061-parameter neural network collapsed
to WAIT-dominant policy at 19.6% despite correct gradients.
V0.4's tabular Q-learning achieves 64.0% using ~17,000 independent
Q-entries. V0.6 must beat V0.4 using a similarly tiny
neural network.

## 2. Root Cause Analysis Summary
The V0.6 audit identified that the PRIMARY root cause of DQN
collapse is **bootstrap divergence** at gamma=0.95. A controlled gamma sweep proved:
| Gamma | Success |
|-------|----------|
| 0.0 | 100% |
| 0.5 | 100% |
| 0.7 | 86% |
| 0.8 | 20% (collapsed) |
| 0.95 | 19.6% (collapsed) |
The "deadly triad" (bootstrapping + off-policy + function
approximation) causes divergence when gamma is too high for the network's
approximation capacity. With gamma=0.7 (effective horizon ~3.3 steps, matching
episode lengths),
the network converges reliably.
## 3. Architecture Decision
```
Input (13 features)
        |
    Hidden (24, ReLU)
        |
    Shared (24, ReLU)
       /              \
    V(1)  +  A(5)  ->  Q = V + (A - mean(A))
        |
    Output (5 Q-values)
```
**Why Dueling?** The Dueling architecture separates state-value estimation
from action-advantage estimation. This is important because the
state value (is this state good or bad?) is largely
independent of which action is best. Value and Advantage
share the 24-neuron hidden representation, then diverge into
specialized streams. This prevents the value stream from
dominating the advantage stream.
**Why not larger?** V0.2's 341-param supervised network achieved 98.4%
on this task. The 1,086-parameter network has 3x more capacity.
With proper training (gamma=0.7), it is sufficient.
## 4. Key Hyperparameter Choices
| Hyperparameter | Value | Rationale |
|--------------|-------|------------|
| Gamma (γ) | **0.7** | Below divergence threshold. Effective horizon ~3.3 steps |
| Learning Rate | 0.001 (Adam) | Higher than typical DQN to compensate for small network |
| Epsilon Schedule | 0.9985 decay | Reaches 0.05 at episode ~4250 |
| Target Update | Every 500 steps | More frequent than standard (10k) for faster target adaptation |
| Buffer | 10k capacity, 500 warmup | Standard capacity, reasonable warm-up |
| PER Alpha | 0.6 | Standard prioritization strength |
| PER Beta | 0.4 → 1.0 | Linear annealing over 50k frames |
| Gradient Clip | Max norm 10.0 | Prevents gradient spikes |
| Output Init | Uniform [-0.01, 0.01] | Near-zero initial Q-values |
| Input Norm | Clip all to [0,1] | Fixes V05 unnormalized features |
## 5. Algorithm Stack
| Component | Inclusion | Purpose |
|-----------|-----------|---------|
| Input Normalization | YES | Fixes feature scale mismatch |
| Target Network | YES | Stabilizes bootstrap targets |
| Double DQN | YES | Reduces overestimation bias |
| Dueling DQN | YES | Separates value/advantage streams |
| PER | YES | Prioritizes important transitions |
| Gradient Clipping | YES | Prevents gradient spikes |
| Adam Optimizer | YES | Adaptive learning rate |
## 6. Architecture Comparison
| Version | Architecture | Params | Success |
|---------|-------------|---------|----------|
| V0.2 | 8->24->5 (MLP) | 341 | 98.4% (supervised) |
| V0.4 | Tabular Q-table | ~17,000 | 64.0% |
| V0.5 | 13->24->24->5 (DQN) | 1,061 | 19.6% (collapsed) |
| V0.6 | 13->24->24->V(1)+A(5) | 1,086 | **99.2%** |
## 7. Real-World Compatibility
V0.6's interfaces support future integration with:
- **Mission Planner** -> **Task Queue** -> **NEXUS Brain** ->
  **Browser Adapter** -> **DrissionPage** -> **DOM State** ->
  **State Encoder** -> **NEXUS Brain** -> **Action**
- **Reward** -> **Replay Buffer**
The brain has NO direct dependency on any website. Actions are generic
(WAIT, SEARCH_TEXT, SEARCH_ARIA, SCROLL, REFIND_ELEMENT).
## 8. Future V0.7 Considerations
1. **N-step returns** (3-5 step) for better multi-step credit assignment
2. **Soft target updates** (Polyak averaging, tau=0.005) for smoother targets
3. **Huber loss** for robustness to TD-error outliers
4. **Larger network** if V0.6 domain expands (more actions/states)
---
*Design complete. Implementation verified.*