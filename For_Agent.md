NEXUS V0.3.1 — Reward Fix Validation

The diagnostics strongly indicate that reward design is the primary issue.

Experiment D using:

    correct action = +1.0
    wrong action   = -0.5

achieved 93.3% accuracy.

Do NOT immediately declare this production-ready.

Perform a controlled validation of Experiment D.

==================================================
1. CREATE V0.3.1 BASELINE
==================================================

Create a new version:

    nexus_brain_v031.py
    environment_v031.py
    evaluate_v031.py

Do not overwrite V0.3.

Keep V0.3 frozen as the baseline.

==================================================
2. TRAIN WITH BALANCED REWARD
==================================================

Use:

    correct action = +1.0
    wrong action   = -0.5

Keep everything else identical to V0.3:

- same architecture
- same hidden size
- same learning rate
- same epsilon schedule
- same training episodes
- same state representation

This must be a controlled experiment.

==================================================
3. USE MULTIPLE RANDOM SEEDS
==================================================

Do NOT rely on one seed.

Run at least:

    42
    43
    44
    45
    46

For every seed report:

- overall accuracy
- average reward
- WAIT accuracy
- SEARCH_TEXT accuracy
- SEARCH_ARIA accuracy
- SCROLL accuracy
- REFIND_ELEMENT accuracy
- action selection distribution

Then calculate:

    mean
    standard deviation
    minimum
    maximum

==================================================
4. VERIFY THE WEAK ACTIONS
==================================================

The primary objective is not just overall accuracy.

Specifically measure:

SEARCH_ARIA
REFIND_ELEMENT

Compare V0.3 vs V0.3.1.

Expected table:

Action | V0.3 | V0.3.1 | Improvement

Especially verify whether:

REFIND_ELEMENT
moves from ~4% toward a meaningful level.

==================================================
5. CHECK ACTION DISTRIBUTION
==================================================

Compare:

Expected distribution

vs

V0.3 distribution

vs

V0.3.1 distribution

The model should no longer almost completely ignore REFIND_ELEMENT.

Do not force equal action selection.

We want the model to select actions according to state, not artificially balance them.

==================================================
6. RUN HELD-OUT TEST
==================================================

Training seed(s):

42-46

Use completely different evaluation seeds:

100
101
102
103
104

No exploration during evaluation.

epsilon = 0

Do not use training states during evaluation.

==================================================
7. TEST NOISE ROBUSTNESS
==================================================

Run:

±0.00
±0.05
±0.10
±0.15
±0.20

Report accuracy and reward.

==================================================
8. TEST AMBIGUOUS SCENARIOS
==================================================

Especially test:

HIGH_TEXT_ARIA_CONFLICT

SCROLL_WAIT_CONFLICT

PAGE_LOADED_STALE_CONFLICT

MEDIUM_ALL_FEATURES

Report:

- reasonable action rate
- action distribution
- average reward

==================================================
9. CHECK FOR NEW FEATURE LEAKAGE

The reward change must not create another artificial shortcut.

Run the existing feature leakage tests again.

Single-feature rules should still remain below the agreed threshold.

==================================================
10. CONFIDENCE

Keep the terminology:

    uncalibrated action probability

Do not call it confidence.

Recalculate:

- ECE
- Brier score
- calibration buckets

Do not optimize calibration yet unless necessary.

==================================================
11. STATISTICAL COMPARISON

Compare V0.3 and V0.3.1 using multiple seeds.

Do not report only the best result.

We need:

V0.3:
mean accuracy ± standard deviation

V0.3.1:
mean accuracy ± standard deviation

Also compare average reward.

==================================================
12. ACCEPTANCE CRITERIA

V0.3.1 should be accepted only if:

1. REFIND_ELEMENT improves substantially
2. SEARCH_ARIA improves
3. Strong actions do not collapse
4. Mean held-out performance improves
5. Random policy is still clearly beaten
6. No new feature leakage appears
7. Results reproduce across multiple seeds
8. The improvement survives unseen evaluation environments

If Experiment D achieves 93.3% only on one seed but performs poorly on other seeds, do NOT accept it.

==================================================
13. FINAL REPORT

Create:

V031_RESULTS.md

Include:

- V0.3 baseline
- V0.3.1 results
- multi-seed results
- per-action results
- reward comparison
- action distribution
- noise robustness
- ambiguity results
- calibration
- feature leakage verification
- final recommendation

Only after this validation should we freeze V0.3.1.

Do NOT start V0.4 yet.

V0.4 will be the next architectural step:

Contextual Bandit
        ↓
Multi-Step Environment
        ↓
State_t
   ↓
Action_t
   ↓
Reward_t
   ↓
State_t+1
   ↓
Action_t+1
   ↓
...

The current task is ONLY to validate the reward correction.