NEXUS Tiny AI Automation Brain — Pre-V0.3 Verification and Implementation Task

The V0.2 audit found severe feature leakage, poor confidence calibration, and a possible critical backpropagation gradient bug.

Before implementing V0.3, perform one final verification pass.

Phase A — Verify the Gradient Bug Exactly

Do not simply state that a gradient difference exists.

For the current V0.2 neural network:

Run numerical gradient checking on:
Multiple random samples
Multiple weights from W1
Multiple weights from W2
Hidden biases B1
Output biases B2
Use central difference numerical gradients:
numerical_gradient =
(Loss(theta + epsilon) - Loss(theta - epsilon))
/
(2 * epsilon)
Compare every tested numerical gradient with the analytical backpropagation gradient.
Report:
Parameter name
Parameter index
Numerical gradient
Analytical gradient
Absolute difference
Relative difference
Identify the exact mathematical equation causing the mismatch.
Fix the backpropagation implementation.
Re-run the gradient check after the fix.

Acceptance target:

Maximum relative gradient error < 1e-4

Do not proceed until the corrected implementation passes this check.

Phase B — Verify the Audit Conclusions

Confirm the feature leakage analysis quantitatively.

Create a feature/action overlap report.

For every input feature, calculate its distribution for every action.

Specifically show:

Minimum
Maximum
Mean
Standard deviation
Range overlap with other actions

Determine whether a simple threshold rule can classify an action.

For example:

if stale_error > 0.4:
    predict REFIND_ELEMENT

Measure the accuracy of such simple rules.

This will quantify how much of the 100% result came from feature leakage.

Phase C — Design a More Realistic Environment

Do not use completely separated ranges.

Create overlapping and ambiguous scenarios.

Example:

Scenario A:
text_similarity = 0.91
aria_similarity = 0.89
page_loaded = 0.96
stale_error = 0.12
not_clickable = 0.20

Possible useful actions may compete.

Another example:

Scenario B:
page_loaded = 0.58
text_similarity = 0.84
aria_similarity = 0.79
stale_error = 0.67
not_clickable = 0.71

The environment must determine the result based on the selected action and current state rather than exposing a perfectly obvious correct_action.

Phase D — Implement V0.3 as a Real Interactive Environment

The learning loop must be:

Environment.reset()
        ↓
State
        ↓
AI selects Action
        ↓
Environment.step(Action)
        ↓
Reward
        ↓
Next State
        ↓
AI updates policy/value
        ↓
Repeat

Do not train using:

target = create_target(correct_action)

The agent must discover useful actions through rewards.

Recommended Initial Algorithm

Start with the simplest valid approach.

Evaluate:

Tabular Q-Learning
Contextual Bandit
Neural Contextual Bandit
Policy Gradient

Because the state is continuous and there are only five actions, provide a short technical justification for the chosen method.

Prefer the simplest algorithm that genuinely learns from:

State → Action → Reward

Avoid adding Policy Gradient complexity unless it clearly provides a measurable benefit over a Neural Contextual Bandit.

Phase E — Confidence

Do not call softmax output "confidence" automatically.

Separate:

Action Score
Action Probability
Model Confidence
Calibrated Confidence

Evaluate calibration on a held-out test environment.

Report:

ECE
Brier Score if applicable
Accuracy by confidence bucket

If calibration is poor, implement an appropriate lightweight calibration method or clearly expose the output as an uncalibrated action probability.

Required Deliverables

Create:

nexus_brain_v03.py
environment_v03.py
gradient_check.py
evaluate_v03.py

Also create:

AUDIT_VERIFICATION.md
V03_RESULTS.md
Final Acceptance Tests

V0.3 must demonstrate:

Gradient check passes
No single-feature leakage gives trivial classification
Overlapping scenarios exist
Ambiguous scenarios exist
The agent learns from actual rewards
Random policy performs worse than the trained policy
Held-out evaluation is used
Results are reproducible using a fixed random seed
Confidence is clearly labeled as calibrated or uncalibrated

Do not optimize for 100% accuracy.

A realistic result with genuine generalization is more valuable than an artificial 100% score.