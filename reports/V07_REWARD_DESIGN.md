# V0.7 Reward Function Design

## Philosophy

The V0.7 reward function follows a **sparse-positive, dense-negative** strategy:

- **Positive rewards are rare and large** — only granted for genuine task completion and meaningful progress.
- **Negative rewards are common and small** — penalizing wasted steps, failures, and time loss.
- This asymmetry encourages the brain to **complete tasks efficiently** rather than learning to survive indefinitely.

This contrasts with synthetic environments where rewards could be more permissive.

## Reward Values

| Event | Reward | Trigger Condition |
|---|---|---|
| `task_complete` | **+1.0** | Verifier confirms the goal is fully achieved (e.g., correct element clicked, text found) |
| `goal_achieved` | **+0.5** | Partial goal achieved — e.g., element found but not yet interacted with |
| `progress` | **+0.2** | Measurable progress toward the goal (similarity increased, page navigated closer) |
| `unnecessary` | **-0.1** | Action succeeded but was redundant (e.g., SCROLL when already at bottom) |
| `failed` | **-0.2** | Action failed (element not found, click intercepted, stale element) |
| `timeout` | **-0.3** | Action took longer than its individual timeout (e.g., page didn't load in time) |
| `step_penalty` | **-0.05** | Applied every step regardless of outcome — penalizes episode length |
| `max_steps` | **-0.5** | Episode hit the 20-step hard limit without completing the task |
| `abort` | **-0.5** | Episode was manually aborted (e.g., unrecoverable browser error) |

## Reward Computation Order

At each step, the reward is computed as:

1. Start with `step_penalty = -0.05`
2. Check for terminal conditions first (task_complete, max_steps, abort) — these override all others
3. Check for outcome-specific rewards (failed, timeout, progress, goal_achieved)
4. Add `unnecessary` penalty if the action was technically successful but added no value

## Comparison with V0.4 / V0.6 Rewards

| Aspect | V0.4 (Grid World) | V0.6 (Synthetic) | V0.7 (Browser) |
|---|---|---|---|
| Reward range | [−1.0, +1.0] | [−1.0, +1.0] | [−0.5, +1.0] |
| Step penalty | −0.01 | −0.01 | −0.05 |
| Completion bonus | +1.0 | +1.0 | +1.0 |
| Failure penalty | −0.5 | −0.3 | −0.2 |
| Progress signal | +0.3 | +0.2 | +0.2 |
| Unnecessary action | N/A | N/A | −0.1 |
| Max steps penalty | −1.0 | −0.5 | −0.5 |

**Key differences in V0.7:**
- Step penalty is **5× larger** (−0.05 vs −0.01) because browser actions are slower and more costly than synthetic moves.
- `unnecessary` penalty is **new** — in a browser, doing redundant actions wastes real time.
- Failure penalty is **reduced** (−0.2 vs −0.3) because browser failures are more common and often recoverable (stale elements, timing issues).

## Why Rewards Are Separate from the Brain

The reward function lives in `learning/reward.py`, completely independent of the brain modules:

1. **The brain was trained on V0.6 synthetic rewards.** Changing the reward would require retraining.
2. **V0.7 uses rewards only for evaluation**, not training. The brain is frozen.
3. **Separation allows domain-specific tuning** — different websites may need different reward structures, but the brain stays the same.
4. **Future retraining** can use the V0.7 reward structure to fine-tune for browser tasks without touching the model architecture.

## Theoretical Maximum Episode Reward

Best case: task_complete on step 1 = `+1.0 + (−0.05)` = **+0.95**

Worst case: abort after 20 steps = `−0.5 + 20 × (−0.05)` = **−1.5**