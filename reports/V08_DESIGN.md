# V0.8 — Online RL Training on the Real Browser

## Goal
Train the next brain (`models/nexus_brain_v08.json`) directly on the real
Chrome/Edge test page using online reinforcement learning, replacing the
frozen V0.6 brain (`v06` stayed untouched) with one that learns the
WAIT/SEARCH_TEXT/SEARCH_ARIA/SCROLL/REFIND_ELEMENT policy from live browser
outcomes instead of simulation.

## Approach (locked)
- **Reused unchanged V0.6 core**: `v06/core/neural_network.py`
  (`DuelingQNetwork`), `v06/core/optimizer.py` (`Adam.step`),
  `v06/core/replay_buffer.py` (`ReplayBuffer`). V0.6 remains frozen; V0.8
  only reads its weights as a warm start (`--from-model`).
- **Double-DQN**: online net picks `argmax`; frozen target net (copied every
  `--tuf 200` updates) produces the bootstrap value.
- **Hyperparameters**: gamma 0.7, lr 0.001 (Adam), batch 32, replay buffer
  20000, epsilon 1.0 -> 0.02 with decay 0.99 or epoch.
- **Training environment**: `v07/environment/real_browser_environment.py`
  driving `BrowserManager` (fixed isolated CDP port 9338) against the local
  `v07/environment/html/test_page.html`; episodes cycle missions s1..s10;
  each transition exposed via `DecisionLog` to
  `results/decisions/v08_train_*.jsonl`.
- **Greedy eval** every `--eval-every` episodes over all 10 missions at
  epsilon 0; report `EVAL n: x/10 solved`.
- **Save format**: V0.6 JSON schema (`shared_w`, `shared_b`, `W_V`, `W_A`,
  `b_V`, `b_A` + `config`) so `main.py --policy brain --model ...` can load it.

## Browser isolation (manual-debugging session on port 9222)
Per a user directive, headless automation must NEVER attach to an existing
debugging session on port 9222:
- `BrowserManager.__init__` raises `ValueError` if `port == 9222`.
- `DrissionPageAdapter.connect()` now always sets `set_local_port(9338)`
  (previously it created `ChromiumPage(co)` with no port, letting DrissionPage
  silently attach to a default debugging instance).
- The trainer logs `isolated automation port 9338 (never 9222)`.
- grep verified no code path references 9222 (matches in datasets were data
  values such as `time_elapsed=0.9222`).

## Run history
| Run | Content | Result |
|-----|---------|--------|
| smoke (6 ep, eval 3) | cold warm-start, 2 evals | 0/10 -> 1/10, exit 0 |
| full run 1 (400 ep) | interrupted by user at Ep 140 | checkpoint at Eval 100 = 7/10 |
| full run 2 (200 ep) | resumed from Eval-100 checkpoint, eval 50 | evals 50/100 = 9/10, **Eval 150 = 10/10**, exit 0 |

Training was resumed from the interrupted run's best checkpoint (7/10)
instead of restarting from the frozen V0.6 net; epsilon re-decayed from 1.0.

## Final validation (fresh greedy session, real browser)
```
py main.py --policy brain --model models\nexus_brain_v08.json --task all
  [s1]  PASS  SEARCH_ARIA
  [s2]  PASS  SEARCH_TEXT->SCROLL
  [s3]  PASS  SEARCH_TEXT->SCROLL->SEARCH_ARIA
  [s4]  PASS  SEARCH_TEXT->SCROLL
  [s5]  PASS  SEARCH_TEXT->SCROLL
  [s6]  PASS  REFIND_ELEMENT->WAIT->SEARCH_TEXT->WAIT->SCROLL->SEARCH_ARIA->REFIND_ELEMENT (7 steps)
  [s7]  PASS  WAIT->WAIT->SCROLL->REFIND_ELEMENT (4 steps)
  [s8]  PASS  SEARCH_TEXT->SCROLL
  [s9]  PASS  SCROLL->REFIND_ELEMENT
  [s10] PASS  SCROLL->REFIND_ELEMENT
  overall: 10/10 solved | exit 0
```
The metrics mission (s6) and the WAIT-collapse mission (s7) previously solved
only by rule-based heuristics are now solved by the trained network under the
honest GOAL gate (real SEARCH/REFIND discovery required, no early exit).

## Test suite
`py v07/tests/run_tests.py` — all 9 modules, 45/45 checks, exit 0
(integration test includes the real-browser s1 solve, frozen-brain honesty
regression, rule-based solve, and stale-flag regression).

## Artifacts
- `v08/train_real_dqn.py` — trainer (DQNTrainer, TrainingBrain, build_env,
  eval_all, V0.6-schema save, CLI: --episodes/--eval-every/--epsilon-*/
  --from-model/--out/--batch-size/--lr/--gamma/--tuf/--buffer/--seed/--max-steps).
- `models/nexus_brain_v08.json` — trained brain (V0.8).
- `results/decisions/v08_train_*.jsonl` — per-step training decision logs.
- `v08/train_log.txt` — run log for the 200-episode resume.