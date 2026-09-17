# Historical Report Integrity

Ledger of contradictions between the historical V0.1–V0.6 reports and the
code in the repository. Frozen by constraint — no historical report is
modified; each finding is recorded with code evidence so future reports cite
only what is reproducible. Verified 2026-09-09 against a clean checkout state.

## Findings

| # | Claim (report) | Code evidence | Verdict | Risk |
|---|---|---|---|---|
| 1 | V0.4 episodes have "up to 5 steps"; failure terminates "after 5 steps"; gamma justified by "max 5 steps" (`V04_AUDIT.md`:36, 149, 165, 207, 248) | `v04/environment_v04.py:32 MAX_STEPS = 20`; terminal at current_step >= MAX_STEPS | **Report wrong** — real budget is 20 steps | Every V0.4 reward/credit-assignment/coverage number derived from "max 5" is unsupported |
| 2 | V0.3 and V0.31 epsilon "decays linearly from 1.0 to 0.05 over 1,000 episodes" (`V03_RESULTS.md`:19, `V031_RESULTS.md`:24, `V03_VALIDATION.md`:48) | `v03/brain_v03.py:130` `epsilon = max(eps_end, eps * eps_decay)` (multiplicative, i.e., exponential) | **Report wrong** — schedule is exponential | Exploration-rate trajectories and the "two-phase collapse" narrative are not reproducible from the stated mechanism |
| 3 | V0.5 trained with **Adam, lr=0.001** (`V05_RESULTS.md`:28, `V05_AUDIT.md`:70–83 "textbook-correct Adam … PASS", 237) | `v05/neural_q_network_v05.py:85-91` plain SGD steps (`W -= lr * grads`); default `lr=0.01` (`v05/train_v05.py:24`); no Adam anywhere in `v05/` | **Report wrong** — V0.5 was SGD @ 0.01 | Latency/accuracy claims and the "diverge at 0.01" experiment were never run with Adam; the V0.6 audit (`V06_AUDIT.md`:147) correctly flags this as a bug and confirms the fix happened in V0.6 (Adam @ 0.001), not V0.5 |
| 4 | V0.31 used "1,000 episodes per seed" (`V031_RESULTS.md`:23) | `v031/train_v031.py:25` **default `episodes=1500`** | **Report wrong** — 1,500 | 1500-episode results are attributed to a 1000-episode configuration |
| 5 | V0.6 experiment **G** = "Dueling+Double+PER (explicit)" and "same as F" (`V06_RESULTS.md`:73, `V06_IMPLEMENTATION.md`:102, `V06_AUDIT.md`:216); table claims G's 93.1% is a PER-based +29.1pp gain | `v06/training/experiments_v06.py:359-371` `'G_final_v06': {… 'use_per': False, …}` — PER is OFF; F (`:353-358`) has `use_per: True` | **Report wrong** — G does not use PER and is not "same as F" | The +29.1pp headline gain and the "PER wins" conclusion are mis-attributed to the shipped V0.6 model |
| 6 | V0.3 audit target formula: `target = reward * one_hot(action) + (1 - reward) * uniform(5)` (`V03_AUDIT.md`:53) | `v03/brain_v03.py:101-103`: baseline = `(1 - reward) / (n_actions - 1)` (= /4) spread over the **other** actions; `target[action] = reward`; then normalized | **Report formula wrong** — code spreads over 4 leftovers, not a uniform over 5 | The audit's own argument ("no information advantage") rests on a distribution the code never computes |

## Verified-Accurate (recorded for contrast)

- `V06_AUDIT.md`:147 correctly identifies the V0.5 optimizer mismatch
  ("lr=0.01 plain SGD (docs say Adam 0.001)", marked FIXED) — the only
  historical report that flags one of the above instead of repeating it.
- All others above were re-asserted in later reports (V0.6 still cites
  V0.5 as "Adam 0.001"; V0.31 still claims linear decay; V0.4's max-5-step
  analysis is never corrected in V0.5/V0.6 documents).

## Forward Rules (binding for every report produced from now on)

1. Never cite a historical accuracy/latency/epsilon/episode number without
   reading the generating script first.
2. Never repeat the "max 5 steps", "linear decay", or "Adam in V0.5" claims.
3. Experiment G is documented in code as PER-OFF; quote `use_per` from the
   experiment config, not from `V06_RESULTS.md`.
4. `FINAL_PROJECT_REPORT.md` describes only V0.1–V0.5 and must not be cited
   for any V0.6/V0.7 conclusion.

## V0.8 Forward-Note

The "no V0.8" constraint from [V07_CORRECTIVE_AUDIT.md](V07_CORRECTIVE_AUDIT.md)
was superseded by explicit user authorization (12 Sep 2026): train a new brain
with online RL directly on the real browser. Delivered in
[V08_DESIGN.md](V08_DESIGN.md): `models/nexus_brain_v08.json` reaches
**10/10** greedy on the real page (s6 7-step recovery and s7 WAIT-collapse
mission included), exit 0. `nexus_brain_v06.json` remains frozen and was only
used as a warm-start source. Headless automation is port-isolated from the
manual debugging session on 9222 (BrowserManager forbids 9222;
`DrissionPageAdapter.connect()` always uses fixed port 9338).

## V0.7 Forward-Note

The frozen `nexus_brain_v06.json` cannot operate real missions (argmax WAIT ≈
0.93–1.12; `py main.py --policy brain` → 0/1, exit 1). The V0.7 real-browser
driver therefore defaults to the verified rule-based policy
(`v07/policies/rule_based.py`), which solves **10/10** real missions (exit 0).
The "71.4% brain success" storyline in `V07_RESULTS.md` is contradicted by the
reproducible frozen-model run. Full corrective details in
[V07_CORRECTIVE_AUDIT.md](V07_CORRECTIVE_AUDIT.md).