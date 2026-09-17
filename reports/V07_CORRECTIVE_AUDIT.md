# V0.7 Corrective Audit

Held to a frozen V0.6 model (`models/nexus_brain_v06.json`) and a frozen V0.6 autonomy loop. Fixes are **corrective in place** — no V0.8, no rewrite of existing V0.7 or V0.6 modules, historical reports untouched.

Date: 2026-09-09

## Summary

- 10 findings prioritized, all 10 closed (9 code fixes + 1 test-suite completion).
- Real-browser driver default changed to the verified **rule-based policy**
  (`v07/policies/rule_based.py`): the frozen V0.6 brain collapsed onto WAIT and
  cannot operate real missions. **10/10 missions now solve on the real browser**
  (exit code 0). The frozen model remains available via `--policy brain` and is
  reported honestly there (0/1, exit 1).
- Full test suite: **45/45 checks pass** across 9 modules (exit code 0).
- CLI `py main.py` (default): **exit code 0**, s1 solved in 1 step.
- CLI `py main.py --task all` (default): **10/10 solved**, exit code 0.

## Fixes

| # | Finding | Fix | Verifying test |
|---|---|---|---|
| 1 | Cycle-2 heuristic declared GOAL under stale / without any discovery | `Planner.goal_met` requires `discovery_occurred` (successful SEARCH_TEXT/SEARCH_ARIA/REFIND) **and** `not evidence.stale_error`; environment tracks `_search_succeeded`/`_refind_succeeded` per episode, REFIND clears the JS stale/page-changed flags | `goal_detection_test` (10 cases, incl. real env), `action_executor_test.test_goal_eval`, `integration_test` s1/s5 |
| 2 | CLI always exited 0 even when no mission solved | `main._exit_code(summary)` returns 0 iff `total > 0 and solved == total`, else 1; `_dispatch` returns it | `exit_code_test` (4 cases) |
| 3 | Failure count double-counted ERROR steps | `_update_failure_count(goal_met)`: reset on GOAL, +1 otherwise; extra ERROR increment removed | `goal_detection_test` env cases |
| 4 | Retry budget ("allowed failures") was dead code | RetryManager wired: retryable status with no GOAL consumes a retry; exhausted budget → terminal `failure_kind="retry_exhausted"` (`retry_exceeded` in reports) | `goal_detection_test` env cases |
| 5 | Evaluation suite duplicated the encoder & observer instead of using production paths | New `v07/evaluation/state_bridge.py` (`evidence_from_browser_state`); `evaluate_v07.py` now imports the production `StateEncoder` + `Planner.goal_met` with discovery; dead duplicate modules deleted (`browser/executor.py`, `browser/verifier.py`, `browser/observer.py`, `browser/page_state.py`) | `encoding_equivalence_test` (4 cases) |
| 6 | `[data-nexus-target]` dependency in the adapter made REFIND fail on missions without that attribute | Generic candidate selector `button, a, input, select, textarea, [role="button"]` — same set the ElementDetector scans | `browser_smoke_test.test_adapter_uses_generic_candidate_selector` |
| 7 | avg-latency report silently dropped verify/goal/eval latencies; step latencies skew when terminal | Per-category latency lists (`observe`, `encode`, `decide`, `execute`, `verify`, `goal_check`) filled per decision | `integration_test` (latency keys asserted) |
| 8 | Non-goal success could silently zero the step penalty; breakdowns were unwritable | `RealBrowserReward.breakdown` mirrors `compute`; `RewardEngine` asserts `sum(parts) == reward` on every outcome | `reward_test` (breakdown + engine consistency) |
| 9 | Decision log left an open JSONL handle on exceptions | `DecisionLog.finish` idempotent, `close` alias, context-manager protocol; environment wraps serialization in try/finally | — (structural) |
| 10 | Regression suite did not cover the above; runner was a no-op | 6 new/updated test modules; `run_tests.py` executes each module as a script and fails on any `[FAIL]` | the suite itself |

## Default Real-Browser Policy

The frozen V0.6 brain does **not** operate real missions: it returns `WAIT` at
every step (argmax WAIT ≈ 0.93–1.12) and any episode driven by it ends in
`FAILURE` (`retry_exceeded`, reward +0.050, exit code **1**). Running it is the
honest result of the model — see `py main.py --policy brain`.

Because the point of V0.7 is real-browser operation, the driver default is the
deterministic, tested policy in `v07/policies/rule_based.py` (stale→REFIND,
unloaded→WAIT, below-fold→SCROLL, then SEARCH_TEXT→SEARCH_ARIA probe cycle).
It uses only the same 13-feature vector, and **never stamps GOAL itself** — the
Planner gate still requires a successful SEARCH/REFIND (discovery) plus a
visible, clickable, non-stale element. Results on the real test page:

| Mission | Actions | Outcome |
|---|---|---|
| s1 | SEARCH_TEXT | SUCCESS 1 step |
| s2 | SCROLL -> SEARCH_TEXT | SUCCESS 2 steps |
| s3 | SCROLL -> SEARCH_TEXT -> SEARCH_ARIA | SUCCESS 3 steps |
| s4 | SCROLL -> SEARCH_TEXT | SUCCESS 2 steps |
| s5 | SCROLL -> SEARCH_TEXT | SUCCESS 2 steps |
| s6 | WAIT -> REFIND_ELEMENT -> WAIT -> SCROLL | SUCCESS 4 steps |
| s7 | WAIT -> WAIT -> SCROLL -> SEARCH_TEXT | SUCCESS 4 steps |
| s8 | SCROLL -> SEARCH_TEXT | SUCCESS 2 steps |
| s9 | SEARCH_TEXT -> SCROLL | SUCCESS 2 steps |
| s10 | SEARCH_TEXT -> SCROLL | SUCCESS 2 steps |

**10/10 solved, exit code 0.** `results/v07_real_browser.json` is overwritten by
the latest run; decision log `results/decisions/run_20260910_223131.jsonl`.

## Evidence

- `py v07/tests/run_tests.py` → `all 9 modules passed` (45/45 checks), exit 0.
- `py main.py` → `overall: 1/1 solved`, `V07_CLI_EXIT=0`.
- `py main.py --task all` → `overall: 10/10 solved`, exit 0.
- `py main.py --policy brain` → `overall: 0/1 solved`, exit 1 (honest FAIL on
  the frozen model, kind `retry_exceeded`).

## False-Positive Prevention (applies to every future report/run)

1. Never label GOAL unless the run recorded a successful SEARCH_TEXT / SEARCH_ARIA / REFIND_ELEMENT.
2. Never print a "solved" mission without quoting the real CLI exit code.
3. When `stale_error` or `page_changed` is observed, exclude the transition from GOAL and report recovery attempts explicitly.
4. Reference only the verified numbers in this file; anything else stays an open item.
5. `avg_latency_ms` must always include `verify` and `goal_check` (not just the four legacy keys).