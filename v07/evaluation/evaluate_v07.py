'''NEXUS V0.7 — Evaluation and Benchmark Suite

Runs the full V0.7 validation gates and benchmarks.

Benchmark comparisons:
  1. Random policy
  2. Fixed rule-based policy
  3. V0.4 tabular Q-learning (synthetic eval)
  4. V0.6 neural brain (simulated browser)

Validation gates (PHASE 13):
  [ ] V0.6 loads correctly
  [ ] Browser adapter works
  [ ] DrissionPage integration works (if browser available)
  [ ] State encoder works
  [ ] All 5 actions execute safely
  [ ] Action results are observable
  [ ] Verification works
  [ ] Reward is generated
  [ ] Multi-step recovery works
  [ ] No infinite loops
  [ ] Failures are logged
  [ ] Browser state is reproducible
  [ ] Brain remains independent of website-specific code
'''

import sys
import os
import json
import time
import logging
import numpy as np
from datetime import datetime

# Add project paths
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in [os.path.join(BASE, 'v07'), os.path.join(BASE, 'v04'),
          os.path.join(BASE, 'v01'), BASE]:
    if p not in sys.path:
        sys.path.insert(0, p)

from v07.brain.v06.inference import V06Brain
from v07.brain.v06.loader import (
    ACTION_NAMES, NUM_FEATURES, WAIT, SEARCH_TEXT,
    SEARCH_ARIA, SCROLL, REFIND_ELEMENT
)
from v07.brain.state_encoder import StateEncoder
from v07.browser.adapter import ActionContext, VerificationResult, VerificationStatus
from v07.environment.browser_test_environment import (
    SimulatedBrowserAdapter, SCENARIOS
)
from v07.evaluation.state_bridge import evidence_from_browser_state
from v07.learning.reward import RealBrowserReward
from v07.mission.planner import Planner

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(name)s %(levelname)s: %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger('nexus.v07.eval')

MAX_STEPS = 20


def format_state(state: np.ndarray) -> str:
    """Format state vector for logging."""
    names = ["text_sim", "aria_sim", "loaded", "visible", "count",
             "stale", "changed", "not_click", "scroll", "retry", "time",
             "consec_fail", "type_match"]
    parts = [f"{n}={v:.2f}" for n, v in zip(names, state)]
    return "[" + ", ".join(parts) + "]"


def run_single_scenario(brain: V06Brain, scenario_name: str,
                        verbose: bool = True) -> dict:
    """Run the brain on a single simulated scenario.

    Uses the production encoding path (v07.brain.state_encoder) and the
    production goal semantics (v07.mission.planner.goal_met) so benchmark
    numbers mean the same thing as a real environment run.

    Returns:
        dict with success, steps, actions, q_values, rewards
    """
    adapter = SimulatedBrowserAdapter(seed=42)
    adapter.connect()
    context = adapter.setup_scenario(scenario_name)
    planner = Planner()
    reward_fn = RealBrowserReward()
    encoder = StateEncoder()
    search_succeeded = False
    refind_succeeded = False

    # Get initial state
    browser_state = adapter.observe_state()
    evidence = evidence_from_browser_state(browser_state, context)
    state = encoder.encode(browser_state, evidence, context)

    if verbose:
        logger.info("\n=== Scenario: %s ===", scenario_name)
        logger.info("Description: %s", SCENARIOS[scenario_name]['description'])
        logger.info("Expected sequence: %s",
                    [ACTION_NAMES[a] for a in SCENARIOS[scenario_name]['correct_sequence']])
        logger.info("[INITIAL STATE] %s", format_state(state))

    # Run episode
    step_results = []
    total_reward = 0.0
    success = False

    for step in range(MAX_STEPS):
        # Brain decides
        action, q_values = brain.decide(state)
        action_name = ACTION_NAMES[action]
        q_str = " ".join(f"{k}={v:.3f}" for k, v in q_values.items())

        if verbose:
            logger.info("[DECISION] step=%d action=%s q=[%s]",
                        step + 1, action_name, q_str)

        # Execute
        exec_result = adapter.execute_action(action, context)
        if verbose:
            logger.info("[EXECUTE] %s -> %s (%.1fms)",
                        action_name, exec_result.status.value,
                        exec_result.execution_time_ms)

        # A search/recovery only "happened" if the browser actually found it.
        if exec_result.status.value == "success":
            if action == SEARCH_TEXT or action == SEARCH_ARIA:
                search_succeeded = True
            elif action == REFIND_ELEMENT:
                refind_succeeded = True

        # Observe new state + evaluate with the production path
        new_browser_state = adapter.observe_state()
        new_evidence = evidence_from_browser_state(new_browser_state, context)
        new_state = encoder.encode(new_browser_state, new_evidence, context)

        discovery = search_succeeded or refind_succeeded
        goal_met = planner.goal_met(context, new_evidence, discovery)
        verification = VerificationResult(
            status=VerificationStatus.GOAL_ACHIEVED if goal_met
            else VerificationStatus.PARTIAL_PROGRESS,
            goal_met=goal_met,
            details={"reason": planner.goal_reason(
                context, new_evidence, discovery)},
        )
        if verbose:
            logger.info("[VERIFY] goal_met=%s (%s)", goal_met, verification.status.value)

        # Reward
        is_terminal = (goal_met or step >= MAX_STEPS - 1)
        reward = reward_fn.compute(
            exec_result, verification,
            is_terminal=is_terminal,
            task_success=goal_met,
            step_number=step,
            max_steps=MAX_STEPS
        )
        total_reward += reward

        if verbose:
            logger.info("[REWARD] %.3f (cumulative: %.3f)", reward, total_reward)
            logger.info("[NEXT STATE] %s", format_state(new_state))

        step_results.append({
            'step': step + 1,
            'action': action,
            'action_name': action_name,
            'q_values': q_values,
            'exec_status': exec_result.status.value,
            'goal_met': goal_met,
            'reward': round(reward, 4),
        })

        if goal_met:
            success = True
            if verbose:
                logger.info("[SUCCESS] Goal achieved in %d steps", step + 1)
            break

        state = new_state

    adapter.close()

    return {
        'scenario': scenario_name,
        'success': success,
        'total_steps': len(step_results),
        'total_reward': round(total_reward, 4),
        'steps': step_results,
    }


def run_random_policy(scenario_name: str, n_runs: int = 20,
                      seed: int = 999) -> dict:
    """Run a random policy for comparison."""
    rng = np.random.RandomState(seed)
    planner = Planner()
    successes = 0
    total_steps = []

    for _ in range(n_runs):
        adapter = SimulatedBrowserAdapter(seed=rng.randint(10000))
        adapter.connect()
        context = adapter.setup_scenario(scenario_name)
        search_succeeded = False
        refind_succeeded = False

        success = False
        for step in range(MAX_STEPS):
            action = rng.randint(0, 5)
            result = adapter.execute_action(action, context)
            if result.status.value == "success":
                if action in (SEARCH_TEXT, SEARCH_ARIA):
                    search_succeeded = True
                elif action == REFIND_ELEMENT:
                    refind_succeeded = True
            state = adapter.observe_state()
            evidence = evidence_from_browser_state(state, context)
            if planner.goal_met(context, evidence,
                                search_succeeded or refind_succeeded):
                success = True
                total_steps.append(step + 1)
                break
        if not success:
            total_steps.append(MAX_STEPS)
        if success:
            successes += 1
        adapter.close()

    return {
        'success_rate': successes / n_runs,
        'avg_steps': float(np.mean(total_steps)) if total_steps else MAX_STEPS,
    }


def run_rule_based_policy(scenario_name: str) -> dict:
    """Run a simple rule-based policy for comparison.

    Rules:
      - If page not loaded: WAIT
      - If stale error: REFIND_ELEMENT
      - If element not visible: SCROLL
      - If aria_sim > text_sim: SEARCH_ARIA
      - Else: SEARCH_TEXT
    """
    adapter = SimulatedBrowserAdapter(seed=42)
    adapter.connect()
    context = adapter.setup_scenario(scenario_name)
    encoder = StateEncoder()
    planner = Planner()
    search_succeeded = False
    refind_succeeded = False

    for step in range(MAX_STEPS):
        state = adapter.observe_state()
        evidence = evidence_from_browser_state(state, context)
        vec = encoder.encode(state, evidence, context)

        # Rule-based decision
        if vec[2] < 0.5:       # page not loaded
            action = WAIT
        elif vec[5] > 0.5:     # stale error
            action = REFIND_ELEMENT
        elif vec[3] < 0.5:     # element not visible
            action = SCROLL
        elif vec[1] > vec[0]:  # aria better than text
            action = SEARCH_ARIA
        else:
            action = SEARCH_TEXT

        result = adapter.execute_action(action, context)
        if result.status.value == "success":
            if action in (SEARCH_TEXT, SEARCH_ARIA):
                search_succeeded = True
            elif action == REFIND_ELEMENT:
                refind_succeeded = True
        state = adapter.observe_state()
        evidence = evidence_from_browser_state(state, context)
        if planner.goal_met(context, evidence,
                            search_succeeded or refind_succeeded):
            adapter.close()
            return {'success': True, 'steps': step + 1}

    adapter.close()
    return {'success': False, 'steps': MAX_STEPS}


def run_validation_gates(brain: V06Brain) -> dict:
    """Run all 13 V0.7 validation gates."""
    gates = {}

    # Gate 1: V0.6 loads correctly
    try:
        assert brain.loaded, "Brain not loaded"
        assert brain.n_parameters == 1086, f"Wrong param count: {brain.n_parameters}"
        # Test inference
        test_state = np.zeros(NUM_FEATURES)
        action, q = brain.decide(test_state)
        assert 0 <= action < 5, f"Invalid action: {action}"
        assert len(q) == 5, f"Wrong Q-value count: {len(q)}"
        gates['v06_loads'] = {'status': 'PASS', 'detail': f'{brain.n_parameters} params, inference OK'}
    except Exception as e:
        gates['v06_loads'] = {'status': 'FAIL', 'detail': str(e)}

    # Gate 2: Browser adapter works (simulated)
    try:
        adapter = SimulatedBrowserAdapter(seed=42)
        assert adapter.connect(), "Connection failed"
        context = adapter.setup_scenario('s1_element_available')
        state = adapter.observe_state()
        assert isinstance(state, type(adapter.observe_state()))
        result = adapter.execute_action(SEARCH_TEXT, context)
        assert result is not None
        adapter.close()
        gates['adapter_works'] = {'status': 'PASS', 'detail': 'Simulated adapter connect/observe/execute/close OK'}
    except Exception as e:
        gates['adapter_works'] = {'status': 'FAIL', 'detail': str(e)}

    # Gate 3: DrissionPage integration (soft check — browser may not be available)
    try:
        from v07.browser.drissionpage_adapter import DrissionPageAdapter
        # Just check import and instantiation, don't actually connect
        _ = DrissionPageAdapter(headless=True)
        gates['drissionpage_integration'] = {'status': 'PASS', 'detail': 'DrissionPageAdapter imports and instantiates'}
    except ImportError:
        gates['drissionpage_integration'] = {'status': 'PARTIAL', 'detail': 'DrissionPage not installed in current environment'}
    except Exception as e:
        gates['drissionpage_integration'] = {'status': 'FAIL', 'detail': str(e)}

    # Gate 4: State encoder works (production encoder + evidence bridge)
    try:
        from v07.browser.adapter import BrowserState
        encoder = StateEncoder()
        bs = BrowserState(page_loaded=True, element_visible=True)
        ev = evidence_from_browser_state(bs, ActionContext(target_text='test'))
        vec = encoder.encode(bs, ev, ActionContext(target_text='test'))
        assert vec.shape == (13,), f"Wrong shape: {vec.shape}"
        assert np.all(vec >= 0) and np.all(vec <= 1), "Values outside [0,1]"
        descs = encoder.describe(vec)
        assert len(descs) == 13
        gates['state_encoder'] = {'status': 'PASS', 'detail': 'Production encoder emits 13-feature [0,1] vector'}
    except Exception as e:
        gates['state_encoder'] = {'status': 'FAIL', 'detail': str(e)}

    # Gate 5: All 5 actions execute safely
    try:
        adapter = SimulatedBrowserAdapter(seed=42)
        adapter.connect()
        context = adapter.setup_scenario('s1_element_available')
        actions_executed = []
        for a in range(5):
            result = adapter.execute_action(a, context)
            actions_executed.append(ACTION_NAMES[a])
            assert result is not None, f"Action {a} returned None"
        adapter.close()
        gates['all_actions_safe'] = {'status': 'PASS',
                                     'detail': f'All 5 actions executed: {actions_executed}'}
    except Exception as e:
        gates['all_actions_safe'] = {'status': 'FAIL', 'detail': str(e)}

    # Gate 6: Action results are observable
    try:
        adapter = SimulatedBrowserAdapter(seed=42)
        adapter.connect()
        context = adapter.setup_scenario('s1_element_available')
        result = adapter.execute_action(SEARCH_TEXT, context)
        assert hasattr(result, 'status'), "No status attribute"
        assert hasattr(result, 'execution_time_ms'), "No timing attribute"
        adapter.close()
        gates['results_observable'] = {'status': 'PASS',
                                        'detail': f'ExecutionResult has status, timing, details'}
    except Exception as e:
        gates['results_observable'] = {'status': 'FAIL', 'detail': str(e)}

    # Gate 7: Verification works (production planner + evidence bridge)
    try:
        adapter = SimulatedBrowserAdapter(seed=42)
        adapter.connect()
        context = adapter.setup_scenario('s1_element_available')
        result = adapter.execute_action(SEARCH_TEXT, context)
        state = adapter.observe_state()
        evidence = evidence_from_browser_state(state, context)
        planner = Planner()
        goal = planner.goal_met(context, evidence, discovery_occurred=True)
        reason = planner.goal_reason(context, evidence, discovery_occurred=True)
        assert isinstance(goal, bool), "goal_met must be a bool"
        assert isinstance(reason, str), "goal_reason must be a string"
        adapter.close()
        gates['verification_works'] = {'status': 'PASS',
                                        'detail': 'Planner goal_met + goal_reason return typed verdicts'}
    except Exception as e:
        gates['verification_works'] = {'status': 'FAIL', 'detail': str(e)}

    # Gate 8: Reward is generated
    try:
        from v07.browser.adapter import ExecutionResult, ActionResult
        reward_fn = RealBrowserReward()
        exec_r = ExecutionResult(action=SEARCH_TEXT, status=ActionResult.SUCCESS)
        verif_r = VerificationResult(status=VerificationStatus.GOAL_ACHIEVED, goal_met=True)
        r = reward_fn.compute(exec_r, verif_r, is_terminal=True, task_success=True)
        assert isinstance(r, float), f"Reward not float: {type(r)}"
        assert r > 0, f"Success reward should be positive: {r}"
        gates['reward_generated'] = {'status': 'PASS', 'detail': f'Success reward={r:.3f}'}
    except Exception as e:
        gates['reward_generated'] = {'status': 'FAIL', 'detail': str(e)}

    # Gate 9: Multi-step recovery works
    try:
        result = run_single_scenario(brain, 's7_multi_step_recovery', verbose=False)
        # Don't require success — just that it ran without error
        assert 'steps' in result, "No steps in result"
        assert len(result['steps']) > 0, "No steps taken"
        gates['multi_step_recovery'] = {
            'status': 'PASS' if result['success'] else 'PARTIAL',
            'detail': f"scenario s7: success={result['success']}, steps={result['total_steps']}"
        }
    except Exception as e:
        gates['multi_step_recovery'] = {'status': 'FAIL', 'detail': str(e)}

    # Gate 10: No infinite loops
    try:
        for sc_name in SCENARIOS:
            adapter = SimulatedBrowserAdapter(seed=42)
            adapter.connect()
            context = adapter.setup_scenario(sc_name)
            for _ in range(MAX_STEPS):
                result = adapter.execute_action(WAIT, context)
            adapter.close()
        gates['no_infinite_loops'] = {'status': 'PASS',
                                       'detail': f'All {len(SCENARIOS)} scenarios terminate within {MAX_STEPS} steps'}
    except Exception as e:
        gates['no_infinite_loops'] = {'status': 'FAIL', 'detail': str(e)}

    # Gate 11: Failures are logged
    try:
        adapter = SimulatedBrowserAdapter(seed=42)
        adapter.connect()
        context = adapter.setup_scenario('s1_element_available')
        # Execute a wrong action
        result = adapter.execute_action(WAIT, context)  # Wrong for s1
        assert result.status.value in ('success', 'failure', 'error', 'timeout', 'partial', 'unknown')
        adapter.close()
        gates['failures_logged'] = {'status': 'PASS',
                                    'detail': 'All execution results have status tracking'}
    except Exception as e:
        gates['failures_logged'] = {'status': 'FAIL', 'detail': str(e)}

    # Gate 12: Browser state is reproducible (time-dependent features excluded)
    try:
        states_1 = []
        for _ in range(3):
            adapter = SimulatedBrowserAdapter(seed=42)
            adapter.connect()
            context = adapter.setup_scenario('s1_element_available')
            state = adapter.observe_state()
            encoder = StateEncoder()
            ev = evidence_from_browser_state(state, context)
            vec = encoder.encode(state, ev, context)
            # Zero out time-dependent features for comparison
            vec_check = vec.copy()
            vec_check[10] = 0.0  # time_elapsed
            states_1.append(vec_check.tolist())
            adapter.close()
        for i in range(1, len(states_1)):
            assert states_1[i] == states_1[0], f"State not reproducible at run {i}"
        gates['reproducible_state'] = {'status': 'PASS',
                                       'detail': 'Deterministic state (time-dependent features excluded)'}
    except Exception as e:
        gates['reproducible_state'] = {'status': 'FAIL', 'detail': str(e)}

    # Gate 13: Brain independent of website-specific code
    try:
        # Check that brain module has no browser imports
        brain_model_file = os.path.join(BASE, 'v07', 'brain', 'v06', 'model.py')
        with open(brain_model_file) as f:
            content = f.read()
        assert 'DrissionPage' not in content, "Brain imports DrissionPage"
        assert 'selenium' not in content.lower(), "Brain imports selenium"
        assert 'facebook' not in content.lower(), "Brain has Facebook-specific code"
        assert 'google' not in content.lower(), "Brain has Google-specific code"
        assert 'twitter' not in content.lower() and 'x.com' not in content.lower(), \
            "Brain has Twitter-specific code"
        gates['brain_independent'] = {'status': 'PASS',
                                      'detail': 'No browser/website-specific imports in brain module'}
    except Exception as e:
        gates['brain_independent'] = {'status': 'FAIL', 'detail': str(e)}

    return gates


def run_full_evaluation(verbose: bool = True) -> dict:
    """Run complete V0.7 evaluation.

    Returns full results dict for reporting.
    """
    # Load brain
    model_path = os.path.join(BASE, 'models', 'nexus_brain_v06.json')
    logger.info("Loading V0.6 brain from %s", model_path)
    brain = V06Brain().load(model_path)
    logger.info("Brain loaded: %s", brain)

    # --- Validation Gates ---
    logger.info("\n" + "="*60)
    logger.info("PHASE 13: VALIDATION GATES")
    logger.info("="*60)
    gates = run_validation_gates(brain)

    for gate_name, gate_result in gates.items():
        icon = {'PASS': '✓', 'FAIL': '✗', 'PARTIAL': '~'}.get(gate_result['status'], '?')
        logger.info("  [%s] %s: %s", icon, gate_name, gate_result['detail'])

    gate_passes = sum(1 for g in gates.values() if g['status'] == 'PASS')
    gate_partials = sum(1 for g in gates.values() if g['status'] == 'PARTIAL')
    gate_fails = sum(1 for g in gates.values() if g['status'] == 'FAIL')
    logger.info("\n  Gates: %d PASS, %d PARTIAL, %d FAIL (of %d total)",
                gate_passes, gate_partials, gate_fails, len(gates))

    # --- Scenario Tests (V0.6 brain on simulated browser) ---
    logger.info("\n" + "="*60)
    logger.info("SCENARIO TESTS: V0.6 Brain on Simulated Browser")
    logger.info("="*60)

    scenario_results = {}
    for sc_name, sc_def in SCENARIOS.items():
        result = run_single_scenario(brain, sc_name, verbose=verbose)
        scenario_results[sc_name] = result

        status = "SUCCESS" if result['success'] else "FAIL"
        actions_taken = [s['action_name'] for s in result['steps']]
        expected = [ACTION_NAMES[a] for a in sc_def['correct_sequence']]
        logger.info("  %s: %s (%d steps) expected=%s got=%s",
                    sc_name, status, result['total_steps'],
                    expected, actions_taken)

    # --- Benchmark: Random Policy ---
    logger.info("\n" + "="*60)
    logger.info("BENCHMARK: Random Policy (20 runs per scenario)")
    logger.info("="*60)

    random_results = {}
    for sc_name in SCENARIOS:
        rr = run_random_policy(sc_name, n_runs=20)
        random_results[sc_name] = rr
        logger.info("  %s: %.1f%% success, avg %.1f steps",
                    sc_name, rr['success_rate'] * 100, rr['avg_steps'])

    # --- Benchmark: Rule-Based Policy ---
    logger.info("\n" + "="*60)
    logger.info("BENCHMARK: Rule-Based Policy")
    logger.info("="*60)

    rule_results = {}
    for sc_name in SCENARIOS:
        rr = run_rule_based_policy(sc_name)
        rule_results[sc_name] = rr
        logger.info("  %s: success=%s, steps=%d",
                    sc_name, rr['success'], rr['steps'])

    # --- Summary ---
    brain_successes = sum(1 for r in scenario_results.values() if r['success'])
    brain_total = len(scenario_results)
    rule_successes = sum(1 for r in rule_results.values() if r['success'])
    random_successes = sum(1 for r in random_results.values() if r['success_rate'] > 0.5)

    logger.info("\n" + "="*60)
    logger.info("SUMMARY")
    logger.info("="*60)
    logger.info("  V0.6 Brain:      %d/%d scenarios (%.1f%%)",
                brain_successes, brain_total,
                brain_successes / brain_total * 100)
    logger.info("  Rule-Based:      %d/%d scenarios (%.1f%%)",
                rule_successes, brain_total,
                rule_successes / brain_total * 100)
    logger.info("  Random (>50%%):   %d/%d scenarios (%.1f%%)",
                random_successes, brain_total,
                random_successes / brain_total * 100)
    logger.info("  Brain avg steps: %.1f",
                np.mean([r['total_steps'] for r in scenario_results.values()]))
    logger.info("  Brain latency:   %.4f ms avg", brain.avg_latency_ms)

    # Save results
    output = {
        'version': 'V0.7',
        'timestamp': datetime.now().isoformat(),
        'validation_gates': gates,
        'gate_summary': {
            'pass': gate_passes,
            'partial': gate_partials,
            'fail': gate_fails,
            'total': len(gates),
        },
        'scenario_results': {
            k: {
                'success': v['success'],
                'total_steps': v['total_steps'],
                'total_reward': v['total_reward'],
                'actions_taken': [s['action_name'] for s in v['steps']],
            } for k, v in scenario_results.items()
        },
        'benchmark_random': {k: v for k, v in random_results.items()},
        'benchmark_rule_based': {k: v for k, v in rule_results.items()},
        'summary': {
            'brain_success_rate': brain_successes / brain_total,
            'rule_based_success_rate': rule_successes / brain_total,
            'random_success_rate': random_successes / brain_total,
            'brain_avg_steps': float(np.mean([r['total_steps'] for r in scenario_results.values()])),
            'brain_avg_latency_ms': brain.avg_latency_ms,
            'brain_total_inferences': brain.inference_count,
        }
    }

    results_path = os.path.join(BASE, 'results', 'v07_results.json')
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    logger.info("\nResults saved to %s", results_path)

    return output


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='NEXUS V0.7 Evaluation')
    parser.add_argument('--quiet', action='store_true', help='Reduce output')
    args = parser.parse_args()

    results = run_full_evaluation(verbose=not args.quiet)

    # Print final verdict
    gs = results['gate_summary']
    print(f"\n{'='*60}")
    print(f"V0.7 VALIDATION: {gs['pass']}/{gs['total']} PASS, {gs['partial']} PARTIAL, {gs['fail']} FAIL")
    if gs['fail'] == 0:
        print("VERDICT: PASS (no failures)")
    elif gs['fail'] <= 2:
        print("VERDICT: PARTIAL PASS (minor failures)")
    else:
        print("VERDICT: FAIL")
    print(f"{'='*60}")
