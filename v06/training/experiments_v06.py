"""BrowserClaw V0.6 - Controlled Experiment Suite

Runs diagnostic experiments (D0-D4) to prove V0.5 root causes,
then algorithm experiments (A-G) to find the best V0.6 configuration.

Each experiment changes ONE variable from the baseline.
All use identical env/features/actions/seeds for fair comparison.
"""

import sys
import os
import json
import time
import numpy as np
from datetime import datetime

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in [os.path.join(BASE, 'v04'), os.path.join(BASE, 'v01'),
          os.path.join(BASE, 'v06', 'core'), os.path.join(BASE, 'v06'), BASE]:
    if p not in sys.path:
        sys.path.insert(0, p)

from environment_v04 import (MultiStepEnvironmentV04, ACTION_NAMES, NUM_ACTIONS,
                               MAX_STEPS, WAIT, SEARCH_TEXT, SEARCH_ARIA, SCROLL,
                               REFIND_ELEMENT)
from scenarios_v04 import get_scenario_list
from core.neural_network import QNetwork, DuelingQNetwork
from core.optimizer import Adam
from core.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer

TRAINING_SEEDS = [42, 43, 44, 45, 46]
EVAL_SEEDS_OFFSET = 5000


def normalize_state(state):
    """Clip all features to [0, 1]. Fixes V06_AUDIT Finding #1."""
    return np.clip(state, 0.0, 1.0)


def make_network(cfg, seed):
    """Create network based on config."""
    common = dict(seed=seed, output_init=cfg.get('output_init', 'uniform'),
                  output_scale=cfg.get('output_scale', 0.01))
    if cfg.get('architecture') == 'dueling':
        return DuelingQNetwork(13, cfg['hidden_sizes'], 5, **common)
    return QNetwork([13] + cfg['hidden_sizes'] + [5], **common)


def make_buffer(cfg, seed):
    """Create replay buffer based on config."""
    cap = cfg.get('buffer_size', 10000)
    if cfg.get('use_per'):
        return PrioritizedReplayBuffer(capacity=cap, alpha=cfg.get('per_alpha', 0.6),
                                       beta_start=cfg.get('per_beta', 0.4),
                                       beta_frames=cfg.get('per_beta_frames', 50000),
                                       seed=seed)
    return ReplayBuffer(capacity=cap, seed=seed)


def train_dqn(cfg, seed, verbose=False):
    """Train a DQN agent with the given configuration.

    Returns dict with training stats and the trained network.
    """
    env = MultiStepEnvironmentV04(seed=seed, noise_level=0.1)
    online = make_network(cfg, seed)
    target = make_network(cfg, seed + 1)
    target.copy_from(online)
    buf = make_buffer(cfg, seed)
    rng = np.random.RandomState(seed)

    use_adam = cfg.get('use_adam', True)
    lr = cfg.get('lr', 0.00025)
    gamma = cfg.get('gamma', 0.95)
    eps_start = cfg.get('epsilon_start', 1.0)
    eps_end = cfg.get('epsilon_end', 0.05)
    eps_decay = cfg.get('epsilon_decay', 0.9985)
    tuf = cfg.get('target_update_freq', 2000)
    bs = cfg.get('batch_size', 32)
    warmup = cfg.get('buffer_warmup', 1000)
    double = cfg.get('double_dqn', False)
    normalize = cfg.get('normalize', False)
    use_per = cfg.get('use_per', False)
    n_eps = cfg.get('n_episodes', 5000)
    clip = cfg.get('grad_clip', None)

    if use_adam:
        opt = Adam(lr=lr, clip_norm=clip)
    else:
        opt = None

    epsilon = eps_start
    update_count = 0
    ep_rewards = []
    action_counts = np.zeros(5)
    q_stats = {'means': [], 'stds': [], 'maxs': [], 'mins': []}
    grad_norms = []

    for ep in range(n_eps):
        state = env.reset()
        if normalize:
            state = normalize_state(state)
        total_r = 0.0
        for step in range(MAX_STEPS):
            if rng.random() < epsilon:
                action = rng.randint(0, NUM_ACTIONS)
            else:
                q = online.forward(state.reshape(1, -1)).flatten()
                action = int(np.argmax(q))
            action_counts[action] += 1
            ns, reward, done, info = env.step(action)
            if normalize:
                ns = normalize_state(ns)
            buf.push(state, action, reward, ns, done)
            state = ns
            total_r += reward

            if len(buf) >= max(warmup, bs):
                if use_per:
                    s_b, a_b, r_b, ns_b, d_b, idx, wt = buf.sample(bs)
                else:
                    s_b, a_b, r_b, ns_b, d_b = buf.sample(bs)
                    wt = None

                if double:
                    oq = online.forward(ns_b)
                    best_a = np.argmax(oq, axis=1)
                    tq = target.forward(ns_b)
                    q_next = tq[np.arange(len(best_a)), best_a]
                else:
                    tq = target.forward(ns_b)
                    q_next = np.max(tq, axis=1)

                targets = np.where(d_b, r_b, r_b + gamma * q_next)
                online.forward(s_b)
                gw, gb = online.backward(a_b, targets, weights=wt)

                if use_per:
                    Q = online.cache['Q']
                    qp = Q[np.arange(len(a_b)), a_b]
                    td_errs = np.abs(qp - targets)
                    buf.update_priorities(idx, td_errs)
                    buf.frame += 1

                if use_adam:
                    nw, nb = opt.step(*online.get_parameters(), gw, gb)
                    online.set_parameters(nw, nb)
                else:
                    w, b = online.get_parameters()
                    for j in range(len(w)):
                        w[j] -= lr * gw[j]
                        b[j] -= lr * gb[j]
                    online.set_parameters(w, b)

                if clip and not use_adam:
                    gn = 0
                    for gw_j, gb_j in zip(gw, gb):
                        gn += np.sum(gw_j**2) + np.sum(gb_j**2)
                    grad_norms.append(np.sqrt(gn))

                update_count += 1
                if update_count % tuf == 0:
                    target.copy_from(online)

            if done:
                break

        epsilon = max(eps_end, epsilon * eps_decay)
        ep_rewards.append(total_r)

        if verbose and ep % 500 == 0:
            test_s = env.reset()
            if normalize:
                test_s = normalize_state(test_s)
            qs = online.forward(test_s.reshape(1, -1))
            q_stats['means'].append(float(np.mean(qs)))
            q_stats['stds'].append(float(np.std(qs)))
            q_stats['maxs'].append(float(np.max(qs)))
            q_stats['mins'].append(float(np.min(qs)))
            print(f"  Ep {ep:4d} eps={epsilon:.3f} reward={total_r:.2f} "
                  f"Q_mean={np.mean(qs):.3f} Q_std={np.std(qs):.3f}")

    return {
        'network': online,
        'ep_rewards': ep_rewards,
        'action_counts': action_counts.tolist(),
        'q_stats': q_stats,
        'grad_norms': grad_norms,
        'update_count': update_count,
        'final_epsilon': epsilon,
    }


def evaluate(net, seed, n_per=20, normalize=False, noise_level=0.1):
    """Evaluate network on all 10 scenarios. Returns detailed results."""
    env = MultiStepEnvironmentV04(seed=seed, noise_level=noise_level)
    scenarios = get_scenario_list()
    per_scenario = {}
    total_succ = 0
    total_episodes = 0
    total_reward = 0.0
    total_steps = 0
    action_dist = np.zeros(5)

    for sc in scenarios:
        sc_succ = 0
        sc_reward = 0.0
        sc_steps = 0
        for _ in range(n_per):
            state = env.reset(scenario=sc)
            if normalize:
                state = normalize_state(state)
            for step in range(MAX_STEPS):
                q = net.forward(state.reshape(1, -1)).flatten()
                action = int(np.argmax(q))
                action_dist[action] += 1
                state, r, done, info = env.step(action)
                if normalize:
                    state = normalize_state(state)
                sc_steps += 1
                sc_reward += r
                if done:
                    break
            if info.get('result') == 'success':
                sc_succ += 1
                total_succ += 1
            total_episodes += 1
        per_scenario[sc] = round(sc_succ / n_per, 4)
        total_reward += sc_reward
        total_steps += sc_steps

    return {
        'success_rate': round(total_succ / total_episodes, 4),
        'per_scenario': per_scenario,
        'avg_reward': round(total_reward / total_episodes, 4),
        'avg_steps': round(total_steps / total_episodes, 2),
        'action_distribution': action_dist.tolist(),
    }


# ============================================================
# EXPERIMENT CONFIGURATIONS
# ============================================================

BASELINE = {
    'architecture': 'standard', 'hidden_sizes': [24, 24],
    'double_dqn': False, 'use_per': False,
    'normalize': True,
    'use_adam': True, 'lr': 0.001,
    'gamma': 0.7,
    'epsilon_start': 1.0, 'epsilon_end': 0.05, 'epsilon_decay': 0.9985,
    'target_update_freq': 500,
    'batch_size': 32, 'buffer_size': 10000, 'buffer_warmup': 500,
    'grad_clip': 10.0,
    'output_init': 'uniform', 'output_scale': 0.01,
    'n_episodes': 5000,
}

EXPERIMENTS = {
    # --- DIAGNOSTIC: Prove V0.5 root causes ---
    'D0_v05_exact': {
        'description': 'V0.5 exact reproduction (no fixes)',
        'architecture': 'standard', 'hidden_sizes': [24, 24],
        'double_dqn': False, 'use_per': False, 'normalize': False,
        'use_adam': False, 'lr': 0.01,
        'gamma': 0.95,
        'epsilon_start': 1.0, 'epsilon_end': 0.05, 'epsilon_decay': 0.999,
        'target_update_freq': 100,
        'batch_size': 32, 'buffer_size': 10000, 'buffer_warmup': 32,
        'grad_clip': None,
        'output_init': 'he', 'output_scale': 0.01,
        'n_episodes': 5000,
        'seeds': [42],  # single seed for diagnostics
    },
    'D1_normalize': {
        'description': 'V0.5 + input normalization ONLY',
        'architecture': 'standard', 'hidden_sizes': [24, 24],
        'double_dqn': False, 'use_per': False, 'normalize': True,
        'use_adam': False, 'lr': 0.01,
        'gamma': 0.95,
        'epsilon_start': 1.0, 'epsilon_end': 0.05, 'epsilon_decay': 0.999,
        'target_update_freq': 100,
        'batch_size': 32, 'buffer_size': 10000, 'buffer_warmup': 32,
        'grad_clip': None,
        'output_init': 'he', 'output_scale': 0.01,
        'n_episodes': 5000, 'seeds': [42],
    },
    'D2_zero_init': {
        'description': 'V0.5 + Q-value zero init ONLY',
        'architecture': 'standard', 'hidden_sizes': [24, 24],
        'double_dqn': False, 'use_per': False, 'normalize': False,
        'use_adam': False, 'lr': 0.01,
        'gamma': 0.95,
        'epsilon_start': 1.0, 'epsilon_end': 0.05, 'epsilon_decay': 0.999,
        'target_update_freq': 100,
        'batch_size': 32, 'buffer_size': 10000, 'buffer_warmup': 32,
        'grad_clip': None,
        'output_init': 'zero', 'output_scale': 0.01,
        'n_episodes': 5000, 'seeds': [42],
    },
    'D3_adam_lr': {
        'description': 'V0.5 + Adam lr=0.00025 ONLY',
        'architecture': 'standard', 'hidden_sizes': [24, 24],
        'double_dqn': False, 'use_per': False, 'normalize': False,
        'use_adam': True, 'lr': 0.00025,
        'gamma': 0.95,
        'epsilon_start': 1.0, 'epsilon_end': 0.05, 'epsilon_decay': 0.999,
        'target_update_freq': 100,
        'batch_size': 32, 'buffer_size': 10000, 'buffer_warmup': 32,
        'grad_clip': None,
        'output_init': 'he', 'output_scale': 0.01,
        'n_episodes': 5000, 'seeds': [42],
    },
    'D4_all_fixes': {
        'description': 'V0.5 + all 3 CRITICAL fixes (norm+zero_init+Adam)',
        'architecture': 'standard', 'hidden_sizes': [24, 24],
        'double_dqn': False, 'use_per': False, 'normalize': True,
        'use_adam': True, 'lr': 0.00025,
        'gamma': 0.95,
        'epsilon_start': 1.0, 'epsilon_end': 0.05, 'epsilon_decay': 0.999,
        'target_update_freq': 100,
        'batch_size': 32, 'buffer_size': 10000, 'buffer_warmup': 32,
        'grad_clip': None,
        'output_init': 'zero', 'output_scale': 0.01,
        'n_episodes': 5000, 'seeds': [42],
    },
    # --- MAIN EXPERIMENTS: Algorithm improvements on fixed base ---
    'A_fixed_dqn': {
        'description': 'Fixed DQN (all critical fixes + clip + epsilon + warmup)',
        **BASELINE, 'seeds': TRAINING_SEEDS,
    },
    'B_double_dqn': {
        'description': 'A + Double DQN',
        **BASELINE, 'double_dqn': True, 'seeds': TRAINING_SEEDS,
    },
    'C_dueling': {
        'description': 'A + Dueling DQN',
        **{k: v for k, v in BASELINE.items() if k != 'architecture'},
        'architecture': 'dueling', 'seeds': TRAINING_SEEDS,
    },
    'D_double_dueling': {
        'description': 'A + Double + Dueling DQN',
        **{k: v for k, v in BASELINE.items() if k != 'architecture'},
        'architecture': 'dueling', 'double_dqn': True, 'seeds': TRAINING_SEEDS,
    },
    'E_improved_replay': {
        'description': 'D + larger buffer (20k) + longer warmup (2k)',
        **{k: v for k, v in BASELINE.items() if k not in ('architecture', 'double_dqn',
            'buffer_size', 'buffer_warmup')},
        'architecture': 'dueling', 'double_dqn': True,
        'buffer_size': 20000, 'buffer_warmup': 2000, 'seeds': TRAINING_SEEDS,
    },
    'F_per': {
        'description': 'D + PER (alpha=0.6)',
        **{k: v for k, v in BASELINE.items() if k not in ('architecture', 'double_dqn', 'use_per')},
        'architecture': 'dueling', 'double_dqn': True, 'use_per': True,
        'seeds': TRAINING_SEEDS,
    },
    'G_final_v06': {
        'description': 'V0.6 FINAL: Double+Dueling+gamma=0.7+optimal config',
        'architecture': 'dueling', 'hidden_sizes': [24, 24],
        'double_dqn': True, 'use_per': False, 'normalize': True,
        'use_adam': True, 'lr': 0.001,
        'gamma': 0.7,
        'epsilon_start': 1.0, 'epsilon_end': 0.05, 'epsilon_decay': 0.9985,
        'target_update_freq': 500,
        'batch_size': 32, 'buffer_size': 10000, 'buffer_warmup': 500,
        'grad_clip': 10.0,
        'output_init': 'uniform', 'output_scale': 0.01,
        'n_episodes': 5000, 'seeds': TRAINING_SEEDS,
    },
    # --- HYPERPARAMETER SWEEP (diagnose WAIT collapse) ---
    'H1_high_lr': {
        'description': 'A + lr=0.001 (4x higher)',
        **BASELINE, 'lr': 0.001, 'seeds': [42],
    },
    'H2_freq_target': {
        'description': 'A + target_update_freq=500',
        **BASELINE, 'target_update_freq': 500, 'seeds': [42],
    },
    'H3_long_train': {
        'description': 'A + 20000 episodes',
        **BASELINE, 'n_episodes': 20000, 'seeds': [42],
    },
    'H4_wider_48': {
        'description': 'A + hidden_sizes=[48,48] (2413 params)',
        **{k: v for k, v in BASELINE.items() if k != 'hidden_sizes'},
        'hidden_sizes': [48, 48], 'seeds': [42],
    },
    'H5_combined': {
        'description': 'lr=0.001 + tuf=500 + hidden=[48,48] + n_eps=10000',
        'architecture': 'standard', 'hidden_sizes': [48, 48],
        'double_dqn': False, 'use_per': False, 'normalize': True,
        'use_adam': True, 'lr': 0.001,
        'gamma': 0.95,
        'epsilon_start': 1.0, 'epsilon_end': 0.05, 'epsilon_decay': 0.9985,
        'target_update_freq': 500,
        'batch_size': 32, 'buffer_size': 10000, 'buffer_warmup': 500,
        'grad_clip': 10.0,
        'output_init': 'uniform', 'output_scale': 0.01,
        'n_episodes': 10000, 'seeds': [42],
    },
    'H6_best_dueling': {
        'description': 'Dueling + lr=0.001 + tuf=500 + n_eps=10000',
        'architecture': 'dueling', 'hidden_sizes': [48, 48],
        'double_dqn': True, 'use_per': False, 'normalize': True,
        'use_adam': True, 'lr': 0.001,
        'gamma': 0.95,
        'epsilon_start': 1.0, 'epsilon_end': 0.05, 'epsilon_decay': 0.9985,
        'target_update_freq': 500,
        'batch_size': 32, 'buffer_size': 10000, 'buffer_warmup': 500,
        'grad_clip': 10.0,
        'output_init': 'uniform', 'output_scale': 0.01,
        'n_episodes': 10000, 'seeds': [42],
    },
    # --- BOOTSTRAP DIAGNOSTIC ---
    'H7_gamma0': {
        'description': 'gamma=0 (no bootstrap at all — pure immediate reward)',
        **{k: v for k, v in BASELINE.items() if k != 'gamma'},
        'gamma': 0.0, 'seeds': [42],
    },
    'H8_gamma05': {
        'description': 'gamma=0.5 (reduced bootstrap)',
        **{k: v for k, v in BASELINE.items() if k != 'gamma'},
        'gamma': 0.5, 'seeds': [42],
    },
    'H9_gamma07': {
        'description': 'gamma=0.7 (moderate bootstrap)',
        **{k: v for k, v in BASELINE.items() if k != 'gamma'},
        'gamma': 0.7, 'seeds': [42],
    },
    'H10_gamma08': {
        'description': 'gamma=0.8',
        **{k: v for k, v in BASELINE.items() if k != 'gamma'},
        'gamma': 0.8, 'seeds': [42],
    },
    'H11_gamma09': {
        'description': 'gamma=0.9',
        **{k: v for k, v in BASELINE.items() if k != 'gamma'},
        'gamma': 0.9, 'seeds': [42],
    },
}


def run_single_experiment(exp_name, cfg, seed, verbose=False):
    """Run one experiment with one seed. Returns results dict."""
    t0 = time.time()
    result = train_dqn(cfg, seed, verbose=verbose)
    train_time = time.time() - t0

    net = result['network']
    normalize = cfg.get('normalize', False)
    nparams = net.count_parameters()

    # Evaluate on held-out seed
    eval_seed = seed + EVAL_SEEDS_OFFSET
    eval_result = evaluate(net, eval_seed, n_per=20, normalize=normalize)

    return {
        'seed': seed,
        'n_params': nparams,
        'train_time_sec': round(train_time, 2),
        'final_epsilon': round(result['final_epsilon'], 6),
        'update_count': result['update_count'],
        'mean_train_reward': round(float(np.mean(result['ep_rewards'][-500:])), 4),
        'action_distribution': result['action_counts'],
        'success_rate': eval_result['success_rate'],
        'per_scenario': eval_result['per_scenario'],
        'avg_eval_reward': eval_result['avg_reward'],
        'avg_eval_steps': eval_result['avg_steps'],
        'eval_action_dist': eval_result['action_distribution'],
        'q_stats_final': result['q_stats'],
    }


def run_all_experiments(exp_filter=None):
    """Run the full experiment suite."""
    all_results = {}
    t_start = time.time()

    for exp_name, cfg in EXPERIMENTS.items():
        if exp_filter and exp_name not in exp_filter:
            continue
        seeds = cfg.get('seeds', TRAINING_SEEDS)
        is_diag = exp_name.startswith('D')
        verbose = is_diag

        print(f"\n{'='*60}")
        print(f"Experiment: {exp_name}")
        print(f"  {cfg['description']}")
        print(f"  Architecture: {cfg.get('architecture', 'standard')}")
        print(f"  Seeds: {seeds}")
        print(f"{'='*60}")

        seed_results = []
        for seed in seeds:
            print(f"  Seed {seed}...", end=' ', flush=True)
            r = run_single_experiment(exp_name, cfg, seed, verbose=verbose)
            print(f"success={r['success_rate']:.4f}  time={r['train_time_sec']}s")
            seed_results.append(r)

        accs = [r['success_rate'] for r in seed_results]
        mean_acc = float(np.mean(accs))
        std_acc = float(np.std(accs))

        all_results[exp_name] = {
            'description': cfg['description'],
            'config': {k: v for k, v in cfg.items() if k != 'seeds'},
            'seed_results': seed_results,
            'mean_success_rate': round(mean_acc, 4),
            'std_success_rate': round(std_acc, 4),
            'n_params': seed_results[0]['n_params'],
            'total_time_sec': round(time.time() - t_start, 2),
            'beats_v04': mean_acc > 0.64,
            'beats_random': mean_acc > 0.20,
        }

        print(f"  >> Mean: {mean_acc:.4f} +/- {std_acc:.4f}  "
              f"{'BEATS V0.4!' if mean_acc > 0.64 else 'below V0.4'}")

    # Save
    out = {
        'version': 'V0.6', 'timestamp': datetime.now().isoformat(),
        'experiments': all_results,
    }
    rdir = os.path.join(BASE, 'results')
    os.makedirs(rdir, exist_ok=True)
    with open(os.path.join(rdir, 'v06_experiments.json'), 'w') as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nResults saved to results/v06_experiments.json")
    return all_results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', nargs='+', default=None,
                       help='Run specific experiments only (e.g. D0_v05_exact A_fixed_dqn)')
    parser.add_argument('--diag', action='store_true', help='Run diagnostics only')
    args = parser.parse_args()

    if args.diag:
        run_all_experiments(exp_filter=['D0_v05_exact', 'D1_normalize',
                                        'D2_zero_init', 'D3_adam_lr', 'D4_all_fixes'])
    elif args.exp:
        run_all_experiments(exp_filter=args.exp)
    else:
        run_all_experiments()
