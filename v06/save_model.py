import sys, os, json, numpy as np
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, 'v04'))
sys.path.insert(0, os.path.join(BASE, 'v06', 'core'))
from environment_v04 import MultiStepEnvironmentV04, MAX_STEPS
from scenarios_v04 import get_scenario_list
from core.neural_network import DuelingQNetwork

# Train final V0.6 model (same config as F_per)
from training.experiments_v06 import EXPERIMENTS, train_dqn, normalize_state

cfg = EXPERIMENTS['F_per'].copy()
cfg['seeds'] = [42]  # single seed for model save
cfg['n_episodes'] = 5000

print('Training V0.6 final model (seed 42)...')
result = train_dqn(cfg, 42, verbose=False)
net = result['network']

# Save
mpath = os.path.join(BASE, 'models', 'browserclaw_brain_v06.json')
os.makedirs(os.path.dirname(mpath), exist_ok=True)
data = {}
weights, biases = net.get_parameters()
data['shared_w'] = [w.tolist() for w in weights[:len(net.shared_w)]]
data['shared_b'] = [b.tolist() for b in biases[:len(net.shared_b)]]
data['W_V'] = net.W_V.tolist()
data['W_A'] = net.W_A.tolist()
data['b_V'] = net.b_V.tolist()
data['b_A'] = net.b_A.tolist()
data['config'] = {'architecture': 'dueling', 'hidden_sizes': [24, 24], 'output_size': 5,
               'input_size': 13, 'n_params': net.count_parameters(),
               'gamma': 0.7, 'lr': 0.001}
with open(mpath, 'w') as f:
    json.dump(data, f, indent=2)
print(f'Model saved to {mpath}')

# Inference latency
import time
test = np.random.RandomState(42).rand(1, 13)
latencies = []
for _ in range(10000):
    t0 = time.perf_counter()
    _ = net.forward(test)
    latencies.append((time.perf_counter() - t0) * 1000)
print(f'Inference: {np.mean(latencies):.4f} ms (std={np.std(latencies):.4f})')
print(f'Parameters: {net.count_parameters()}')
print(f'Model size: {os.path.getsize(mpath)} bytes')

# Noise robustness
print('\nNoise Robustness:')
for noise in [0.0, 0.05, 0.1, 0.15, 0.2]:
    env = MultiStepEnvironmentV04(seed=100, noise_level=noise)
    scenarios = get_scenario_list()
    succ, tot = 0, 0
    for sc in scenarios:
        for _ in range(20):
            state = env.reset(scenario=sc)
            state = normalize_state(state)
            for step in range(MAX_STEPS):
                q = net.forward(state.reshape(1, -1)).flatten()
                a = int(np.argmax(q))
                state, r, done, info = env.step(a)
                state = normalize_state(state)
                if done: break
            if info.get('result') == 'success': succ += 1
            tot += 1
    print(f'  noise={noise}: {succ/tot:.2%}')
