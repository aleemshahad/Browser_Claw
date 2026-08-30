import numpy as np, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'v06'))

from v06.core.neural_network import QNetwork, DuelingQNetwork


def gradient_check(network, X, actions, target_q, eps=1e-5, name='net'):
    """Numerical gradient check. Returns True if all params pass."""
    network.forward(X)
    gw, gb = network.backward(actions, target_q)
    weights, biases = network.get_parameters()
    all_pass = True

    for idx, (w, g) in enumerate(zip(weights, gw)):
        ng = np.zeros_like(w)
        it = np.nditer(w, flags=['multi_index'])
        while not it.finished:
            ix = it.multi_index
            orig = w[ix]
            w[ix] = orig + eps
            lw, lb = network.get_parameters()
            network.set_parameters(weights, biases)
            # Need to temporarily modify
            w[ix] = orig + eps
            lp = float(network.compute_loss(network.forward(X), target_q, actions))
            w[ix] = orig - eps
            lm = float(network.compute_loss(network.forward(X), target_q, actions))
            ng[ix] = (lp - lm) / (2 * eps)
            w[ix] = orig
            it.iternext()
        # Restore
        network.set_parameters(weights, biases)
        d = np.abs(g - ng)
        dn = np.maximum(np.abs(g) + np.abs(ng), 1e-8)
        mre = float(np.max(d / dn))
        status = 'PASS' if mre < 1e-4 else 'FAIL'
        print(f"  {name}_W{idx}: max_rel_err={mre:.2e} [{status}] shape={w.shape}")
        if status == 'FAIL':
            all_pass = False

    for idx, (b, g) in enumerate(zip(biases, gb)):
        ng = np.zeros_like(b)
        for j in range(len(b)):
            orig = b[j]
            b[j] = orig + eps
            lp = float(network.compute_loss(network.forward(X), target_q, actions))
            b[j] = orig - eps
            lm = float(network.compute_loss(network.forward(X), target_q, actions))
            ng[j] = (lp - lm) / (2 * eps)
            b[j] = orig
        d = np.abs(g - ng)
        dn = np.maximum(np.abs(g) + np.abs(ng), 1e-8)
        mre = float(np.max(d / dn))
        status = 'PASS' if mre < 1e-4 else 'FAIL'
        print(f"  {name}_b{idx}: max_rel_err={mre:.2e} [{status}] shape={b.shape}")
        if status == 'FAIL':
            all_pass = False

    return all_pass


def main():
    rng = np.random.RandomState(42)
    X = rng.randn(10, 13)
    actions = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    tq = rng.randn(10) * 0.5

    print("=== QNetwork (standard, uniform init) ===")
    qn = QNetwork([13, 24, 24, 5], seed=42, output_init='uniform', output_scale=0.01)
    qn.compute_loss = lambda pred, tgt, act: float(np.mean((pred[np.arange(len(act)), act] - tgt) ** 2))
    ok1 = gradient_check(qn, X, actions, tq, name='QNet_standard')

    print("\n=== DuelingQNetwork (uniform init) ===")
    dn = DuelingQNetwork(13, [24, 24], 5, seed=42, output_init='uniform', output_scale=0.01)
    dn.compute_loss = lambda pred, tgt, act: float(np.mean((pred[np.arange(len(act)), act] - tgt) ** 2))
    ok2 = gradient_check(dn, X, actions, tq, name='Dueling')

    print(f"\n{'='*50}")
    print(f"QNetwork: {'PASS' if ok1 else 'FAIL'}")
    print(f"DuelingQNetwork: {'PASS' if ok2 else 'FAIL'}")
    print(f"Overall: {'PASS' if (ok1 and ok2) else 'FAIL'}")

    if not (ok1 and ok2):
        print("\n*** GRADIENT CHECK FAILED. STOPPING. ***")
        sys.exit(1)

    print(f"\nQNetwork params: {qn.count_parameters()}")
    print(f"DuelingQNetwork params: {dn.count_parameters()}")


if __name__ == '__main__':
    main()