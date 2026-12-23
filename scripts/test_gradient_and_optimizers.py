"""
Cleanup Item 2: Gradient-norm measurements and optimizer comparison (Adam vs COBYLA)
Tests Ring-CNOT vs 0-CNOT on Pima Diabetes under:
1. Adam optimizer (200 steps, lr=0.05, lr_decay) with per-step gradient L2 norm logging.
2. COBYLA optimizer (500 iterations, long training).
Addresses whether 'barren plateaus' / vanishing gradients exist in this 4-qubit, 2-layer circuit.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
import pennylane as qml

from src.data_preprocessing import prepare_dataset

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)
SEEDS = [42, 123, 999, 101, 777]


def build_circuit(topology: str):
    dev = qml.device("default.qubit", wires=4)

    @qml.qnode(dev, interface="autograd")
    def circuit(x, weights):
        qml.AngleEmbedding(x, wires=range(4), rotation="Y")
        for l in range(2):
            for i in range(4):
                qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)
            if topology == "ring":
                stride = (l % 3) + 1
                for i in range(4):
                    qml.CNOT(wires=[i, (i + stride) % 4])
        return qml.expval(qml.PauliZ(0))

    return circuit


def run_adam_training(qnode, X_tr, y_tr, X_val, y_val, X_te, y_te, seed, steps=200, lr=0.05):
    from pennylane import numpy as pnp
    rng = np.random.RandomState(seed)
    w_init = pnp.array(rng.uniform(0, 2 * np.pi, size=(2, 4, 3)), requires_grad=True)
    b_init = pnp.array(0.0, requires_grad=True)

    def cost_fn(weights, bias):
        raw = qnode(X_tr, weights)
        z = pnp.clip(raw + bias, -30, 30)
        probs = 1.0 / (1.0 + pnp.exp(-z))
        eps = 1e-7
        return -pnp.mean(y_tr * pnp.log(probs + eps) + (1.0 - y_tr) * pnp.log(1.0 - probs + eps))

    opt = qml.AdamOptimizer(stepsize=lr)
    weights = w_init
    bias = b_init

    grad_norms = []
    for step in range(steps):
        grad_fn = qml.grad(cost_fn)
        g_w, g_b = grad_fn(weights, bias)
        g_norm = float(np.sqrt(np.sum(np.array(g_w)**2) + float(g_b)**2))
        grad_norms.append(g_norm)

        # Update
        (weights, bias), _ = opt.step_and_cost(cost_fn, weights, bias)

    # Val check
    val_raw = np.asarray(qnode(X_val, weights), dtype=float)
    val_p = 1.0 / (1.0 + np.exp(-np.clip(val_raw + float(bias), -30, 30)))
    flip = roc_auc_score(y_val, val_p) < 0.5

    # Test
    te_raw = np.asarray(qnode(X_te, weights), dtype=float)
    te_p = 1.0 / (1.0 + np.exp(-np.clip(te_raw + float(bias), -30, 30)))
    if flip:
        te_p = 1.0 - te_p

    auc = float(roc_auc_score(y_te, te_p))
    return auc, float(np.mean(grad_norms)), float(np.min(grad_norms)), float(np.max(grad_norms))


def run_cobyla_training(qnode, X_tr, y_tr, X_val, y_val, X_te, y_te, seed, maxiter=500):
    rng = np.random.RandomState(seed)
    n_params = 24
    init_p = np.append(rng.uniform(0, 2 * np.pi, size=n_params), 0.0)

    def loss_fn(p):
        w = p[:n_params].reshape((2, 4, 3))
        b = p[n_params]
        raw = np.asarray(qnode(X_tr, w), dtype=float)
        z = np.clip(raw + b, -30, 30)
        probs = 1.0 / (1.0 + np.exp(-z))
        eps = 1e-7
        return -np.mean(y_tr * np.log(probs + eps) + (1 - y_tr) * np.log(1 - probs + eps))

    res = minimize(loss_fn, init_p, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.2})
    best_w = res.x[:n_params].reshape((2, 4, 3))
    best_b = res.x[n_params]

    val_raw = np.asarray(qnode(X_val, best_w), dtype=float)
    val_p = 1.0 / (1.0 + np.exp(-np.clip(val_raw + best_b, -30, 30)))
    flip = roc_auc_score(y_val, val_p) < 0.5

    te_raw = np.asarray(qnode(X_te, best_w), dtype=float)
    te_p = 1.0 / (1.0 + np.exp(-np.clip(te_raw + best_b, -30, 30)))
    if flip:
        te_p = 1.0 - te_p

    return float(roc_auc_score(y_te, te_p))


def main():
    print("=" * 70)
    print("CLEANUP ITEM 2: GRADIENT NORM & OPTIMIZER TEST (ADAM vs COBYLA-500)")
    print("=" * 70)

    records = []
    for s in SEEDS:
        prep = prepare_dataset("pima", random_state=s)
        X_tr = prep.X_train_4q
        X_te = prep.X_test_4q
        y_tr = prep.y_train
        y_te = prep.y_test

        split = int(len(y_tr) * 0.8)
        tr_x, val_x = X_tr[:split], X_tr[split:]
        tr_y, val_y = y_tr[:split], y_tr[split:]

        for topo in ["0-cnot", "ring"]:
            qn = build_circuit(topo)

            # 1. Adam-200
            auc_adam, mean_g, min_g, max_g = run_adam_training(qn, tr_x, tr_y, val_x, val_y, X_te, y_te, s, steps=200, lr=0.05)
            # 2. COBYLA-500
            auc_cobyla = run_cobyla_training(qn, tr_x, tr_y, val_x, val_y, X_te, y_te, s, maxiter=500)

            records.append({
                "seed": s,
                "topology": topo,
                "auc_adam_200": auc_adam,
                "auc_cobyla_500": auc_cobyla,
                "mean_grad_norm": mean_g,
                "min_grad_norm": min_g,
                "max_grad_norm": max_g,
            })
            print(f"Seed {s:3d} | {topo:6s} | Adam AUC: {auc_adam:.4f} (Mean Grad: {mean_g:.4f}) | COBYLA-500 AUC: {auc_cobyla:.4f}")

    df = pd.DataFrame(records)
    csv_path = os.path.join(OUT_DIR, "cleanup_optimizer_gradient_audit.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved optimizer audit to {csv_path}")

    # Summary
    for topo, sub in df.groupby("topology"):
        print(f"\nSummary for {topo}:")
        print(f"  Adam-200 AUC:   {sub['auc_adam_200'].mean():.4f} +/- {stats.sem(sub['auc_adam_200']) * stats.t.ppf(0.975, df=4):.4f}")
        print(f"  COBYLA-500 AUC: {sub['auc_cobyla_500'].mean():.4f} +/- {stats.sem(sub['auc_cobyla_500']) * stats.t.ppf(0.975, df=4):.4f}")
        print(f"  Mean Grad Norm: {sub['mean_grad_norm'].mean():.4f} (Range: [{sub['min_grad_norm'].min():.4f}, {sub['max_grad_norm'].max():.4f}])")


if __name__ == "__main__":
    main()
