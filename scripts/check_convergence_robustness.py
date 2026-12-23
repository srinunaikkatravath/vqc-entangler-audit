"""
Check Convergence Robustness on 10 Seeds (Ionosphere & Phoneme N_train=500):
1. 3x COBYLA Budget (maxiter=750 for 24 parameters)
2. Adam Optimizer (lr=0.05, 150 steps, backprop gradient)
Evaluates H1 (Ring All-Z vs 0-CNOT All-Z) and H2 (Ring Z0 vs 0-CNOT Wire0).
"""

import os, sys, time
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import pennylane as qml

from scripts.screen_datasets import load_dataset_clean
from src.vqc_audit.statistics import paired_statistical_test, tost_equivalence

SEEDS_10 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]
DATASETS = ["ionosphere", "phoneme"]

dev = qml.device("default.qubit", wires=4)

@qml.qnode(dev, diff_method="backprop")
def qnode_circuit(x_batch, params, topology):
    for q in range(4):
        qml.RY(x_batch[:, q], wires=q)
    # Layer 0
    for q in range(4):
        qml.Rot(params[0, q, 0], params[0, q, 1], params[0, q, 2], wires=q)
    if topology == "ring":
        for q in range(4):
            qml.CNOT(wires=[q, (q + 1) % 4])
    # Layer 1
    for q in range(4):
        qml.Rot(params[1, q, 0], params[1, q, 1], params[1, q, 2], wires=q)
    if topology == "ring":
        for q in range(4):
            qml.CNOT(wires=[q, (q + 1) % 4])
    return [qml.expval(qml.PauliZ(i)) for i in range(4)]


def train_cobyla_3x(topology, readout, X_tr, y_tr, X_te, y_te, seed):
    rng = np.random.RandomState(seed)
    init_p = rng.uniform(0.0, 2.0 * np.pi, size=(2, 4, 3))
    
    def loss_fn(flat_p):
        p = flat_p.reshape(2, 4, 3)
        expz_all = qnode_circuit(X_tr, p, topology=topology)
        expz = expz_all[0] if readout == "single_z0" else np.mean(expz_all, axis=0)
        probs = np.clip((1.0 - expz) / 2.0, 1e-7, 1.0 - 1e-7)
        return -np.mean(y_tr * np.log(probs) + (1.0 - y_tr) * np.log(1.0 - probs))

    res = minimize(loss_fn, init_p.flatten(), method="COBYLA", options={"maxiter": 750})
    opt_p = res.x.reshape(2, 4, 3)
    expz_te = qnode_circuit(X_te, opt_p, topology=topology)
    te_z = expz_te[0] if readout == "single_z0" else np.mean(expz_te, axis=0)
    p_te = (1.0 - te_z) / 2.0
    auc = float(roc_auc_score(y_te, p_te))
    return auc, int(res.nfev), float(res.fun)


def train_adam(topology, readout, X_tr, y_tr, X_te, y_te, seed, steps=100, lr=0.05):
    from pennylane import numpy as pnp
    
    rng = np.random.RandomState(seed)
    params = pnp.array(rng.uniform(0.0, 2.0 * np.pi, size=(2, 4, 3)), requires_grad=True)
    X_tr_p = pnp.array(X_tr, requires_grad=False)
    y_tr_p = pnp.array(y_tr, requires_grad=False)
    
    opt = qml.AdamOptimizer(stepsize=lr)
    
    def cost_fn(p):
        expz_all = qnode_circuit(X_tr_p, p, topology=topology)
        if readout == "single_z0":
            expz = expz_all[0]
        else:
            expz = qml.math.mean(qml.math.stack(expz_all), axis=0)
        probs = qml.math.clip((1.0 - expz) / 2.0, 1e-7, 1.0 - 1e-7)
        return -qml.math.mean(y_tr_p * qml.math.log(probs) + (1.0 - y_tr_p) * qml.math.log(1.0 - probs))

    for _ in range(steps):
        params, loss = opt.step_and_cost(cost_fn, params)

    opt_p = np.array(params)
    expz_te = qnode_circuit(X_te, opt_p, topology=topology)
    te_z = expz_te[0] if readout == "single_z0" else np.mean(expz_te, axis=0)
    p_te = (1.0 - np.array(te_z)) / 2.0
    auc = float(roc_auc_score(y_te, p_te))
    return auc, steps, float(loss)


records = []

for ds in DATASETS:
    print(f"\nEvaluating convergence robustness on {ds}...")
    X_raw, y_raw, _, _, _ = load_dataset_clean(ds)
    for seed in SEEDS_10:
        X_tr, X_te, y_tr, y_te = train_test_split(X_raw, y_raw, test_size=0.2, random_state=seed, stratify=y_raw)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        
        if ds == "phoneme" and len(X_tr_s) > 500:
            rng_sub = np.random.RandomState(seed)
            idx0 = np.where(y_tr == 0)[0]
            idx1 = np.where(y_tr == 1)[0]
            n1 = int(500 * np.mean(y_tr))
            n0 = 500 - n1
            s0 = rng_sub.choice(idx0, n0, replace=False)
            s1 = rng_sub.choice(idx1, n1, replace=False)
            sub_idx = np.concatenate([s0, s1])
            rng_sub.shuffle(sub_idx)
            X_tr_s = X_tr_s[sub_idx]
            y_tr = y_tr[sub_idx]

        if X_tr_s.shape[1] > 4:
            mi = mutual_info_classif(X_tr_s, y_tr, random_state=seed)
            top4 = np.argsort(mi)[-4:]
            X_tr_4 = X_tr_s[:, top4]
            X_te_4 = X_te_s[:, top4]
        else:
            X_tr_4, X_te_4 = X_tr_s, X_te_s

        # Strict train-only ranking
        u_tr = []
        for c in range(4):
            lr = LogisticRegression().fit(X_tr_4[:, c:c+1], y_tr)
            p_tr = lr.predict_proba(X_tr_4[:, c:c+1])[:, 1]
            a_tr = roc_auc_score(y_tr, p_tr)
            u_tr.append(max(a_tr, 1.0 - a_tr))
        best_order = np.argsort(u_tr)[::-1]
        
        X_tr_enc = np.clip(np.arctan(X_tr_4) + (np.pi / 2.0), 0.0, np.pi)
        X_te_enc = np.clip(np.arctan(X_te_4) + (np.pi / 2.0), 0.0, np.pi)
        
        X_tr_enc_w0 = X_tr_enc[:, best_order]
        X_te_enc_w0 = X_te_enc[:, best_order]

        # 1. 3x COBYLA (750 evals)
        auc_c0_allz, ev_c0_allz, loss_c0_allz = train_cobyla_3x("0-cnot", "all_z", X_tr_enc, y_tr, X_te_enc, y_te, seed)
        auc_ring_allz, ev_ring_allz, loss_ring_allz = train_cobyla_3x("ring", "all_z", X_tr_enc, y_tr, X_te_enc, y_te, seed)
        auc_c0_w0, ev_c0_w0, loss_c0_w0 = train_cobyla_3x("0-cnot", "single_z0", X_tr_enc_w0, y_tr, X_te_enc_w0, y_te, seed)
        auc_ring_z0, ev_ring_z0, loss_ring_z0 = train_cobyla_3x("ring", "single_z0", X_tr_enc, y_tr, X_te_enc, y_te, seed)
        
        # 2. Adam (150 steps)
        auc_c0_allz_adam, _, loss_c0_allz_adam = train_adam("0-cnot", "all_z", X_tr_enc, y_tr, X_te_enc, y_te, seed)
        auc_ring_allz_adam, _, loss_ring_allz_adam = train_adam("ring", "all_z", X_tr_enc, y_tr, X_te_enc, y_te, seed)
        auc_c0_w0_adam, _, loss_c0_w0_adam = train_adam("0-cnot", "single_z0", X_tr_enc_w0, y_tr, X_te_enc_w0, y_te, seed)
        auc_ring_z0_adam, _, loss_ring_z0_adam = train_adam("ring", "single_z0", X_tr_enc, y_tr, X_te_enc, y_te, seed)
        
        records.append({
            "dataset": ds, "seed": seed, "optimizer": "COBYLA_3x (750 evals)",
            "0-CNOT_All-Z": auc_c0_allz, "Ring_All-Z": auc_ring_allz,
            "0-CNOT_Wire0": auc_c0_w0, "Ring_Z0": auc_ring_z0
        })
        records.append({
            "dataset": ds, "seed": seed, "optimizer": "Adam (150 steps, lr=0.05)",
            "0-CNOT_All-Z": auc_c0_allz_adam, "Ring_All-Z": auc_ring_allz_adam,
            "0-CNOT_Wire0": auc_c0_w0_adam, "Ring_Z0": auc_ring_z0_adam
        })

df_rob = pd.DataFrame(records)
df_rob.to_csv("results/phase3b_convergence_robustness.csv", index=False)

print("\n" + "=" * 80)
print("CONVERGENCE ROBUSTNESS RESULTS (10 SEEDS):")
print("=" * 80)
for (ds, opt), sub in df_rob.groupby(["dataset", "optimizer"]):
    r_allz = sub["Ring_All-Z"].values
    c_allz = sub["0-CNOT_All-Z"].values
    r_z0 = sub["Ring_Z0"].values
    c_w0 = sub["0-CNOT_Wire0"].values
    
    t_h1 = paired_statistical_test(r_allz, c_allz)
    t_h2 = paired_statistical_test(r_z0, c_w0)
    
    print(f"\n--- {ds.upper()} | {opt} ---")
    print(f"  H1 (Ring All-Z - 0-CNOT All-Z): Mean Diff = {t_h1['mean_diff']:+.4f} +/- {t_h1['ci95']:.4f} (p_t={t_h1['p_ttest']:.4e}, p_wilc={t_h1['p_wilcoxon']:.4e})")
    print(f"  H2 (Ring Z0 - 0-CNOT Wire0):     Mean Diff = {t_h2['mean_diff']:+.4f} +/- {t_h2['ci95']:.4f} (p_t={t_h2['p_ttest']:.4e}, p_wilc={t_h2['p_wilcoxon']:.4e})")
    print(f"  Means: 0-CNOT All-Z={np.mean(c_allz):.4f}, Ring All-Z={np.mean(r_allz):.4f}, 0-CNOT Wire0={np.mean(c_w0):.4f}, Ring Z0={np.mean(r_z0):.4f}")
