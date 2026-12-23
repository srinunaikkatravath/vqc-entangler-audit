"""
Empirical unit timing benchmark for Phase 4A (Reduced Scope).
Measures exact time for:
- 3-way split: Train (60%), Validation (20%), Test (20%)
- Single converged fit (250 COBYLA evals)
- Importance scoring evaluation (LOGO, Fisher, Vitality) on validation split
- Full workload runtime projection.
"""

import os
import sys
import time
import numpy as np
import pennylane as qml
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

from scripts.screen_datasets import load_dataset_clean

DATASETS = ["synthetic_interaction", "ionosphere", "phoneme"]


def time_dataset_unit(ds_name: str, seed: int = 42):
    X_raw, y_raw, _, _, _ = load_dataset_clean(ds_name)

    # 3-way split: 60% Train, 20% Val, 20% Test
    X_tr_full, X_test, y_tr_full, y_test = train_test_split(
        X_raw, y_raw, test_size=0.20, random_state=seed, stratify=y_raw
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tr_full, y_tr_full, test_size=0.25, random_state=seed, stratify=y_tr_full
    )  # 0.25 of 0.80 = 0.20 of total

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_te_s = scaler.transform(X_test)

    # Phoneme subsample to N_train=500
    if ds_name == "phoneme" and len(X_tr_s) > 500:
        rng = np.random.RandomState(seed)
        idx0 = np.where(y_train == 0)[0]
        idx1 = np.where(y_train == 1)[0]
        n1 = int(500 * np.mean(y_train))
        n0 = 500 - n1
        s0 = rng.choice(idx0, n0, replace=False)
        s1 = rng.choice(idx1, n1, replace=False)
        sub_idx = np.concatenate([s0, s1])
        rng.shuffle(sub_idx)
        X_tr_s = X_tr_s[sub_idx]
        y_train = y_train[sub_idx]

    # Use first 4 features (or raw 4)
    X_tr_4 = X_tr_s[:, :4]
    X_val_4 = X_val_s[:, :4]
    X_te_4 = X_te_s[:, :4]

    X_tr_enc = np.clip(np.arctan(X_tr_4) + np.pi / 2, 0, np.pi)
    X_val_enc = np.clip(np.arctan(X_val_4) + np.pi / 2, 0, np.pi)
    X_te_enc = np.clip(np.arctan(X_te_4) + np.pi / 2, 0, np.pi)

    dev = qml.device("default.qubit", wires=4)

    ring_edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3), (2, 0), (3, 1)]

    @qml.qnode(dev)
    def circuit(params, x_in, mask):
        for q in range(4):
            qml.RY(x_in[q], wires=q)
        idx = 0
        for l in range(2):
            for q in range(4):
                qml.RZ(params[idx], wires=q)
                qml.RY(params[idx + 1], wires=q)
                qml.RZ(params[idx + 2], wires=q)
                idx += 3
            layer_edges = ring_edges[l * 4 : (l + 1) * 4]
            layer_mask = mask[l * 4 : (l + 1) * 4]
            for (c, t), m in zip(layer_edges, layer_mask):
                if m == 1:
                    qml.CNOT(wires=[c, t])
        return [qml.expval(qml.PauliZ(i)) for i in range(4)]

    def predict_probs(params, X_batch, mask):
        preds = []
        for x in X_batch:
            z_vals = circuit(params, x, mask)
            mean_z = float(np.mean(z_vals))
            p = 0.5 * (1.0 - mean_z)
            preds.append(p)
        return np.array(preds)

    def loss_fn(params, mask):
        probs = predict_probs(params, X_tr_enc, mask)
        probs = np.clip(probs, 1e-6, 1.0 - 1e-6)
        bce = -np.mean(y_train * np.log(probs) + (1.0 - y_train) * np.log(1.0 - probs))
        return float(bce)

    init_params = np.random.RandomState(seed).uniform(0, 2 * np.pi, 24)
    full_mask = [1] * 8

    t0 = time.time()
    res = minimize(
        loss_fn,
        init_params,
        args=(full_mask,),
        method="COBYLA",
        options={"maxiter": 250, "tol": 1e-4},
    )
    fit_time = time.time() - t0

    # Validation and test scoring
    t_eval0 = time.time()
    val_probs = predict_probs(res.x, X_val_enc, full_mask)
    te_probs = predict_probs(res.x, X_te_enc, full_mask)
    val_auc = roc_auc_score(y_val, val_probs)
    te_auc = roc_auc_score(y_test, te_probs)
    eval_time = time.time() - t_eval0

    return {
        "dataset": ds_name,
        "n_train": len(X_tr_enc),
        "n_val": len(X_val_enc),
        "n_test": len(X_te_enc),
        "fit_time_sec": fit_time,
        "eval_time_sec": eval_time,
        "nfev": int(res.nfev),
        "val_auc": float(val_auc),
        "test_auc": float(te_auc),
    }


if __name__ == "__main__":
    print("=" * 80)
    print("PHASE 4A (REDUCED SCOPE): EMPIRICAL SINGLE-UNIT TIMING")
    print("=" * 80)
    times = []
    for ds in DATASETS:
        res = time_dataset_unit(ds)
        times.append(res)
        print(f"Dataset {ds:22s}: Fit Time = {res['fit_time_sec']:.3f}s, Eval Time = {res['eval_time_sec']:.3f}s (nfev={res['nfev']}, Val AUC={res['val_auc']:.4f}, Test AUC={res['test_auc']:.4f})")

    avg_fit = np.mean([t["fit_time_sec"] for t in times])
    print(f"\nAverage single-model fit time: {avg_fit:.3f} seconds.")
