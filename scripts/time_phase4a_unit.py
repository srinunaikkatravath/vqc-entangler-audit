"""
Times one unit of Phase 4A training under converged COBYLA budget (250 evaluations)
for Ring ansatz with All-Z readout and Single-Z0 readout on all 3 datasets.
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
from sklearn.metrics import roc_auc_score
import pennylane as qml

from scripts.screen_datasets import load_dataset_clean

dev = qml.device("default.qubit", wires=4)

l0_cnots = [(0, 1), (1, 2), (2, 3), (3, 0)]
l1_cnots = [(0, 1), (1, 2), (2, 3), (3, 0)]

@qml.qnode(dev)
def qnode_masked(x_batch, params, mask):
    for q in range(4):
        qml.RY(x_batch[:, q], wires=q)
    # Layer 0
    for q in range(4):
        qml.Rot(params[0, q, 0], params[0, q, 1], params[0, q, 2], wires=q)
    for i, (ctrl, tgt) in enumerate(l0_cnots):
        if mask[i] == 1:
            qml.CNOT(wires=[ctrl, tgt])
    # Layer 1
    for q in range(4):
        qml.Rot(params[1, q, 0], params[1, q, 1], params[1, q, 2], wires=q)
    for i, (ctrl, tgt) in enumerate(l1_cnots):
        if mask[4 + i] == 1:
            qml.CNOT(wires=[ctrl, tgt])
    return [qml.expval(qml.PauliZ(i)) for i in range(4)]


def benchmark_unit(ds_name, readout="all_z", mask=(1, 1, 1, 1, 1, 1, 1, 1), maxiter=250):
    X_raw, y_raw, _, _, _ = load_dataset_clean(ds_name)
    X_tr, X_te, y_tr, y_te = train_test_split(X_raw, y_raw, test_size=0.2, random_state=42, stratify=y_raw)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    
    if ds_name == "phoneme" and len(X_tr_s) > 500:
        rng = np.random.RandomState(42)
        idx0 = np.where(y_tr == 0)[0]
        idx1 = np.where(y_tr == 1)[0]
        n1 = int(500 * np.mean(y_tr))
        n0 = 500 - n1
        s0 = rng.choice(idx0, n0, replace=False)
        s1 = rng.choice(idx1, n1, replace=False)
        sub_idx = np.concatenate([s0, s1])
        rng.shuffle(sub_idx)
        X_tr_s = X_tr_s[sub_idx]
        y_tr = y_tr[sub_idx]

    if X_tr_s.shape[1] > 4:
        mi = mutual_info_classif(X_tr_s, y_tr, random_state=42)
        top4 = np.argsort(mi)[-4:]
        X_tr_4 = X_tr_s[:, top4]
        X_te_4 = X_te_s[:, top4]
    else:
        X_tr_4, X_te_4 = X_tr_s, X_te_s

    X_tr_enc = np.clip(np.arctan(X_tr_4) + (np.pi / 2.0), 0.0, np.pi)
    X_te_enc = np.clip(np.arctan(X_te_4) + (np.pi / 2.0), 0.0, np.pi)

    def loss_fn(flat_p):
        p = flat_p.reshape(2, 4, 3)
        expz_all = qnode_masked(X_tr_enc, p, mask=mask)
        ez = expz_all[0] if readout == "single_z0" else np.mean(expz_all, axis=0)
        probs = np.clip((1.0 - ez) / 2.0, 1e-7, 1.0 - 1e-7)
        return -np.mean(y_tr * np.log(probs) + (1.0 - y_tr) * np.log(1.0 - probs))

    rng = np.random.RandomState(42)
    init_p = rng.uniform(0.0, 2.0 * np.pi, size=24)
    
    t0 = time.time()
    res = minimize(loss_fn, init_p, method="COBYLA", options={"maxiter": maxiter})
    fit_time = time.time() - t0
    
    opt_p = res.x.reshape(2, 4, 3)
    expz_te = qnode_masked(X_te_enc, opt_p, mask=mask)
    te_z = expz_te[0] if readout == "single_z0" else np.mean(expz_te, axis=0)
    probs_te = (1.0 - te_z) / 2.0
    auc = float(roc_auc_score(y_te, probs_te))
    
    return fit_time, res.nfev, auc


print("Timing single units (All-Z readout, 250 evaluations)...")
for ds in ["synthetic_interaction", "ionosphere", "phoneme"]:
    t_unit, nfev, auc = benchmark_unit(ds, readout="all_z")
    print(f"Dataset {ds:22s}: 1 unit = {t_unit:.3f} s ({nfev} evals, AUC={auc:.4f})")
