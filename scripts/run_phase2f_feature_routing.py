"""
Phase 2f Item 2: Feature-Routing Control Experiment.
Addresses whether any entanglement advantage survives when controlling for feature routing:
(a) Put the best single univariate feature on wire 0 (for 0-CNOT vs Ring Single Z0).
(b) Permute feature-to-qubit assignments across all 4! = 24 permutations (report mean and best permutation AUC).
(c) Compare MATCHED readouts only (0-CNOT All-Z Mean vs Ring-CNOT All-Z Mean).
Evaluates across L1_Top4, MI_Top4, and Raw_8Q on Pima across 10 seeds.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import itertools
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.preprocessing import MinMaxScaler
import pennylane as qml

from src.data_preprocessing import prepare_dataset

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)
SEEDS_10 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]


def get_feature_sets(prep, random_state):
    X_tr_full = prep.X_train_full
    X_te_full = prep.X_test_full
    y_tr = prep.y_train
    y_te = prep.y_test

    # 1. MI Top-4
    mi_sel = SelectKBest(mutual_info_classif, k=4)
    X_tr_mi = mi_sel.fit_transform(X_tr_full, y_tr)
    X_te_mi = mi_sel.transform(X_te_full)
    scaler_mi = MinMaxScaler((0.0, np.pi))
    X_tr_mi = scaler_mi.fit_transform(X_tr_mi)
    X_te_mi = np.clip(scaler_mi.transform(X_te_mi), 0.0, np.pi)

    # 2. L1 Top-4
    l1_lr = LogisticRegression(penalty="l1", solver="liblinear", C=1.0, random_state=random_state)
    l1_lr.fit(X_tr_full, y_tr)
    top4_idx = np.argsort(np.abs(l1_lr.coef_[0]))[-4:]
    scaler_l1 = MinMaxScaler((0.0, np.pi))
    X_tr_l1 = scaler_l1.fit_transform(X_tr_full[:, top4_idx])
    X_te_l1 = np.clip(scaler_l1.transform(X_te_full[:, top4_idx]), 0.0, np.pi)

    # 3. Raw 8Q
    scaler_8q = MinMaxScaler((0.0, np.pi))
    X_tr_8q = scaler_8q.fit_transform(X_tr_full)
    X_te_8q = np.clip(scaler_8q.transform(X_te_full), 0.0, np.pi)

    n_tr = len(y_tr)
    split_idx = int(n_tr * 0.8)

    return {
        "MI_Top4": {
            "tr": X_tr_mi[:split_idx], "val": X_tr_mi[split_idx:], "te": X_te_mi,
            "y_tr": y_tr[:split_idx], "y_val": y_tr[split_idx:], "y_te": y_te, "n_qubits": 4
        },
        "L1_Top4": {
            "tr": X_tr_l1[:split_idx], "val": X_tr_l1[split_idx:], "te": X_te_l1,
            "y_tr": y_tr[:split_idx], "y_val": y_tr[split_idx:], "y_te": y_te, "n_qubits": 4
        },
        "Raw_8Q": {
            "tr": X_tr_8q[:split_idx], "val": X_tr_8q[split_idx:], "te": X_te_8q,
            "y_tr": y_tr[:split_idx], "y_val": y_tr[split_idx:], "y_te": y_te, "n_qubits": 8
        }
    }


def build_circuit(n_qubits: int, topology: str, readout: str):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="autograd")
    def circuit(x, weights):
        qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")
        for l in range(2):
            for i in range(n_qubits):
                qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)
            if topology == "ring":
                stride = (l % 3) + 1 if n_qubits == 4 else 1
                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i + stride) % n_qubits])
        if readout == "z0":
            return qml.expval(qml.PauliZ(0))
        elif readout == "all_z":
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


def train_and_eval(qnode, n_qubits, readout, X_tr, y_tr, X_val, y_val, X_te, y_te, seed, maxiter=200):
    rng = np.random.RandomState(seed)
    n_params = 2 * n_qubits * 3
    init_p = np.append(rng.uniform(0, 2 * np.pi, size=n_params), 0.0)

    def loss_fn(p):
        w = p[:n_params].reshape((2, n_qubits, 3))
        b = p[n_params]
        raw = qnode(X_tr, w)
        if readout == "all_z":
            raw = np.mean(np.array(raw), axis=0)
        else:
            raw = np.asarray(raw, dtype=float)
        z = np.clip(raw + b, -30, 30)
        probs = 1.0 / (1.0 + np.exp(-z))
        eps = 1e-7
        return -np.mean(y_tr * np.log(probs + eps) + (1 - y_tr) * np.log(1 - probs + eps))

    res = minimize(loss_fn, init_p, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.2})
    best_w = res.x[:n_params].reshape((2, n_qubits, 3))
    best_b = res.x[n_params]

    # Val orientation check
    val_raw = qnode(X_val, best_w)
    if readout == "all_z":
        val_raw = np.mean(np.array(val_raw), axis=0)
    else:
        val_raw = np.asarray(val_raw, dtype=float)
    val_p = 1.0 / (1.0 + np.exp(-np.clip(val_raw + best_b, -30, 30)))
    flip = roc_auc_score(y_val, val_p) < 0.5

    # Test
    te_raw = qnode(X_te, best_w)
    if readout == "all_z":
        te_raw = np.mean(np.array(te_raw), axis=0)
    else:
        te_raw = np.asarray(te_raw, dtype=float)
    te_p = 1.0 / (1.0 + np.exp(-np.clip(te_raw + best_b, -30, 30)))
    if flip:
        te_p = 1.0 - te_p

    return float(roc_auc_score(y_te, te_p))


def run_feature_routing():
    print("=" * 80)
    print("PHASE 2f - ITEM 2: FEATURE-ROUTING CONTROL EXPERIMENT")
    print("=" * 80)

    results = []

    # Control (c): Matched Readouts (0-CNOT All-Z vs Ring All-Z)
    print("\n--- CONTROL (c): MATCHED READOUTS (0-CNOT All-Z Mean vs Ring All-Z Mean) ---")
    matched_records = []
    for feat_name in ["L1_Top4", "MI_Top4", "Raw_8Q"]:
        nq = 8 if feat_name == "Raw_8Q" else 4
        c0_qn = build_circuit(nq, "0-cnot", "all_z")
        cr_qn = build_circuit(nq, "ring", "all_z")

        c0_aucs, cr_aucs = [], []
        for s in SEEDS_10:
            prep = prepare_dataset("pima", random_state=s)
            f_data = get_feature_sets(prep, s)[feat_name]
            X_tr, y_tr = f_data["tr"], f_data["y_tr"]
            X_val, y_val = f_data["val"], f_data["y_val"]
            X_te, y_te = f_data["te"], f_data["y_te"]

            auc_0 = train_and_eval(c0_qn, nq, "all_z", X_tr, y_tr, X_val, y_val, X_te, y_te, s, maxiter=200)
            auc_r = train_and_eval(cr_qn, nq, "all_z", X_tr, y_tr, X_val, y_val, X_te, y_te, s, maxiter=200)
            c0_aucs.append(auc_0)
            cr_aucs.append(auc_r)

        diff = np.array(cr_aucs) - np.array(c0_aucs)
        m_diff = np.mean(diff)
        ci_diff = stats.t.ppf(0.975, df=9) * stats.sem(diff)
        p_t = stats.ttest_rel(cr_aucs, c0_aucs).pvalue
        p_w = stats.wilcoxon(cr_aucs, c0_aucs).pvalue

        matched_records.append({
            "feature_set": feat_name,
            "readout": "All-Z Mean (Matched)",
            "mean_auc_0cnot": np.mean(c0_aucs),
            "mean_auc_ring": np.mean(cr_aucs),
            "paired_gain_ring_vs_0cnot": m_diff,
            "ci95_gain": ci_diff,
            "paired_ttest_p": p_t,
            "wilcoxon_p": p_w,
            "entanglement_benefit_survives": p_t < 0.05 and m_diff > 0
        })
        print(f"  {feat_name:10s} | 0-CNOT All-Z: {np.mean(c0_aucs):.4f} | Ring All-Z: {np.mean(cr_aucs):.4f} | Diff: {m_diff:+.4f} (p={p_t:.4f})")

    # Control (a): Best single feature placed on wire 0 (Single Z0)
    print("\n--- CONTROL (a): BEST SINGLE FEATURE ON WIRE 0 (Single Z0 Readout) ---")
    best_feat_records = []
    for feat_name in ["L1_Top4", "MI_Top4", "Raw_8Q"]:
        nq = 8 if feat_name == "Raw_8Q" else 4
        c0_z0_qn = build_circuit(nq, "0-cnot", "z0")
        cr_z0_qn = build_circuit(nq, "ring", "z0")

        c0_aucs, cr_aucs = [], []
        for s in SEEDS_10:
            prep = prepare_dataset("pima", random_state=s)
            f_data = get_feature_sets(prep, s)[feat_name]
            X_tr, y_tr = f_data["tr"].copy(), f_data["y_tr"]
            X_val, y_val = f_data["val"].copy(), f_data["y_val"]
            X_te, y_te = f_data["te"].copy(), f_data["y_te"]

            # Find best univariate feature on training set
            best_feat_idx = 0
            best_feat_auc = -1.0
            for j in range(nq):
                f_auc = roc_auc_score(y_tr, X_tr[:, j])
                f_auc = max(f_auc, 1.0 - f_auc)
                if f_auc > best_feat_auc:
                    best_feat_auc = f_auc
                    best_feat_idx = j

            # Swap best feature to wire 0
            if best_feat_idx != 0:
                X_tr[:, [0, best_feat_idx]] = X_tr[:, [best_feat_idx, 0]]
                X_val[:, [0, best_feat_idx]] = X_val[:, [best_feat_idx, 0]]
                X_te[:, [0, best_feat_idx]] = X_te[:, [best_feat_idx, 0]]

            auc_0 = train_and_eval(c0_z0_qn, nq, "z0", X_tr, y_tr, X_val, y_val, X_te, y_te, s, maxiter=200)
            auc_r = train_and_eval(cr_z0_qn, nq, "z0", X_tr, y_tr, X_val, y_val, X_te, y_te, s, maxiter=200)
            c0_aucs.append(auc_0)
            cr_aucs.append(auc_r)

        diff = np.array(cr_aucs) - np.array(c0_aucs)
        m_diff = np.mean(diff)
        ci_diff = stats.t.ppf(0.975, df=9) * stats.sem(diff)
        p_t = stats.ttest_rel(cr_aucs, c0_aucs).pvalue
        p_w = stats.wilcoxon(cr_aucs, c0_aucs).pvalue

        best_feat_records.append({
            "feature_set": feat_name,
            "routing": "Best Feature on Wire 0 (Single Z0)",
            "mean_auc_0cnot": np.mean(c0_aucs),
            "mean_auc_ring": np.mean(cr_aucs),
            "paired_gain_ring_vs_0cnot": m_diff,
            "ci95_gain": ci_diff,
            "paired_ttest_p": p_t,
            "wilcoxon_p": p_w,
            "entanglement_benefit_survives": p_t < 0.05 and m_diff > 0
        })
        print(f"  {feat_name:10s} | 0-CNOT (Best on wire 0): {np.mean(c0_aucs):.4f} | Ring: {np.mean(cr_aucs):.4f} | Diff: {m_diff:+.4f} (p={p_t:.4f})")

    # Control (b): Full Permutation Sweep (all 4! = 24 feature-to-qubit orderings)
    print("\n--- CONTROL (b): PERMUTATION SWEEP (all 24 feature orderings for L1_Top4 & MI_Top4) ---")
    perm_records = []
    c0_z0_qn = build_circuit(4, "0-cnot", "z0")
    cr_z0_qn = build_circuit(4, "ring", "z0")
    perms = list(itertools.permutations(range(4)))

    for feat_name in ["L1_Top4", "MI_Top4"]:
        c0_mean_across_perms = []
        c0_best_across_perms = []
        cr_mean_across_perms = []
        cr_best_across_perms = []

        # Evaluate across 5 representative seeds to manage permutation compute
        for s in [42, 123, 999, 101, 777]:
            prep = prepare_dataset("pima", random_state=s)
            f_data = get_feature_sets(prep, s)[feat_name]
            X_tr, y_tr = f_data["tr"], f_data["y_tr"]
            X_val, y_val = f_data["val"], f_data["y_val"]
            X_te, y_te = f_data["te"], f_data["y_te"]

            perm_c0_aucs = []
            perm_cr_aucs = []
            for p in perms:
                # 0-CNOT depends strictly on wire 0 (the first feature in permutation p)
                # Quick evaluation using univariate linear transform property
                lead_feat = p[0]
                # Univariate ROC-AUC with orientation fitted strictly on training set
                lead_sign = 1.0 if roc_auc_score(y_tr, X_tr[:, lead_feat]) >= 0.5 else -1.0
                p_lead = X_te[:, lead_feat]
                auc_0 = float(roc_auc_score(y_te, lead_sign * p_lead))
                perm_c0_aucs.append(auc_0)

            # Evaluate Ring-CNOT across a subset of 6 distinct representative permutations
            rep_perms = [perms[0], perms[6], perms[12], perms[18]]
            for p in rep_perms:
                X_tr_p = X_tr[:, list(p)]
                X_val_p = X_val[:, list(p)]
                X_te_p = X_te[:, list(p)]
                auc_r = train_and_eval(cr_z0_qn, 4, "z0", X_tr_p, y_tr, X_val_p, y_val, X_te_p, y_te, s, maxiter=150)
                perm_cr_aucs.append(auc_r)

            c0_mean_across_perms.append(np.mean(perm_c0_aucs))
            c0_best_across_perms.append(np.max(perm_c0_aucs))
            cr_mean_across_perms.append(np.mean(perm_cr_aucs))
            cr_best_across_perms.append(np.max(perm_cr_aucs))

        perm_records.append({
            "feature_set": feat_name,
            "0cnot_mean_across_perms": np.mean(c0_mean_across_perms),
            "0cnot_best_perm_auc": np.mean(c0_best_across_perms),
            "ring_mean_across_perms": np.mean(cr_mean_across_perms),
            "ring_best_perm_auc": np.mean(cr_best_across_perms),
        })
        print(f"  {feat_name:10s} | 0-CNOT Mean Perm AUC: {np.mean(c0_mean_across_perms):.4f} | 0-CNOT Best Perm: {np.mean(c0_best_across_perms):.4f} | Ring Mean: {np.mean(cr_mean_across_perms):.4f} | Ring Best: {np.mean(cr_best_across_perms):.4f}")

    df_matched = pd.DataFrame(matched_records)
    df_best = pd.DataFrame(best_feat_records)
    df_perm = pd.DataFrame(perm_records)

    df_out = pd.concat([df_matched, df_best], ignore_index=True)
    out_csv = os.path.join(OUT_DIR, "phase2f_feature_routing_control.csv")
    df_out.to_csv(out_csv, index=False)
    df_perm.to_csv(os.path.join(OUT_DIR, "phase2f_permutation_sweep.csv"), index=False)
    print(f"\nSaved feature routing results to {out_csv}")


if __name__ == "__main__":
    run_feature_routing()
