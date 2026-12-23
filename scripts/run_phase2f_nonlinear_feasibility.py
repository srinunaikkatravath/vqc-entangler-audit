"""
Phase 2f Item 6: Non-linear Dataset Feasibility Test (Ionosphere Benchmark).
Ionosphere is a real benchmark where classical nonlinear models beat Logistic Regression
by a large margin (+0.11 AUC: RF 0.9761 vs LR 0.8659).
Evaluates across 10 seeds:
- 0-CNOT (Single Z0)
- Ring-CNOT (Single Z0)
- Linear-CNOT (Single Z0)
- Ring-CNOT (All-Z Mean)
- Classical Logistic Regression
- Classical MLP (16 hidden units)
- Classical XGBoost
Under both PCA-4 and Mutual Information Top-4 representations.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.preprocessing import MinMaxScaler
import xgboost as xgb
import pennylane as qml

from src.data_preprocessing import prepare_dataset

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)
SEEDS_10 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]


def build_parametric_circuit(n_qubits: int, topology: str, readout: str):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="autograd")
    def circuit(x, weights):
        qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")
        for l in range(2):
            for i in range(n_qubits):
                qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)
            if topology == "ring":
                stride = (l % 3) + 1
                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i + stride) % n_qubits])
            elif topology == "linear":
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
            elif topology == "0-cnot":
                pass

        if readout == "z0":
            return qml.expval(qml.PauliZ(0))
        elif readout == "all_z":
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


def train_eval_circuit(qnode, n_qubits, readout, X_tr, y_tr, X_val, y_val, X_te, y_te, seed, maxiter=200):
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

    # Val orientation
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


def run_nonlinear_feasibility():
    print("=" * 80)
    print("PHASE 2f - ITEM 6: NON-LINEAR DATASET FEASIBILITY (IONOSPHERE)")
    print("=" * 80)

    circuits = {
        "0-CNOT (Single Z0)":          ("0-cnot", "z0"),
        "Ring-CNOT (Single Z0)":       ("ring", "z0"),
        "Linear-CNOT (Single Z0)":     ("linear", "z0"),
        "Ring-CNOT (All-Z Mean)":      ("ring", "all_z"),
        "0-CNOT (All-Z Mean)":         ("0-cnot", "all_z"),
    }

    raw_records = []

    for s in SEEDS_10:
        prep = prepare_dataset("ionosphere", random_state=s)
        X_tr_full = prep.X_train_full
        X_te_full = prep.X_test_full
        y_tr = prep.y_train
        y_te = prep.y_test

        # 1. PCA-4
        X_tr_pca = prep.X_train_4q
        X_te_pca = prep.X_test_4q

        # 2. MI-Top4
        mi_sel = SelectKBest(mutual_info_classif, k=4)
        X_tr_mi = mi_sel.fit_transform(X_tr_full, y_tr)
        X_te_mi = mi_sel.transform(X_te_full)
        scaler_mi = MinMaxScaler((0.0, np.pi))
        X_tr_mi = scaler_mi.fit_transform(X_tr_mi)
        X_te_mi = np.clip(scaler_mi.transform(X_te_mi), 0.0, np.pi)

        n_tr = len(y_tr)
        split_idx = int(n_tr * 0.8)

        feat_dict = {
            "PCA_4": (X_tr_pca[:split_idx], X_tr_pca[split_idx:], X_te_pca),
            "MI_Top4": (X_tr_mi[:split_idx], X_tr_mi[split_idx:], X_te_mi),
        }

        for f_name, (tr_x, val_x, te_x) in feat_dict.items():
            y_sub_tr = y_tr[:split_idx]
            y_sub_val = y_tr[split_idx:]

            # Classical Baselines
            lr = LogisticRegression(random_state=s).fit(tr_x, y_sub_tr)
            auc_lr = float(roc_auc_score(y_te, lr.predict_proba(te_x)[:, 1]))
            raw_records.append({"dataset": "ionosphere", "feature_set": f_name, "seed": s, "model": "Logistic Regression", "roc_auc": auc_lr})

            mlp = MLPClassifier(hidden_layer_sizes=(16,), max_iter=300, random_state=s).fit(tr_x, y_sub_tr)
            auc_mlp = float(roc_auc_score(y_te, mlp.predict_proba(te_x)[:, 1]))
            raw_records.append({"dataset": "ionosphere", "feature_set": f_name, "seed": s, "model": "Classical MLP (16 hidden)", "roc_auc": auc_mlp})

            xgb_m = xgb.XGBClassifier(n_estimators=50, max_depth=3, eval_metric="logloss", random_state=s).fit(tr_x, y_sub_tr)
            auc_xgb = float(roc_auc_score(y_te, xgb_m.predict_proba(te_x)[:, 1]))
            raw_records.append({"dataset": "ionosphere", "feature_set": f_name, "seed": s, "model": "XGBoost", "roc_auc": auc_xgb})

            # Quantum Architectures
            for m_name, (topo, rd) in circuits.items():
                qn = build_parametric_circuit(4, topo, rd)
                auc_q = train_eval_circuit(qn, 4, rd, tr_x, y_sub_tr, val_x, y_sub_val, te_x, y_te, s, maxiter=200)
                raw_records.append({"dataset": "ionosphere", "feature_set": f_name, "seed": s, "model": m_name, "roc_auc": auc_q})

    df_raw = pd.DataFrame(raw_records)
    csv_raw = os.path.join(OUT_DIR, "phase2f_nonlinear_feasibility.csv")
    df_raw.to_csv(csv_raw, index=False)

    summary_records = []
    for f_name, sub in df_raw.groupby("feature_set"):
        ref_aucs = sub[sub["model"] == "0-CNOT (Single Z0)"].sort_values("seed")["roc_auc"].values
        for m, m_sub in sub.groupby("model"):
            aucs = m_sub.sort_values("seed")["roc_auc"].values
            diff = aucs - ref_aucs
            m_diff = np.mean(diff)
            p_val = stats.ttest_rel(aucs, ref_aucs).pvalue if not np.allclose(diff, 0) else 1.0

            summary_records.append({
                "feature_set": f_name,
                "model": m,
                "auc_mean": float(np.mean(aucs)),
                "auc_ci95": float(stats.t.ppf(0.975, df=len(aucs)-1) * stats.sem(aucs)),
                "paired_gain_vs_0cnot": float(m_diff),
                "paired_ttest_p": float(p_val)
            })

    df_sum = pd.DataFrame(summary_records)
    csv_sum = os.path.join(OUT_DIR, "phase2f_nonlinear_summary.csv")
    df_sum.to_csv(csv_sum, index=False)
    print(f"\nSaved Ionosphere results to {csv_sum}\n")
    print(df_sum[["feature_set", "model", "auc_mean", "auc_ci95", "paired_gain_vs_0cnot", "paired_ttest_p"]].to_string(index=False))


if __name__ == "__main__":
    run_nonlinear_feasibility()
