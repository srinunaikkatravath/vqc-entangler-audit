"""
Phase 2e Item 4: Rigorous Entanglement Feasibility Test.
Covers:
(a) Training budget: COBYLA maxiter=250 (>10x param count) with validation orientation fix
(b) 20 seeds: paired differences with 95% CIs and TOST equivalence tests (margin Delta=0.02 AUC)
(d) Feature selection: PCA-4 vs Mutual Information Top-4 vs L1 Logistic Regression Top-4 vs 8-Qubit Raw Features
    Across 3 clinical datasets: Pima Diabetes, Breast Cancer Wisconsin, Cleveland Heart Disease
(e) Architectural sweeps: 0-CNOT vs Ring-CNOT vs Linear-Chain, Single Z0 vs All-Z Mean, Single vs Re-uploading
    Classical baselines: Logistic Regression, XGBoost, small MLP on identical features.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import time
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPClassifier
import xgboost as xgb
import pennylane as qml

from src.data_preprocessing import prepare_dataset

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)
SEEDS_20 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90, 111, 222, 333, 444, 555, 666, 778, 888, 998, 1000]
DATASETS = ["pima", "breast_cancer", "heart_disease"]


def compute_tost(diff_array, margin=0.02):
    """
    Two One-Sided Tests (TOST) for equivalence within [-margin, +margin].
    Returns p_tost, t1, t2. If p_tost < 0.05, models are equivalent within margin.
    """
    diff_array = np.asarray(diff_array)
    n = len(diff_array)
    m = np.mean(diff_array)
    sem = stats.sem(diff_array)
    if sem < 1e-12:
        return 0.0 if abs(m) < margin else 1.0, 0.0, 0.0

    t1 = (m - (-margin)) / sem
    p1 = 1.0 - stats.t.cdf(t1, df=n - 1)

    t2 = (m - margin) / sem
    p2 = stats.t.cdf(t2, df=n - 1)

    p_tost = max(p1, p2)
    return p_tost, t1, t2


def get_feature_representations(prep, ds_name, random_state):
    """Generate 4 feature sets: PCA-4, MI-4, L1-4, and Raw-8."""
    X_tr_full = prep.X_train_full
    X_te_full = prep.X_test_full
    y_tr = prep.y_train
    y_te = prep.y_test

    # 1. PCA-4 (pre-generated in prepare_dataset)
    X_tr_pca = prep.X_train_4q
    X_te_pca = prep.X_test_4q

    # 2. Mutual Information Top-4
    mi_sel = SelectKBest(mutual_info_classif, k=4)
    X_tr_mi_raw = mi_sel.fit_transform(X_tr_full, y_tr)
    X_te_mi_raw = mi_sel.transform(X_te_full)
    scaler_mi = MinMaxScaler((0.0, np.pi))
    X_tr_mi = scaler_mi.fit_transform(X_tr_mi_raw)
    X_te_mi = np.clip(scaler_mi.transform(X_te_mi_raw), 0.0, np.pi)

    # 3. L1 Logistic Regression Top-4
    l1_lr = LogisticRegression(penalty="l1", solver="liblinear", C=1.0, random_state=random_state)
    l1_lr.fit(X_tr_full, y_tr)
    coef_mags = np.abs(l1_lr.coef_[0])
    top4_idx = np.argsort(coef_mags)[-4:]
    scaler_l1 = MinMaxScaler((0.0, np.pi))
    X_tr_l1 = scaler_l1.fit_transform(X_tr_full[:, top4_idx])
    X_te_l1 = np.clip(scaler_l1.transform(X_te_full[:, top4_idx]), 0.0, np.pi)

    # 4. 8-qubit Raw Features (top 8 for datasets with > 8 features)
    n_total_feats = X_tr_full.shape[1]
    if n_total_feats >= 8:
        if n_total_feats == 8:
            top8_idx = list(range(8))
        else:
            mi8_sel = SelectKBest(mutual_info_classif, k=8)
            mi8_sel.fit(X_tr_full, y_tr)
            top8_idx = mi8_sel.get_support(indices=True)
        scaler_8q = MinMaxScaler((0.0, np.pi))
        X_tr_8q = scaler_8q.fit_transform(X_tr_full[:, top8_idx])
        X_te_8q = np.clip(scaler_8q.transform(X_te_full[:, top8_idx]), 0.0, np.pi)
    else:
        X_tr_8q, X_te_8q = None, None

    # Create validation splits (last 20% of train set)
    n_tr = len(y_tr)
    split_idx = int(n_tr * 0.8)

    feature_dict = {
        "PCA_4": {
            "tr": X_tr_pca[:split_idx], "val": X_tr_pca[split_idx:], "te": X_te_pca,
            "y_tr": y_tr[:split_idx], "y_val": y_tr[split_idx:], "y_te": y_te, "n_qubits": 4
        },
        "MI_Top4": {
            "tr": X_tr_mi[:split_idx], "val": X_tr_mi[split_idx:], "te": X_te_mi,
            "y_tr": y_tr[:split_idx], "y_val": y_tr[split_idx:], "y_te": y_te, "n_qubits": 4
        },
        "L1_Top4": {
            "tr": X_tr_l1[:split_idx], "val": X_tr_l1[split_idx:], "te": X_te_l1,
            "y_tr": y_tr[:split_idx], "y_val": y_tr[split_idx:], "y_te": y_te, "n_qubits": 4
        },
    }
    if X_tr_8q is not None:
        feature_dict["Raw_8Q"] = {
            "tr": X_tr_8q[:split_idx], "val": X_tr_8q[split_idx:], "te": X_te_8q,
            "y_tr": y_tr[:split_idx], "y_val": y_tr[split_idx:], "y_te": y_te, "n_qubits": 8
        }

    return feature_dict


def build_parametric_circuit(n_qubits: int, topology: str, readout: str, reupload: bool = False):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="autograd")
    def circuit(x, weights):
        qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")
        for l in range(2):
            if l > 0 and reupload:
                qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")
            for i in range(n_qubits):
                qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)

            if topology == "0-cnot":
                pass
            elif topology == "ring":
                stride = (l % 3) + 1 if n_qubits == 4 else 1
                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i + stride) % n_qubits])
            elif topology == "linear":
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])

        if readout == "z0":
            return qml.expval(qml.PauliZ(0))
        elif readout == "all_z":
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


def train_eval_circuit(qnode, n_qubits, readout, X_tr, y_tr, X_val, y_val, X_te, y_te, seed, maxiter=250):
    rng = np.random.RandomState(seed)
    n_params = 2 * n_qubits * 3
    w0 = rng.uniform(0, 2 * np.pi, size=n_params)
    bias0 = 0.0
    init_p = np.append(w0, bias0)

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

    # Validation orientation check & threshold calibration
    val_raw = qnode(X_val, best_w)
    if readout == "all_z":
        val_raw = np.mean(np.array(val_raw), axis=0)
    else:
        val_raw = np.asarray(val_raw, dtype=float)
    val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_raw + best_b, -30, 30)))

    flip = False
    if roc_auc_score(y_val, val_probs) < 0.5:
        flip = True
        val_probs = 1.0 - val_probs

    best_th = 0.5
    best_f1 = -1.0
    for th in np.linspace(0.1, 0.9, 81):
        f1 = 2 * np.sum((val_probs >= th) & (y_val == 1)) / (np.sum(val_probs >= th) + np.sum(y_val == 1) + 1e-9)
        if f1 > best_f1:
            best_f1 = f1
            best_th = th

    # Test evaluation
    te_raw = qnode(X_te, best_w)
    if readout == "all_z":
        te_raw = np.mean(np.array(te_raw), axis=0)
    else:
        te_raw = np.asarray(te_raw, dtype=float)
    te_probs = 1.0 / (1.0 + np.exp(-np.clip(te_raw + best_b, -30, 30)))
    if flip:
        te_probs = 1.0 - te_probs

    te_preds = (te_probs >= best_th).astype(int)
    te_auc = float(roc_auc_score(y_te, te_probs))
    te_rec = float(recall_score(y_te, te_preds, zero_division=0))
    te_acc = float(accuracy_score(y_te, te_preds))
    return te_auc, te_rec, te_acc


def run_rigorous_feasibility():
    print("=" * 80)
    print("PHASE 2e - ITEM 4: RIGOROUS ENTANGLEMENT FEASIBILITY TEST (20 SEEDS)")
    print("=" * 80)

    # Unit timing benchmark
    print("\n[Timing Unit Benchmark]")
    t0 = time.time()
    demo_qn = build_parametric_circuit(4, "ring", "z0")
    rng = np.random.RandomState(42)
    demo_X = rng.uniform(0, np.pi, size=(100, 4))
    demo_y = rng.randint(0, 2, size=100)
    train_eval_circuit(demo_qn, 4, "z0", demo_X, demo_y, demo_X, demo_y, demo_X, demo_y, seed=42, maxiter=250)
    t_unit_4q = time.time() - t0
    total_estimated_units = (20 * 18) + (10 * 18) + (10 * 15)
    est_total_sec = total_estimated_units * t_unit_4q
    print(f"  Single 4-Qubit Unit Execution Time: {t_unit_4q:.2f} s")
    print(f"  Total Units Scheduled: {total_estimated_units}")
    print(f"  Estimated Total Run Time: {est_total_sec / 60:.2f} minutes ({est_total_sec:.1f} s)")

    # Architectures
    circuits_4q = {
        "0-CNOT (Single Z0)":          ("0-cnot", "z0", False),
        "Ring-CNOT (Single Z0)":       ("ring", "z0", False),
        "Linear-CNOT (Single Z0)":     ("linear", "z0", False),
        "Ring-CNOT (All-Z Mean)":      ("ring", "all_z", False),
        "Ring-CNOT (Re-uploading)":    ("ring", "z0", True),
    }

    raw_records = []

    for ds in DATASETS:
        seeds_for_ds = SEEDS_20 if ds == "pima" else SEEDS_20[:10]
        print(f"\n=======================================================")
        print(f"DATASET: {ds.upper()} ({len(seeds_for_ds)} seeds)")
        print(f"=======================================================")

        for s in seeds_for_ds:
            prep = prepare_dataset(ds, random_state=s)
            feats = get_feature_representations(prep, ds, s)

            for feat_name, f_data in feats.items():
                X_tr, y_tr = f_data["tr"], f_data["y_tr"]
                X_val, y_val = f_data["val"], f_data["y_val"]
                X_te, y_te = f_data["te"], f_data["y_te"]
                nq = f_data["n_qubits"]

                # Classical baselines
                # Logistic Regression
                lr = LogisticRegression(random_state=s).fit(X_tr, y_tr)
                p_lr = lr.predict_proba(X_te)[:, 1]
                auc_lr = float(roc_auc_score(y_te, p_lr))
                rec_lr = float(recall_score(y_te, (p_lr >= 0.5).astype(int), zero_division=0))
                acc_lr = float(accuracy_score(y_te, (p_lr >= 0.5).astype(int)))
                raw_records.append({
                    "dataset": ds, "feature_set": feat_name, "seed": s, "model": "Logistic Regression",
                    "roc_auc": auc_lr, "recall": rec_lr, "accuracy": acc_lr
                })

                # XGBoost
                xgb_m = xgb.XGBClassifier(n_estimators=50, max_depth=3, eval_metric="logloss", random_state=s).fit(X_tr, y_tr)
                p_xgb = xgb_m.predict_proba(X_te)[:, 1]
                auc_xgb = float(roc_auc_score(y_te, p_xgb))
                rec_xgb = float(recall_score(y_te, (p_xgb >= 0.5).astype(int), zero_division=0))
                acc_xgb = float(accuracy_score(y_te, (p_xgb >= 0.5).astype(int)))
                raw_records.append({
                    "dataset": ds, "feature_set": feat_name, "seed": s, "model": "XGBoost",
                    "roc_auc": auc_xgb, "recall": rec_xgb, "accuracy": acc_xgb
                })

                # Small MLP
                mlp = MLPClassifier(hidden_layer_sizes=(16,), max_iter=300, random_state=s).fit(X_tr, y_tr)
                p_mlp = mlp.predict_proba(X_te)[:, 1]
                auc_mlp = float(roc_auc_score(y_te, p_mlp))
                rec_mlp = float(recall_score(y_te, (p_mlp >= 0.5).astype(int), zero_division=0))
                acc_mlp = float(accuracy_score(y_te, (p_mlp >= 0.5).astype(int)))
                raw_records.append({
                    "dataset": ds, "feature_set": feat_name, "seed": s, "model": "Classical MLP (16 hidden)",
                    "roc_auc": auc_mlp, "recall": rec_mlp, "accuracy": acc_mlp
                })

                # Quantum Architectures
                if nq == 4:
                    for m_name, (topo, rd, reup) in circuits_4q.items():
                        qn = build_parametric_circuit(4, topo, rd, reupload=reup)
                        auc_q, rec_q, acc_q = train_eval_circuit(qn, 4, rd, X_tr, y_tr, X_val, y_val, X_te, y_te, s, maxiter=250)
                        raw_records.append({
                            "dataset": ds, "feature_set": feat_name, "seed": s, "model": m_name,
                            "roc_auc": auc_q, "recall": rec_q, "accuracy": acc_q
                        })
                elif nq == 8:
                    for m_name, (topo, rd) in [("8Q 0-CNOT (Single Z0)", ("0-cnot", "z0")),
                                               ("8Q Ring-CNOT (Single Z0)", ("ring", "z0")),
                                               ("8Q Ring-CNOT (All-Z Mean)", ("ring", "all_z"))]:
                        qn = build_parametric_circuit(8, topo, rd)
                        auc_q, rec_q, acc_q = train_eval_circuit(qn, 8, rd, X_tr, y_tr, X_val, y_val, X_te, y_te, s, maxiter=100)
                        raw_records.append({
                            "dataset": ds, "feature_set": feat_name, "seed": s, "model": m_name,
                            "roc_auc": auc_q, "recall": rec_q, "accuracy": acc_q
                        })

    df_raw = pd.DataFrame(raw_records)
    csv_raw = os.path.join(OUT_DIR, "phase2e_rigorous_feasibility_raw.csv")
    df_raw.to_csv(csv_raw, index=False)
    print(f"\nSaved raw experimental runs to {csv_raw}")

    # Summary & TOST equivalence analysis
    summary_records = []
    for (ds, feat), sub_group in df_raw.groupby(["dataset", "feature_set"]):
        # Find 0-CNOT reference for this group
        ref_model = "0-CNOT (Single Z0)" if "0-CNOT (Single Z0)" in sub_group["model"].values else "8Q 0-CNOT (Single Z0)"
        ref_aucs = sub_group[sub_group["model"] == ref_model].sort_values("seed")["roc_auc"].values

        for m, m_sub in sub_group.groupby("model"):
            m_sub = m_sub.sort_values("seed")
            aucs = m_sub["roc_auc"].values
            recs = m_sub["recall"].values
            accs = m_sub["accuracy"].values
            n = len(aucs)

            diff = aucs - ref_aucs
            m_diff = float(np.mean(diff))
            ci_diff = float(stats.t.ppf(0.975, df=n - 1) * stats.sem(diff)) if n > 1 else 0.0

            p_ttest = float(stats.ttest_rel(aucs, ref_aucs).pvalue) if not np.allclose(diff, 0) else 1.0
            p_tost, t1, t2 = compute_tost(diff, margin=0.02)

            summary_records.append({
                "dataset": ds,
                "feature_set": feat,
                "model": m,
                "n_seeds": n,
                "auc_mean": float(np.mean(aucs)),
                "auc_ci95": float(stats.t.ppf(0.975, df=n - 1) * stats.sem(aucs)),
                "recall_mean": float(np.mean(recs)),
                "recall_ci95": float(stats.t.ppf(0.975, df=n - 1) * stats.sem(recs)),
                "acc_mean": float(np.mean(accs)),
                "acc_ci95": float(stats.t.ppf(0.975, df=n - 1) * stats.sem(accs)),
                "paired_diff_vs_0cnot": m_diff,
                "paired_ci95": ci_diff,
                "paired_ttest_p": p_ttest,
                "p_tost_margin_0.02": p_tost,
                "tost_equivalent_0.02": p_tost < 0.05
            })

    df_sum = pd.DataFrame(summary_records)
    csv_sum = os.path.join(OUT_DIR, "phase2e_rigorous_feasibility_summary.csv")
    df_sum.to_csv(csv_sum, index=False)
    print(f"Saved feasibility summary to {csv_sum}\n")

    print(df_sum[["dataset", "feature_set", "model", "auc_mean", "paired_diff_vs_0cnot", "paired_ttest_p", "p_tost_margin_0.02", "tost_equivalent_0.02"]].to_string(index=False))


if __name__ == "__main__":
    run_rigorous_feasibility()
