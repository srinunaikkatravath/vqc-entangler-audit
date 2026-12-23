"""
Phase 2d Redesign Feasibility Benchmark (Fast Vectorized QNodes).
Addresses Items 9 & 10:
- Times 1 unit of each sweep and reports the total runtime estimate first.
- Evaluates 4 architectures across 5 seeds and 3 clinical datasets (Pima, Breast Cancer, Heart Disease):
  (a) current ansatz (measure Z0, 4 qubits, 2 layers)
  (b) current ansatz + mean-all-Z readout
  (c) data re-uploading (AngleEmbedding before each layer) + mean-all-Z
  (d) 8-qubit circuit with raw features (SelectKBest(k=8))
- Compares 0-CNOT vs Ring-CNOT for every architecture.
- Runs paired t-tests and Wilcoxon signed-rank tests to answer:
  "Does entanglement EVER yield a statistically significant paired AUC gain over 0-CNOT?"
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
from sklearn.metrics import roc_auc_score, recall_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import MinMaxScaler

import pennylane as qml
from src.seed import set_all_seeds
from src.data_preprocessing import prepare_dataset

DATASETS = ["pima", "breast_cancer", "heart_disease"]
SEEDS_5 = [42, 123, 999, 101, 777]
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)


# ==============================================================================
# 1. VECTORIZED QUANTUM CIRCUIT BUILDERS
# ==============================================================================
def create_evaluator(arch_type: str, n_qubits: int, n_layers: int, use_cnots: bool):
    dev = qml.device("default.qubit", wires=n_qubits)

    if arch_type == "single_z0":
        @qml.qnode(dev)
        def circuit(x, weights):
            qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")
            for l in range(n_layers):
                for q in range(n_qubits):
                    qml.Rot(*weights[l, q], wires=q)
                if use_cnots:
                    stride = (l % max(1, n_qubits - 1)) + 1
                    for q in range(n_qubits):
                        qml.CNOT(wires=[q, (q + stride) % n_qubits])
            return qml.expval(qml.PauliZ(0))

    elif arch_type == "mean_all_z":
        @qml.qnode(dev)
        def circuit(x, weights):
            qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")
            for l in range(n_layers):
                for q in range(n_qubits):
                    qml.Rot(*weights[l, q], wires=q)
                if use_cnots:
                    stride = (l % max(1, n_qubits - 1)) + 1
                    for q in range(n_qubits):
                        qml.CNOT(wires=[q, (q + stride) % n_qubits])
            return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

    elif arch_type == "reupload_mean_z":
        @qml.qnode(dev)
        def circuit(x, weights):
            for l in range(n_layers):
                qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")
                for q in range(n_qubits):
                    qml.Rot(*weights[l, q], wires=q)
                if use_cnots:
                    stride = (l % max(1, n_qubits - 1)) + 1
                    for q in range(n_qubits):
                        qml.CNOT(wires=[q, (q + stride) % n_qubits])
            return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

    return circuit


def train_and_eval_vqc(circ, n_q, n_l, is_mean, X_train, y_train, X_test, y_test, seed, max_iter=50):
    w_shape = (n_l, n_q, 3)
    n_params = n_l * n_q * 3 + 1
    init_p = np.random.RandomState(seed).uniform(0, 2*np.pi, size=n_params)
    w_pos = float(np.clip(np.sqrt(np.sum(y_train == 0) / max(1, np.sum(y_train == 1))), 1.0, 1.8))

    def cost(p):
        w = p[:-1].reshape(w_shape)
        b = p[-1]
        raw = circ(X_train, w)
        if is_mean:
            raw_val = np.mean(np.array(raw).T, axis=1) + b
        else:
            raw_val = np.array(raw) + b
        pr = np.clip(1.0 / (1.0 + np.exp(-raw_val)), 1e-6, 1.0 - 1e-6)
        loss = -np.mean(w_pos * y_train * np.log(pr) + (1 - y_train) * np.log(1 - pr)) + 1e-4 * np.sum(w**2)
        return float(loss)

    res = minimize(cost, init_p, method="COBYLA", options={"maxiter": max_iter})
    
    # Evaluate on test set
    best_w = res.x[:-1].reshape(w_shape)
    best_b = res.x[-1]
    raw_te = circ(X_test, best_w)
    if is_mean:
        raw_val_te = np.mean(np.array(raw_te).T, axis=1) + best_b
    else:
        raw_val_te = np.array(raw_te) + best_b
    probs = 1.0 / (1.0 + np.exp(-raw_val_te))
    preds = (probs >= 0.5).astype(int)

    auc_val = float(roc_auc_score(y_test, probs))
    rec_val = float(recall_score(y_test, preds, zero_division=0))
    acc_val = float(accuracy_score(y_test, preds))
    return auc_val, rec_val, acc_val


# ==============================================================================
# 2. TIMING BENCHMARK (Item 10)
# ==============================================================================
def time_benchmark_units():
    print("="*80)
    print("ITEM 10: TIMING BENCHMARK FOR SINGLE UNITS OF SWEEP")
    print("="*80)

    prep = prepare_dataset("pima", random_state=42)
    X_tr_4q, y_tr = prep.X_train_4q, prep.y_train
    X_te_4q, y_te = prep.X_test_4q, prep.y_test

    # 8-qubit features
    kb = SelectKBest(score_func=f_classif, k=8)
    X_tr_8q_raw = kb.fit_transform(prep.X_train_full, y_tr)
    X_te_8q_raw = kb.transform(prep.X_test_full)
    mms = MinMaxScaler(feature_range=(0, np.pi))
    X_tr_8q = mms.fit_transform(X_tr_8q_raw)
    X_te_8q = mms.transform(X_te_8q_raw)

    timings = {}

    # Unit 1: Arch (a) Single Z0, 0-CNOT
    t0 = time.time()
    c_a0 = create_evaluator("single_z0", 4, 2, False)
    train_and_eval_vqc(c_a0, 4, 2, False, X_tr_4q, y_tr, X_te_4q, y_te, 42, max_iter=50)
    timings["(a) Single Z0 (0-CNOT)"] = time.time() - t0

    # Unit 2: Arch (a) Single Z0, Ring-CNOT
    t0 = time.time()
    c_a1 = create_evaluator("single_z0", 4, 2, True)
    train_and_eval_vqc(c_a1, 4, 2, False, X_tr_4q, y_tr, X_te_4q, y_te, 42, max_iter=50)
    timings["(a) Single Z0 (Ring-CNOT)"] = time.time() - t0

    # Unit 3: Arch (b) Mean All-Z, Ring-CNOT
    t0 = time.time()
    c_b1 = create_evaluator("mean_all_z", 4, 2, True)
    train_and_eval_vqc(c_b1, 4, 2, True, X_tr_4q, y_tr, X_te_4q, y_te, 42, max_iter=50)
    timings["(b) Mean All-Z (Ring-CNOT)"] = time.time() - t0

    # Unit 4: Arch (c) Re-uploading Mean-Z, Ring-CNOT
    t0 = time.time()
    c_c1 = create_evaluator("reupload_mean_z", 4, 2, True)
    train_and_eval_vqc(c_c1, 4, 2, True, X_tr_4q, y_tr, X_te_4q, y_te, 42, max_iter=50)
    timings["(c) Re-uploading Mean-Z (Ring-CNOT)"] = time.time() - t0

    # Unit 5: Arch (d) 8-qubit Raw, Ring-CNOT
    t0 = time.time()
    c_d1 = create_evaluator("single_z0", 8, 2, True)
    train_and_eval_vqc(c_d1, 8, 2, False, X_tr_8q, y_tr, X_te_8q, y_te, 42, max_iter=50)
    timings["(d) 8-qubit Raw (Ring-CNOT)"] = time.time() - t0

    print("\nTIMING PER SINGLE UNIT (1 seed, 50 COBYLA iters, vectorized):")
    for k, v in timings.items():
        print(f"  {k:<35}: {v:.2f} s")

    # Full sweep: 3 datasets x 5 seeds x 4 architectures x 2 variants (0-CNOT vs Ring) = 120 model fits
    avg_t = np.mean(list(timings.values()))
    total_sec = 120 * avg_t
    print(f"\nAverage unit runtime: {avg_t:.2f} s")
    print(f"Total serial estimate for full 120-unit sweep: {total_sec:.1f} s (~{total_sec/60:.2f} minutes)")
    return timings


# ==============================================================================
# 3. FULL REDESIGN FEASIBILITY SWEEP (Item 9)
# ==============================================================================
def run_feasibility_sweep():
    print("\n" + "="*80)
    print("ITEM 9: REDESIGN FEASIBILITY BENCHMARK (3 DATASETS, 5 SEEDS, PAIRED)")
    print("="*80)

    t_start = time.time()
    records = []

    arch_configs = [
        ("Arch (a) Single Z0", "single_z0", 4, 2, False),
        ("Arch (b) Mean All-Z", "mean_all_z", 4, 2, True),
        ("Arch (c) Re-uploading Mean-Z", "reupload_mean_z", 4, 2, True),
        ("Arch (d) 8-qubit Raw", "single_z0", 8, 2, False),
    ]

    for dname in DATASETS:
        print(f"\n--> Running Dataset: {dname}")
        for s in SEEDS_5:
            prep = prepare_dataset(dname, random_state=s)
            X_tr_4q, y_tr = prep.X_train_4q, prep.y_train
            X_te_4q, y_te = prep.X_test_4q, prep.y_test

            # 8-qubit features
            kb = SelectKBest(score_func=f_classif, k=min(8, prep.X_train_full.shape[1]))
            X_tr_8q_raw = kb.fit_transform(prep.X_train_full, y_tr)
            X_te_8q_raw = kb.transform(prep.X_test_full)
            mms = MinMaxScaler(feature_range=(0, np.pi))
            X_tr_8q = mms.fit_transform(X_tr_8q_raw)
            X_te_8q = mms.transform(X_te_8q_raw)

            # Classical Baselines
            lr4 = LogisticRegression()
            lr4.fit(X_tr_4q, y_tr)
            p_lr4 = lr4.predict_proba(X_te_4q)[:, 1]
            auc_lr4 = float(roc_auc_score(y_te, p_lr4))

            lr_full = LogisticRegression()
            lr_full.fit(prep.X_train_full, y_tr)
            p_lr_full = lr_full.predict_proba(prep.X_test_full)[:, 1]
            auc_lr_full = float(roc_auc_score(y_te, p_lr_full))

            for arch_label, arch_type, n_q, n_l, is_mean in arch_configs:
                X_tr = X_tr_8q if n_q == 8 else X_tr_4q
                X_te = X_te_8q if n_q == 8 else X_te_4q

                # 1. 0-CNOT Variant
                c_0 = create_evaluator(arch_type, n_q, n_l, use_cnots=False)
                auc_0, rec_0, acc_0 = train_and_eval_vqc(c_0, n_q, n_l, is_mean, X_tr, y_tr, X_te, y_te, s, max_iter=50)

                # 2. Ring-CNOT Variant
                c_ring = create_evaluator(arch_type, n_q, n_l, use_cnots=True)
                auc_ring, rec_ring, acc_ring = train_and_eval_vqc(c_ring, n_q, n_l, is_mean, X_tr, y_tr, X_te, y_te, s, max_iter=50)

                records.append({
                    "dataset": dname,
                    "seed": s,
                    "architecture": arch_label,
                    "auc_0cnot": round(auc_0, 4),
                    "auc_ring": round(auc_ring, 4),
                    "auc_diff (ring - 0)": round(auc_ring - auc_0, 4),
                    "recall_0cnot": round(rec_0, 4),
                    "recall_ring": round(rec_ring, 4),
                    "accuracy_0cnot": round(acc_0, 4),
                    "accuracy_ring": round(acc_ring, 4),
                    "auc_lr4": round(auc_lr4, 4),
                    "auc_lr_full": round(auc_lr_full, 4),
                })

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(OUT_DIR, "phase2d_feasibility_benchmark.csv"), index=False)
    print(f"\nSaved Feasibility Results -> {os.path.join(OUT_DIR, 'phase2d_feasibility_benchmark.csv')} (Elapsed: {time.time()-t_start:.1f} s)")

    # Statistical Significance Analysis (Paired t-test and Wilcoxon)
    print("\n" + "="*80)
    print("STATISTICAL PAIRED TEST: DOES ENTANGLEMENT (RING-CNOT) BEAT 0-CNOT?")
    print("="*80)

    summary_rows = []
    for (dname, arch), grp in df.groupby(["dataset", "architecture"], sort=False):
        diffs = grp["auc_diff (ring - 0)"].values
        m_diff = float(np.mean(diffs))
        s_diff = float(np.std(diffs))
        # Paired t-test
        t_stat, p_val_t = stats.ttest_rel(grp["auc_ring"], grp["auc_0cnot"])
        # Wilcoxon signed rank test
        try:
            w_stat, p_val_w = stats.wilcoxon(grp["auc_ring"], grp["auc_0cnot"])
        except Exception:
            p_val_w = 1.0

        m_0, h_0, _ = stats.sem(grp["auc_0cnot"]) * stats.t.ppf(0.975, len(grp)-1), 0, 0
        mean_0 = float(np.mean(grp["auc_0cnot"]))
        mean_ring = float(np.mean(grp["auc_ring"]))
        ci_diff = float(stats.sem(diffs) * stats.t.ppf(0.975, len(diffs)-1))

        is_significant = (p_val_t < 0.05) and (m_diff > 0)

        summary_rows.append({
            "Dataset": dname,
            "Architecture": arch,
            "Mean AUC (0-CNOT)": f"{mean_0:.4f}",
            "Mean AUC (Ring)": f"{mean_ring:.4f}",
            "Paired Gain (Ring - 0)": f"{m_diff:+.4f} +/- {ci_diff:.4f}",
            "t-test p-value": f"{p_val_t:.4f}",
            "Wilcoxon p-val": f"{p_val_w:.4f}",
            "Significant Gain?": "YES" if is_significant else "NO",
        })

    df_sum = pd.DataFrame(summary_rows)
    print(df_sum.to_string(index=False))
    df_sum.to_csv(os.path.join(OUT_DIR, "phase2d_entanglement_significance.csv"), index=False)
    return df, df_sum


if __name__ == "__main__":
    time_benchmark_units()
    run_feasibility_sweep()
