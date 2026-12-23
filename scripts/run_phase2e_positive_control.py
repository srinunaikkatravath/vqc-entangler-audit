"""
Phase 2e Item 4(c): Positive Control Experiment.
Evaluates synthetic datasets where entanglement is mathematically required:
1. 2-bit Parity / XOR: y = (x0 > pi/2) XOR (x1 > pi/2)
2. Continuous Non-linear Interaction: y = 1 if (x0 - pi/2)*(x1 - pi/2) > 0 else 0
Features x2, x3 are independent continuous noise features in [0, pi].

Compares across 20 seeds:
- 0-CNOT (Single Z0 readout) - mathematically restricted to 1-qubit marginal (cannot solve XOR)
- Ring-CNOT (Single Z0 readout) - 8 CNOTs
- Linear-Chain CNOT (Single Z0 readout) - 6 CNOTs (0-1, 1-2, 2-3 in both layers)
- Ring-CNOT with Mean All-Z Readout (mean over all 4 qubits)
- Classical baselines: Logistic Regression, MLP (1 hidden layer, 16 units), XGBoost

Reports ROC-AUC, Accuracy, Paired Difference, and p-values.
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
import xgboost as xgb
import pennylane as qml

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)
SEEDS_20 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90, 111, 222, 333, 444, 555, 666, 778, 888, 998, 1000]


def generate_synthetic_data(task: str, n_samples: int = 400, seed: int = 42):
    rng = np.random.RandomState(seed)
    X = rng.uniform(0, np.pi, size=(n_samples, 4))
    if task == "xor":
        b0 = (X[:, 0] > np.pi / 2).astype(int)
        b1 = (X[:, 1] > np.pi / 2).astype(int)
        y = (b0 ^ b1).astype(int)
    elif task == "interaction":
        y = (((X[:, 0] - np.pi / 2) * (X[:, 1] - np.pi / 2)) > 0).astype(int)
    else:
        raise ValueError(f"Unknown task: {task}")

    # Split: 250 train, 50 val, 100 test
    X_tr, y_tr = X[:250], y[:250]
    X_val, y_val = X[250:300], y[250:300]
    X_te, y_te = X[300:], y[300:]
    return X_tr, y_tr, X_val, y_val, X_te, y_te


def build_qnode(topology: str, readout: str, reupload: bool = False):
    dev = qml.device("default.qubit", wires=4)

    @qml.qnode(dev, interface="autograd")
    def circuit(x, weights):
        qml.AngleEmbedding(x, wires=range(4), rotation="Y")
        for l in range(2):
            if l > 0 and reupload:
                qml.AngleEmbedding(x, wires=range(4), rotation="Y")
            for i in range(4):
                qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)

            if topology == "0-cnot":
                pass
            elif topology == "ring":
                stride = (l % 3) + 1
                for i in range(4):
                    qml.CNOT(wires=[i, (i + stride) % 4])
            elif topology == "linear":
                qml.CNOT(wires=[0, 1])
                qml.CNOT(wires=[1, 2])
                qml.CNOT(wires=[2, 3])

        if readout == "z0":
            return qml.expval(qml.PauliZ(0))
        elif readout == "all_z":
            return [qml.expval(qml.PauliZ(i)) for i in range(4)]

    return circuit


def train_and_eval_quantum(qnode, readout, X_tr, y_tr, X_val, y_val, X_te, y_te, seed=42, maxiter=250):
    rng = np.random.RandomState(seed)
    w0 = rng.uniform(0, 2 * np.pi, size=24)
    bias0 = 0.0
    init_params = np.append(w0, bias0)

    def loss_fn(params):
        w = params[:24].reshape((2, 4, 3))
        b = params[24]
        raw = qnode(X_tr, w)
        if readout == "all_z":
            # Mean across all 4 qubits
            raw = np.mean(np.array(raw), axis=0)
        else:
            raw = np.asarray(raw, dtype=float)
        z = raw + b
        z = np.clip(z, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        eps = 1e-7
        return -np.mean(y_tr * np.log(p + eps) + (1 - y_tr) * np.log(1 - p + eps))

    res = minimize(loss_fn, init_params, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.2})
    best_w = res.x[:24].reshape((2, 4, 3))
    best_b = res.x[24]

    # Evaluate on val to check threshold & orientation
    val_raw = qnode(X_val, best_w)
    if readout == "all_z":
        val_raw = np.mean(np.array(val_raw), axis=0)
    else:
        val_raw = np.asarray(val_raw, dtype=float)
    val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_raw + best_b, -30, 30)))

    # Orientation check on validation set
    flip_orientation = False
    val_auc = roc_auc_score(y_val, val_probs)
    if val_auc < 0.5:
        flip_orientation = True
        val_probs = 1.0 - val_probs

    best_th = 0.5
    best_acc = -1.0
    for th in np.linspace(0.1, 0.9, 81):
        acc = accuracy_score(y_val, (val_probs >= th).astype(int))
        if acc > best_acc:
            best_acc = acc
            best_th = th

    # Evaluate on test set
    te_raw = qnode(X_te, best_w)
    if readout == "all_z":
        te_raw = np.mean(np.array(te_raw), axis=0)
    else:
        te_raw = np.asarray(te_raw, dtype=float)
    te_probs = 1.0 / (1.0 + np.exp(-np.clip(te_raw + best_b, -30, 30)))
    if flip_orientation:
        te_probs = 1.0 - te_probs

    te_preds = (te_probs >= best_th).astype(int)
    te_auc = float(roc_auc_score(y_te, te_probs))
    te_acc = float(accuracy_score(y_te, te_preds))
    return te_auc, te_acc


def run_positive_control():
    print("=" * 80)
    print("PHASE 2e - ITEM 4(c): POSITIVE CONTROL (XOR & MULTIPLICATIVE INTERACTION)")
    print("=" * 80)

    circuits = {
        "0-CNOT (Single Z0)":          (build_qnode("0-cnot", "z0"), "z0"),
        "Ring-CNOT (Single Z0)":       (build_qnode("ring", "z0"), "z0"),
        "Linear-CNOT (Single Z0)":     (build_qnode("linear", "z0"), "z0"),
        "Ring-CNOT (All-Z Mean)":      (build_qnode("ring", "all_z"), "all_z"),
        "Ring-CNOT (Re-uploading)":    (build_qnode("ring", "z0", reupload=True), "z0"),
    }

    raw_records = []

    for task in ["xor", "interaction"]:
        print(f"\n--- Running Positive Control Task: {task.upper()} (20 Seeds) ---")
        for s in SEEDS_20:
            X_tr, y_tr, X_val, y_val, X_te, y_te = generate_synthetic_data(task, n_samples=400, seed=s)

            # Classical Baselines
            # 1. Logistic Regression
            lr = LogisticRegression(random_state=s).fit(X_tr, y_tr)
            p_lr = lr.predict_proba(X_te)[:, 1]
            auc_lr = float(roc_auc_score(y_te, p_lr))
            acc_lr = float(accuracy_score(y_te, (p_lr >= 0.5).astype(int)))
            raw_records.append({"task": task, "seed": s, "model": "Logistic Regression", "roc_auc": auc_lr, "accuracy": acc_lr})

            # 2. MLP
            mlp = MLPClassifier(hidden_layer_sizes=(16,), max_iter=500, random_state=s).fit(X_tr, y_tr)
            p_mlp = mlp.predict_proba(X_te)[:, 1]
            auc_mlp = float(roc_auc_score(y_te, p_mlp))
            acc_mlp = float(accuracy_score(y_te, (p_mlp >= 0.5).astype(int)))
            raw_records.append({"task": task, "seed": s, "model": "Classical MLP (16 hidden)", "roc_auc": auc_mlp, "accuracy": acc_mlp})

            # 3. XGBoost
            xgb_model = xgb.XGBClassifier(n_estimators=50, max_depth=3, eval_metric="logloss", random_state=s).fit(X_tr, y_tr)
            p_xgb = xgb_model.predict_proba(X_te)[:, 1]
            auc_xgb = float(roc_auc_score(y_te, p_xgb))
            acc_xgb = float(accuracy_score(y_te, (p_xgb >= 0.5).astype(int)))
            raw_records.append({"task": task, "seed": s, "model": "XGBoost", "roc_auc": auc_xgb, "accuracy": acc_xgb})

            # Quantum Models
            for c_name, (qn, rd) in circuits.items():
                auc_q, acc_q = train_and_eval_quantum(qn, rd, X_tr, y_tr, X_val, y_val, X_te, y_te, seed=s, maxiter=250)
                raw_records.append({"task": task, "seed": s, "model": c_name, "roc_auc": auc_q, "accuracy": acc_q})

    df_raw = pd.DataFrame(raw_records)
    csv_raw = os.path.join(OUT_DIR, "phase2e_positive_control.csv")
    df_raw.to_csv(csv_raw, index=False)
    print(f"\nSaved raw positive control results to {csv_raw}")

    # Summary table
    summary_records = []
    for task in ["xor", "interaction"]:
        task_sub = df_raw[df_raw["task"] == task]
        # Reference 0-CNOT
        c0_aucs = task_sub[task_sub["model"] == "0-CNOT (Single Z0)"]["roc_auc"].values
        for m in task_sub["model"].unique():
            sub = task_sub[task_sub["model"] == m]
            aucs = sub["roc_auc"].values
            accs = sub["accuracy"].values
            n = len(aucs)

            diff_c0 = aucs - c0_aucs
            m_diff = np.mean(diff_c0)
            ci_diff = stats.t.ppf(0.975, df=n-1) * stats.sem(diff_c0)
            p_val = stats.ttest_rel(aucs, c0_aucs).pvalue if not np.allclose(diff_c0, 0) else 1.0

            summary_records.append({
                "task": task,
                "model": m,
                "auc_mean": np.mean(aucs),
                "auc_ci95": stats.t.ppf(0.975, df=n-1) * stats.sem(aucs),
                "acc_mean": np.mean(accs),
                "acc_ci95": stats.t.ppf(0.975, df=n-1) * stats.sem(accs),
                "paired_diff_vs_0cnot": m_diff,
                "paired_ci95": ci_diff,
                "p_value_vs_0cnot": p_val
            })

    df_sum = pd.DataFrame(summary_records)
    csv_sum = os.path.join(OUT_DIR, "phase2e_positive_control_summary.csv")
    df_sum.to_csv(csv_sum, index=False)
    print(f"Saved summary positive control results to {csv_sum}\n")
    print(df_sum[["task", "model", "auc_mean", "auc_ci95", "acc_mean", "paired_diff_vs_0cnot", "p_value_vs_0cnot"]].to_string(index=False))


if __name__ == "__main__":
    run_positive_control()
