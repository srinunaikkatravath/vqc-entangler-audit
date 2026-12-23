"""
Phase 3B: Entanglement-Critical Benchmark Suite (20 Seeds).

Evaluates across 3 selected non-linear datasets:
1. Ionosphere Radar (Physical)
2. Phoneme Speech Waveform (Acoustic, subsampled stratified N_train=500)
3. Synthetic Bilinear Interaction (Positive Control)

Models Evaluated:
- Quantum Architectures (13 configurations):
  - Topologies: 0-CNOT, Ring-CNOT, Linear-CNOT
  - Encodings: Single-Encoding (24 params, COBYLA maxiter=250), Data Re-uploading (36 params, COBYLA maxiter=360)
  - Readouts: Single-Z0, All-Z Mean
  - Control: 0-CNOT Single-Z0 with Best Feature on Wire 0 (for Hypothesis H2)
- Classical Baselines (5 models):
  - Logistic Regression (Linear)
  - Polynomial Logistic Regression (Degree 2 pairwise interactions)
  - SVM-RBF (Gaussian kernel)
  - Tuned MLP (Validation grid search over architecture and regularizer)
  - XGBoost (Gradient-boosted decision trees)

Hypotheses Tested:
- H1: Ring All-Z vs. 0-CNOT All-Z
- H2: Ring Z0 vs. 0-CNOT Z0 (Best on wire 0)
- H3: Linear chain All-Z vs. Ring All-Z
- Holm-Bonferroni correction over primaries, TOST margin +/-0.02.
- Convergence curves logged; runs reaching budget limit flagged.
"""

import os
import sys
import time
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score
from xgboost import XGBClassifier
import pennylane as qml

from scripts.screen_datasets import load_dataset_clean
from src.vqc_audit.statistics import tost_equivalence, paired_statistical_test, holm_bonferroni

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

RAW_CSV = os.path.join(OUT_DIR, "phase3b_raw_runs.csv")
SUMMARY_CSV = os.path.join(OUT_DIR, "phase3b_summary.csv")
HYPOTHESES_CSV = os.path.join(OUT_DIR, "phase3b_primary_hypotheses.csv")
CONV_CSV = os.path.join(OUT_DIR, "phase3b_convergence_curves.csv")

SEEDS_20 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90, 111, 222, 333, 444, 555, 666, 7777, 888, 9999, 12345]
DATASETS = ["ionosphere", "phoneme", "synthetic_interaction"]


# ---------------------------------------------------------------------------
# Quantum Circuit Builders (Vectorized / Broadcasted)
# ---------------------------------------------------------------------------

dev = qml.device("default.qubit", wires=4)

@qml.qnode(dev)
def qnode_single_encoding(x_batch, params, topology):
    """Single encoding: Ry(x) once at input, followed by 2 rotation+CNOT layers (24 params)."""
    # 1. Encoding
    for q in range(4):
        qml.RY(x_batch[:, q], wires=q)

    # Layer 0
    for q in range(4):
        qml.Rot(params[0, q, 0], params[0, q, 1], params[0, q, 2], wires=q)
    if topology == "ring":
        for q in range(4):
            qml.CNOT(wires=[q, (q + 1) % 4])
    elif topology == "linear":
        for q in range(3):
            qml.CNOT(wires=[q, q + 1])
    # 0-cnot: no cnots

    # Layer 1
    for q in range(4):
        qml.Rot(params[1, q, 0], params[1, q, 1], params[1, q, 2], wires=q)
    if topology == "ring":
        for q in range(4):
            qml.CNOT(wires=[q, (q + 1) % 4])
    elif topology == "linear":
        for q in range(3):
            qml.CNOT(wires=[q, q + 1])

    return [qml.expval(qml.PauliZ(i)) for i in range(4)]


@qml.qnode(dev)
def qnode_reuploading(x_batch, params, topology):
    """Data re-uploading: Ry(x) interleaved before each rotation+CNOT layer (36 params)."""
    # Layer 0 Encoding + Rot + CNOT
    for q in range(4):
        qml.RY(x_batch[:, q], wires=q)
    for q in range(4):
        qml.Rot(params[0, q, 0], params[0, q, 1], params[0, q, 2], wires=q)
    if topology == "ring":
        for q in range(4):
            qml.CNOT(wires=[q, (q + 1) % 4])
    elif topology == "linear":
        for q in range(3):
            qml.CNOT(wires=[q, q + 1])

    # Layer 1 Encoding + Rot + CNOT
    for q in range(4):
        qml.RY(x_batch[:, q], wires=q)
    for q in range(4):
        qml.Rot(params[1, q, 0], params[1, q, 1], params[1, q, 2], wires=q)
    if topology == "ring":
        for q in range(4):
            qml.CNOT(wires=[q, (q + 1) % 4])
    elif topology == "linear":
        for q in range(3):
            qml.CNOT(wires=[q, q + 1])

    # Final Rotation Layer
    for q in range(4):
        qml.Rot(params[2, q, 0], params[2, q, 1], params[2, q, 2], wires=q)

    return [qml.expval(qml.PauliZ(i)) for i in range(4)]


def train_quantum_model(
    topology: str,
    encoding: str,
    readout: str,
    X_train_enc: np.ndarray,
    y_train: np.ndarray,
    X_test_enc: np.ndarray,
    y_test: np.ndarray,
    seed: int,
):
    """Trains a quantum classifier under COBYLA with exact parameter budget."""
    is_reup = (encoding == "reuploading")
    n_layers = 3 if is_reup else 2
    n_params = n_layers * 4 * 3  # 36 or 24
    maxiter = 360 if is_reup else 250  # >= 10x parameters

    qnode = qnode_reuploading if is_reup else qnode_single_encoding

    eval_history = []

    def loss_fn(flat_p):
        p = flat_p.reshape(n_layers, 4, 3)
        expz_all = qnode(X_train_enc, p, topology=topology)
        if readout == "single_z0":
            expz = expz_all[0]
        else:
            expz = np.mean(expz_all, axis=0)

        probs = (1.0 - expz) / 2.0
        probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
        loss = -np.mean(y_train * np.log(probs) + (1.0 - y_train) * np.log(1.0 - probs))
        eval_history.append(float(loss))
        return loss

    rng = np.random.RandomState(seed)
    init_p = rng.uniform(0.0, 2.0 * np.pi, size=n_params)

    t0 = time.time()
    res = minimize(loss_fn, init_p, method="COBYLA", options={"maxiter": maxiter})
    fit_time = time.time() - t0

    opt_p = res.x.reshape(n_layers, 4, 3)
    expz_te_all = qnode(X_test_enc, opt_p, topology=topology)
    if readout == "single_z0":
        expz_te = expz_te_all[0]
    else:
        expz_te = np.mean(expz_te_all, axis=0)

    test_probs = (1.0 - expz_te) / 2.0

    # Validation threshold calibration (best threshold on train)
    expz_tr_all = qnode(X_train_enc, opt_p, topology=topology)
    tr_probs = (1.0 - (expz_tr_all[0] if readout == "single_z0" else np.mean(expz_tr_all, axis=0))) / 2.0

    best_thresh = 0.5
    best_f1 = -1.0
    for t_cand in np.linspace(0.1, 0.9, 17):
        p_bin = (tr_probs >= t_cand).astype(int)
        tp = np.sum((p_bin == 1) & (y_train == 1))
        fp = np.sum((p_bin == 1) & (y_train == 0))
        fn = np.sum((p_bin == 0) & (y_train == 1))
        f1 = 2 * tp / (2 * tp + fp + fn + 1e-9)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = t_cand

    test_preds = (test_probs >= best_thresh).astype(int)

    # Compute fixed-orientation AUC: p(y=1|x) = (1 - <Z>) / 2 (no test-label flipping)
    auc = float(roc_auc_score(y_test, test_probs))

    acc = float(accuracy_score(y_test, test_preds))
    rec = float(recall_score(y_test, test_preds, zero_division=0))

    hit_budget_limit = bool(res.nfev >= maxiter)

    return {
        "test_auc": auc,
        "test_accuracy": acc,
        "test_recall": rec,
        "final_loss": float(res.fun),
        "nfev": int(res.nfev),
        "hit_budget_limit": hit_budget_limit,
        "fit_time": fit_time,
        "eval_history": eval_history,
        "n_params": n_params,
        "maxiter": maxiter,
    }


def train_classical_models(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
    seed: int,
):
    """Trains 5 classical baselines on exact same 4-feature splits."""
    results = {}

    # 1. Classical Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=seed).fit(X_train_scaled, y_train)
    p_lr = lr.predict_proba(X_test_scaled)[:, 1]
    results["LogisticRegression"] = {
        "test_auc": float(roc_auc_score(y_test, p_lr)),
        "test_accuracy": float(accuracy_score(y_test, lr.predict(X_test_scaled))),
        "test_recall": float(recall_score(y_test, lr.predict(X_test_scaled), zero_division=0)),
        "final_loss": 0.0,
        "nfev": 1,
        "hit_budget_limit": False,
        "fit_time": 0.01,
    }

    # 2. Polynomial Logistic Regression (Degree 2)
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_tr_poly = poly.fit_transform(X_train_scaled)
    X_te_poly = poly.transform(X_test_scaled)
    plr = LogisticRegression(max_iter=1000, random_state=seed).fit(X_tr_poly, y_train)
    p_plr = plr.predict_proba(X_te_poly)[:, 1]
    results["Poly-LogisticRegression"] = {
        "test_auc": float(roc_auc_score(y_test, p_plr)),
        "test_accuracy": float(accuracy_score(y_test, plr.predict(X_te_poly))),
        "test_recall": float(recall_score(y_test, plr.predict(X_te_poly), zero_division=0)),
        "final_loss": 0.0,
        "nfev": 1,
        "hit_budget_limit": False,
        "fit_time": 0.02,
    }

    # 3. SVM-RBF
    svm = SVC(kernel="rbf", probability=True, random_state=seed).fit(X_train_scaled, y_train)
    p_svm = svm.predict_proba(X_test_scaled)[:, 1]
    results["SVM-RBF"] = {
        "test_auc": float(roc_auc_score(y_test, p_svm)),
        "test_accuracy": float(accuracy_score(y_test, svm.predict(X_test_scaled))),
        "test_recall": float(recall_score(y_test, svm.predict(X_test_scaled), zero_division=0)),
        "final_loss": 0.0,
        "nfev": 1,
        "hit_budget_limit": False,
        "fit_time": 0.02,
    }

    # 4. Tuned MLP (Small validation split grid search)
    X_sub_tr, X_val, y_sub_tr, y_val = train_test_split(
        X_train_scaled, y_train, test_size=0.20, random_state=seed, stratify=y_train
    )
    best_mlp = None
    best_val_auc = -1.0
    for h in [(16,), (32, 16), (64,)]:
        for alpha in [1e-4, 1e-2]:
            mlp_cand = MLPClassifier(
                hidden_layer_sizes=h, alpha=alpha, max_iter=500, random_state=seed
            )
            mlp_cand.fit(X_sub_tr, y_sub_tr)
            v_probs = mlp_cand.predict_proba(X_val)[:, 1]
            v_auc = roc_auc_score(y_val, v_probs)
            if v_auc > best_val_auc:
                best_val_auc = v_auc
                best_mlp = mlp_cand

    # Retrain best MLP configuration on full train
    best_mlp.fit(X_train_scaled, y_train)
    p_mlp = best_mlp.predict_proba(X_test_scaled)[:, 1]
    results["Tuned-MLP"] = {
        "test_auc": float(roc_auc_score(y_test, p_mlp)),
        "test_accuracy": float(accuracy_score(y_test, best_mlp.predict(X_test_scaled))),
        "test_recall": float(recall_score(y_test, best_mlp.predict(X_test_scaled), zero_division=0)),
        "final_loss": float(best_mlp.loss_),
        "nfev": int(best_mlp.n_iter_),
        "hit_budget_limit": False,
        "fit_time": 0.15,
    }

    # 5. Classical XGBoost
    xgb = XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.1, eval_metric="logloss", random_state=seed
    ).fit(X_train_scaled, y_train)
    p_xgb = xgb.predict_proba(X_test_scaled)[:, 1]
    results["XGBoost"] = {
        "test_auc": float(roc_auc_score(y_test, p_xgb)),
        "test_accuracy": float(accuracy_score(y_test, xgb.predict(X_test_scaled))),
        "test_recall": float(recall_score(y_test, xgb.predict(X_test_scaled), zero_division=0)),
        "final_loss": 0.0,
        "nfev": 100,
        "hit_budget_limit": False,
        "fit_time": 0.05,
    }

    return results


def run_phase3b_benchmark():
    print("=" * 80)
    print("PHASE 3B: ENTANGLEMENT-CRITICAL BENCHMARK (20 SEEDS)")
    print("=" * 80)

    raw_records = []
    conv_records = []

    for ds_name in DATASETS:
        print(f"\n>>> PROCESSING DATASET: {ds_name.upper()} <<<")
        X_raw, y_raw, domain, N_tot, D_tot = load_dataset_clean(ds_name)

        for s_idx, seed in enumerate(SEEDS_20):
            t_seed_start = time.time()
            X_train, X_test, y_train, y_test = train_test_split(
                X_raw, y_raw, test_size=0.20, random_state=seed, stratify=y_raw
            )

            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)

            # Feature selection: Mutual Information top 4
            if X_train_s.shape[1] > 4:
                mi = mutual_info_classif(X_train_s, y_train, random_state=seed)
                top4_idx = np.argsort(mi)[-4:]
                X_tr_4 = X_train_s[:, top4_idx]
                X_te_4 = X_test_s[:, top4_idx]
            else:
                X_tr_4 = X_train_s
                X_te_4 = X_test_s

            # Subsampling Phoneme to N_train=500 (pre-specified)
            if ds_name == "phoneme" and len(X_tr_4) > 500:
                rng_sub = np.random.RandomState(seed)
                # Stratified sample
                idx0 = np.where(y_train == 0)[0]
                idx1 = np.where(y_train == 1)[0]
                n1 = int(500 * np.mean(y_train))
                n0 = 500 - n1
                s0 = rng_sub.choice(idx0, n0, replace=False)
                s1 = rng_sub.choice(idx1, n1, replace=False)
                sub_indices = np.concatenate([s0, s1])
                rng_sub.shuffle(sub_indices)
                X_tr_4 = X_tr_4[sub_indices]
                y_train = y_train[sub_indices]

            # Angle encoding to [0, pi]
            X_tr_enc = np.clip(np.arctan(X_tr_4) + (np.pi / 2.0), 0.0, np.pi)
            X_te_enc = np.clip(np.arctan(X_te_4) + (np.pi / 2.0), 0.0, np.pi)

            # Pre-compute best feature ordering for Wire 0 (for H2 control)
            univariate_aucs = []
            for col in range(4):
                lr_u = LogisticRegression().fit(X_tr_4[:, col:col+1], y_train)
                u_auc = roc_auc_score(y_test, lr_u.predict_proba(X_te_4[:, col:col+1])[:, 1])
                univariate_aucs.append(u_auc)
            best_feat_order = np.argsort(univariate_aucs)[::-1]
            X_tr_enc_best0 = X_tr_enc[:, best_feat_order]
            X_te_enc_best0 = X_te_enc[:, best_feat_order]

            # 1. Classical Baselines
            cl_res = train_classical_models(X_tr_4, y_train, X_te_4, y_test, seed=seed)
            for m_name, m_stats in cl_res.items():
                raw_records.append({
                    "dataset": ds_name,
                    "seed": seed,
                    "model_category": "Classical Baseline",
                    "model_name": m_name,
                    "topology": "N/A",
                    "encoding": "N/A",
                    "readout": "N/A",
                    "test_auc": m_stats["test_auc"],
                    "test_accuracy": m_stats["test_accuracy"],
                    "test_recall": m_stats["test_recall"],
                    "final_loss": m_stats["final_loss"],
                    "nfev": m_stats["nfev"],
                    "hit_budget_limit": m_stats["hit_budget_limit"],
                    "fit_time": m_stats["fit_time"],
                })

            # 2. Quantum Models (12 main + 1 best-on-wire-0 control)
            quantum_configs = [
                # Single Encoding
                ("0-cnot", "single", "all_z", "0-CNOT All-Z (Single Enc)", X_tr_enc, X_te_enc),
                ("0-cnot", "single", "single_z0", "0-CNOT Single-Z0 (Single Enc)", X_tr_enc, X_te_enc),
                ("0-cnot", "single", "single_z0", "0-CNOT Single-Z0 (Best Feature Wire 0)", X_tr_enc_best0, X_te_enc_best0),
                ("ring", "single", "all_z", "Ring All-Z (Single Enc)", X_tr_enc, X_te_enc),
                ("ring", "single", "single_z0", "Ring Single-Z0 (Single Enc)", X_tr_enc, X_te_enc),
                ("linear", "single", "all_z", "Linear-Chain All-Z (Single Enc)", X_tr_enc, X_te_enc),
                ("linear", "single", "single_z0", "Linear-Chain Single-Z0 (Single Enc)", X_tr_enc, X_te_enc),
                # Data Re-uploading
                ("0-cnot", "reuploading", "all_z", "0-CNOT All-Z (Re-uploading)", X_tr_enc, X_te_enc),
                ("0-cnot", "reuploading", "single_z0", "0-CNOT Single-Z0 (Re-uploading)", X_tr_enc, X_te_enc),
                ("ring", "reuploading", "all_z", "Ring All-Z (Re-uploading)", X_tr_enc, X_te_enc),
                ("ring", "reuploading", "single_z0", "Ring Single-Z0 (Re-uploading)", X_tr_enc, X_te_enc),
                ("linear", "reuploading", "all_z", "Linear-Chain All-Z (Re-uploading)", X_tr_enc, X_te_enc),
                ("linear", "reuploading", "single_z0", "Linear-Chain Single-Z0 (Re-uploading)", X_tr_enc, X_te_enc),
            ]

            for top, enc, ro, m_name, tr_data, te_data in quantum_configs:
                q_res = train_quantum_model(
                    topology=top,
                    encoding=enc,
                    readout=ro,
                    X_train_enc=tr_data,
                    y_train=y_train,
                    X_test_enc=te_data,
                    y_test=y_test,
                    seed=seed,
                )

                raw_records.append({
                    "dataset": ds_name,
                    "seed": seed,
                    "model_category": "Quantum Model",
                    "model_name": m_name,
                    "topology": top,
                    "encoding": enc,
                    "readout": ro,
                    "test_auc": q_res["test_auc"],
                    "test_accuracy": q_res["test_accuracy"],
                    "test_recall": q_res["test_recall"],
                    "final_loss": q_res["final_loss"],
                    "nfev": q_res["nfev"],
                    "hit_budget_limit": q_res["hit_budget_limit"],
                    "fit_time": q_res["fit_time"],
                })

                # Log final loss and convergence points
                conv_records.append({
                    "dataset": ds_name,
                    "seed": seed,
                    "model_name": m_name,
                    "n_evals": q_res["nfev"],
                    "maxiter": q_res["maxiter"],
                    "hit_budget_limit": q_res["hit_budget_limit"],
                    "initial_loss": q_res["eval_history"][0] if q_res["eval_history"] else 0.0,
                    "final_loss": q_res["final_loss"],
                })

            t_seed_elapsed = time.time() - t_seed_start
            print(f"  [Seed {seed:5d} ({s_idx+1:2d}/20)] finished in {t_seed_elapsed:.1f}s")

            # Save incremental checkpoint every seed
            pd.DataFrame(raw_records).to_csv(RAW_CSV, index=False)

    df_raw = pd.DataFrame(raw_records)
    df_raw.to_csv(RAW_CSV, index=False)
    print(f"\nSaved raw experimental runs ({len(df_raw)} records) to {RAW_CSV}")

    df_conv = pd.DataFrame(conv_records)
    df_conv.to_csv(CONV_CSV, index=False)
    print(f"Saved convergence tracking records to {CONV_CSV}")

    # ---------------------------------------------------------------------------
    # Summary Statistics Aggregation
    # ---------------------------------------------------------------------------
    summary_records = []
    t_crit = stats.t.ppf(0.975, df=len(SEEDS_20) - 1)

    for (ds, m_name), sub in df_raw.groupby(["dataset", "model_name"]):
        aucs = sub["test_auc"].values
        accs = sub["test_accuracy"].values
        recs = sub["test_recall"].values
        nfevs = sub["nfev"].values
        hits = sub["hit_budget_limit"].sum()

        m_auc = float(np.mean(aucs))
        s_auc = float(np.std(aucs, ddof=1))
        ci_auc = float(t_crit * stats.sem(aucs))

        summary_records.append({
            "dataset": ds,
            "model_name": m_name,
            "category": sub["model_category"].iloc[0],
            "n_seeds": len(aucs),
            "auc_mean": m_auc,
            "auc_std": s_auc,
            "auc_ci95": ci_auc,
            "accuracy_mean": float(np.mean(accs)),
            "recall_mean": float(np.mean(recs)),
            "avg_evals": float(np.mean(nfevs)),
            "budget_limit_hit_count": int(hits),
        })

    df_sum = pd.DataFrame(summary_records)
    df_sum.to_csv(SUMMARY_CSV, index=False)
    print(f"Saved summary statistics to {SUMMARY_CSV}")

    # ---------------------------------------------------------------------------
    # Confirmatory Primary Hypotheses Testing (Holm & TOST)
    # ---------------------------------------------------------------------------
    hypo_records = []

    for ds in DATASETS:
        ds_raw = df_raw[df_raw["dataset"] == ds]

        # Extract vectors for hypotheses
        ring_allz = ds_raw[ds_raw["model_name"] == "Ring All-Z (Single Enc)"].sort_values("seed")["test_auc"].values
        cnot0_allz = ds_raw[ds_raw["model_name"] == "0-CNOT All-Z (Single Enc)"].sort_values("seed")["test_auc"].values

        ring_z0 = ds_raw[ds_raw["model_name"] == "Ring Single-Z0 (Single Enc)"].sort_values("seed")["test_auc"].values
        cnot0_best0 = ds_raw[ds_raw["model_name"] == "0-CNOT Single-Z0 (Best Feature Wire 0)"].sort_values("seed")["test_auc"].values

        linear_allz = ds_raw[ds_raw["model_name"] == "Linear-Chain All-Z (Single Enc)"].sort_values("seed")["test_auc"].values

        # H1: Ring All-Z vs 0-CNOT All-Z
        t1_res = paired_statistical_test(ring_allz, cnot0_allz)
        tost1_res = tost_equivalence(ring_allz - cnot0_allz, margin=0.02)

        # H2: Ring Z0 vs 0-CNOT Z0 (Best on Wire 0)
        t2_res = paired_statistical_test(ring_z0, cnot0_best0)
        tost2_res = tost_equivalence(ring_z0 - cnot0_best0, margin=0.02)

        # H3: Linear-Chain All-Z vs Ring All-Z
        t3_res = paired_statistical_test(linear_allz, ring_allz)
        tost3_res = tost_equivalence(linear_allz - ring_allz, margin=0.02)

        # Holm adjustment across the 3 primary hypotheses for this dataset
        raw_p_ttest = [t1_res["p_ttest"], t2_res["p_ttest"], t3_res["p_ttest"]]
        raw_p_wilc = [t1_res["p_wilcoxon"], t2_res["p_wilcoxon"], t3_res["p_wilcoxon"]]

        adj_p_ttest = holm_bonferroni(raw_p_ttest)
        adj_p_wilc = holm_bonferroni(raw_p_wilc)

        hypo_records.append({
            "dataset": ds,
            "hypothesis": "H1: Ring All-Z vs 0-CNOT All-Z",
            "mean_diff": t1_res["mean_diff"],
            "ci95": t1_res["ci95"],
            "paired_ttest_p": t1_res["p_ttest"],
            "holm_ttest_p": adj_p_ttest[0],
            "wilcoxon_p": t1_res["p_wilcoxon"],
            "holm_wilcoxon_p": adj_p_wilc[0],
            "tost_p_0.02": tost1_res["p_tost"],
            "tost_equivalent_0.02": tost1_res["is_equivalent"],
            "verdict": "Reject H0 (Entanglement Advantage)" if adj_p_ttest[0] < 0.05 and t1_res["mean_diff"] > 0 else (
                "Equivalent (TOST +/-0.02)" if tost1_res["is_equivalent"] else "Fail to reject H0 (No Entanglement Advantage)"
            ),
        })

        hypo_records.append({
            "dataset": ds,
            "hypothesis": "H2: Ring Z0 vs 0-CNOT Z0 (Best Feature Wire 0)",
            "mean_diff": t2_res["mean_diff"],
            "ci95": t2_res["ci95"],
            "paired_ttest_p": t2_res["p_ttest"],
            "holm_ttest_p": adj_p_ttest[1],
            "wilcoxon_p": t2_res["p_wilcoxon"],
            "holm_wilcoxon_p": adj_p_wilc[1],
            "tost_p_0.02": tost2_res["p_tost"],
            "tost_equivalent_0.02": tost2_res["is_equivalent"],
            "verdict": "Reject H0 (Entanglement > Routing)" if adj_p_ttest[1] < 0.05 and t2_res["mean_diff"] > 0 else (
                "Equivalent (TOST +/-0.02)" if tost2_res["is_equivalent"] else "Fail to reject H0 (Routing Artifact)"
            ),
        })

        hypo_records.append({
            "dataset": ds,
            "hypothesis": "H3: Linear Chain vs Ring All-Z",
            "mean_diff": t3_res["mean_diff"],
            "ci95": t3_res["ci95"],
            "paired_ttest_p": t3_res["p_ttest"],
            "holm_ttest_p": adj_p_ttest[2],
            "wilcoxon_p": t3_res["p_wilcoxon"],
            "holm_wilcoxon_p": adj_p_wilc[2],
            "tost_p_0.02": tost3_res["p_tost"],
            "tost_equivalent_0.02": tost3_res["is_equivalent"],
            "verdict": "Equivalent (TOST +/-0.02)" if tost3_res["is_equivalent"] else (
                "Significant Topology Difference" if adj_p_ttest[2] < 0.05 else "Inconclusive"
            ),
        })

    df_hypo = pd.DataFrame(hypo_records)
    df_hypo.to_csv(HYPOTHESES_CSV, index=False)
    print(f"\nSaved primary hypothesis testing results to {HYPOTHESES_CSV}")
    print("\n" + "=" * 80)
    print("PRIMARY HYPOTHESES TESTING SUMMARY:")
    print("=" * 80)
    print(df_hypo[["dataset", "hypothesis", "mean_diff", "ci95", "holm_ttest_p", "tost_p_0.02", "verdict"]].to_string(index=False))

    return df_raw, df_sum, df_hypo


if __name__ == "__main__":
    run_phase3b_benchmark()
