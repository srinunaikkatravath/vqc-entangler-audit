"""
Claims Table Empirical Verification Script.
Runs dedicated experiments across 5 seeds:
1. L2 Regularizer sweep: lambda in {0.0, 1e-4, 1e-2}
2. TreeSHAP surrogate stability: Kendall tau & top-2 overlap
3. Calibration ablation: Uncalibrated vs Platt vs Isotonic (Brier score & ECE)
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, recall_score, accuracy_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
import xgboost as xgb
import shap

from src.data_preprocessing import prepare_dataset
from src.federated.pipeline import run_federated_training_loop
from scripts.execute_phase2c import load_splits, get_noisy_partitions, t_ci

SEEDS_5 = [42, 123, 999, 101, 777]
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

def compute_ece(probs, y_true, n_bins=10):
    bin_limits = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        idx = (probs >= bin_limits[i]) & (probs < bin_limits[i+1])
        if np.sum(idx) > 0:
            bin_acc = np.mean(y_true[idx])
            bin_conf = np.mean(probs[idx])
            ece += np.sum(idx) / len(y_true) * abs(bin_acc - bin_conf)
    return ece

def run_claims_experiments():
    print("="*80)
    print("CLAIMS TABLE DEDICATED EXPERIMENTS (5 SEEDS)")
    print("="*80)

    # 1. L2 Regularizer Ablation: lambda in {0.0, 1e-4, 1e-2}
    print("\n1. L2 Regularizer Ablation on 8-CNOT Baseline:")
    l2_records = []
    for lam in [0.0, 1e-4, 1e-2]:
        for s in SEEDS_5:
            X_tr, y_tr, X_val, y_val, X_te, y_te = load_splits(s)
            noisy_parts = get_noisy_partitions(X_tr, y_tr, s)
            srv, met = run_federated_training_loop(
                client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
                rounds=6, local_epochs=50, finetune_epochs=25, lambda_reg=lam, random_state=s
            )
            l2_records.append({
                "lambda": lam,
                "seed": s,
                "roc_auc": met["roc_auc"],
                "recall": met["recall"],
                "accuracy": met["accuracy"]
            })
    df_l2 = pd.DataFrame(l2_records)
    df_l2.to_csv(os.path.join(OUT_DIR, "claims_l2_regularizer_ablation.csv"), index=False)
    for lam, grp in df_l2.groupby("lambda"):
        m_auc, h_auc, _ = t_ci(grp["roc_auc"])
        m_rec, h_rec, _ = t_ci(grp["recall"])
        print(f"  lambda = {lam:<6}: AUC = {m_auc:.4f} +/- {h_auc:.4f}, Recall = {m_rec:.4f} +/- {h_rec:.4f}")

    # 2. TreeSHAP Surrogate Stability across seeds
    print("\n2. TreeSHAP Surrogate Stability across seeds:")
    rankings = []
    top2_sets = []
    for s in SEEDS_5:
        X_tr, y_tr, X_val, y_val, X_te, y_te = load_splits(s)
        noisy_parts = get_noisy_partitions(X_tr, y_tr, s)
        srv, met = run_federated_training_loop(
            client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
            rounds=6, local_epochs=50, finetune_epochs=25, random_state=s
        )
        p_train = srv.global_vqc.predict_proba(X_tr)[:, 1]
        surr = xgb.XGBRegressor(n_estimators=30, max_depth=3, random_state=s)
        surr.fit(X_tr, p_train)
        explainer = shap.TreeExplainer(surr)
        shap_vals = explainer.shap_values(X_te)
        mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
        ranking = np.argsort(-mean_abs_shap)
        rankings.append(ranking)
        top2_sets.append(set(ranking[:2]))

    taus = []
    top2_overlaps = []
    for i in range(len(rankings)):
        for j in range(i + 1, len(rankings)):
            tau, _ = stats.kendalltau(rankings[i], rankings[j])
            taus.append(tau)
            ov = len(top2_sets[i].intersection(top2_sets[j])) / 2.0
            top2_overlaps.append(ov)

    m_tau, h_tau, _ = t_ci(taus)
    m_top2, h_top2, _ = t_ci(top2_overlaps)
    print(f"  Pairwise Kendall tau across seeds: {m_tau:.4f} +/- {h_tau:.4f}")
    print(f"  Top-2 Feature Overlap across seeds: {m_top2:.4f} +/- {h_top2:.4f}")

    # 3. Calibration Comparison (Uncalibrated vs Platt vs Isotonic)
    print("\n3. Calibration Ablation (Uncalibrated vs Platt vs Isotonic):")
    calib_rows = []
    for s in SEEDS_5:
        X_tr, y_tr, X_val, y_val, X_te, y_te = load_splits(s)
        noisy_parts = get_noisy_partitions(X_tr, y_tr, s)
        srv, met = run_federated_training_loop(
            client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
            rounds=6, local_epochs=50, finetune_epochs=25, random_state=s
        )
        p_val_raw = srv.global_vqc.predict_proba(X_val)[:, 1]
        p_te_raw = srv.global_vqc.predict_proba(X_te)[:, 1]

        # Uncalibrated
        b_raw = float(brier_score_loss(y_te, p_te_raw))
        ece_raw = float(compute_ece(p_te_raw, y_te))

        # Platt scaling (Logistic Regression)
        platt = LogisticRegression(C=1.0)
        platt.fit(p_val_raw.reshape(-1, 1), y_val)
        p_te_platt = platt.predict_proba(p_te_raw.reshape(-1, 1))[:, 1]
        b_platt = float(brier_score_loss(y_te, p_te_platt))
        ece_platt = float(compute_ece(p_te_platt, y_te))

        # Isotonic regression
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p_val_raw, y_val)
        p_te_iso = iso.predict(p_te_raw)
        b_iso = float(brier_score_loss(y_te, p_te_iso))
        ece_iso = float(compute_ece(p_te_iso, y_te))

        calib_rows.append({
            "seed": s,
            "brier_uncalib": b_raw,
            "brier_platt": b_platt,
            "brier_isotonic": b_iso,
            "ece_uncalib": ece_raw,
            "ece_platt": ece_platt,
            "ece_isotonic": ece_iso,
        })

    df_cal = pd.DataFrame(calib_rows)
    df_cal.to_csv(os.path.join(OUT_DIR, "claims_calibration_ablation.csv"), index=False)
    m_b_raw, h_b_raw, _ = t_ci(df_cal["brier_uncalib"])
    m_b_platt, h_b_platt, _ = t_ci(df_cal["brier_platt"])
    m_b_iso, h_b_iso, _ = t_ci(df_cal["brier_isotonic"])
    m_e_raw, h_e_raw, _ = t_ci(df_cal["ece_uncalib"])
    m_e_platt, h_e_platt, _ = t_ci(df_cal["ece_platt"])
    m_e_iso, h_e_iso, _ = t_ci(df_cal["ece_isotonic"])

    print(f"  Uncalibrated: Brier = {m_b_raw:.4f} +/- {h_b_raw:.4f}, ECE = {m_e_raw:.4f} +/- {h_e_raw:.4f}")
    print(f"  Platt:        Brier = {m_b_platt:.4f} +/- {h_b_platt:.4f}, ECE = {m_e_platt:.4f} +/- {h_e_platt:.4f}")
    print(f"  Isotonic:     Brier = {m_b_iso:.4f} +/- {h_b_iso:.4f}, ECE = {m_e_iso:.4f} +/- {h_e_iso:.4f}")

if __name__ == "__main__":
    run_claims_experiments()
