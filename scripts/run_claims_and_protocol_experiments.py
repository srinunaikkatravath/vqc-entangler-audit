"""
Phase 2d Claims & Protocol Audit Script.
Generates:
1. Protocol reconciliation & cut edges per seed across 10 seeds (Mild & Standard under R1 and R5).
2. L2 Regularizer ablation across 5 seeds.
3. TreeSHAP surrogate stability across 5 seeds.
4. Calibration ablation (Uncalibrated vs Platt vs Isotonic) across 5 seeds.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import time
import copy
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, recall_score, accuracy_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
import xgboost as xgb
import shap

from src.seed import set_all_seeds
from src.federated.circuit import FederatedVQC, CNOT_PAIRS_4Q
from src.federated.server import FederatedServer
from src.federated.client import HospitalClient
from src.federated.pipeline import run_federated_training_loop
from scripts.execute_phase2c import load_splits, get_noisy_partitions, t_ci

SEEDS_10 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)


# ==============================================================================
# 1. CUT EDGES & SURGERY TIMING (Round 1 vs Round 5)
# ==============================================================================
def audit_surgery_cuts_and_timing():
    print("="*80)
    print("ITEM 1: CUT LAYER & EDGES PER SEED (ROUND 1 vs ROUND 5 TIMING)")
    print("="*80)

    rows = []
    for s in SEEDS_10:
        X_tr, y_tr, X_val, y_val, X_te, y_te = load_splits(s)
        noisy_parts = get_noisy_partitions(X_tr, y_tr, s)

        # Baseline
        srv_base, met_base = run_federated_training_loop(
            client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
            rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode=None, random_state=s
        )

        # Canonical 5-CNOT (with threshold calibration)
        srv_c5 = FederatedServer(X_test=X_te, y_test=y_te, random_state=s)
        can_mask = np.array([1, 1, 1, 0, 1, 0, 1, 0], dtype=int)
        srv_c5.global_vqc.update_mask(can_mask)
        clients_c5 = [HospitalClient(client_id=k, X_train=noisy_parts[k][0], y_train=noisy_parts[k][1], random_state=s) for k in range(5)]
        for k in range(5):
            clients_c5[k].vqc.update_mask(can_mask)
        for r in range(6):
            payloads = []
            for k in range(5):
                clients_c5[k].vqc = copy.deepcopy(srv_c5.global_vqc)
                payloads.append(clients_c5[k].train_local(max_iter=50, surgery_mode=None))
            srv_c5.aggregate(payloads)
        srv_c5.calibrate_threshold(X_val, y_val)
        met_c5 = srv_c5.evaluate()

        # Mild Surgery (Round 1)
        srv_m1, met_m1 = run_federated_training_loop(
            client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
            rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode="mild", round_surgery=1, random_state=s
        )

        # Mild Surgery (Round 5)
        srv_m5, met_m5 = run_federated_training_loop(
            client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
            rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode="mild", round_surgery=5, random_state=s
        )

        # Standard Surgery (Round 1)
        srv_s1, met_s1 = run_federated_training_loop(
            client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
            rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode="standard", round_surgery=1, random_state=s
        )

        # Standard Surgery (Round 5)
        srv_s5, met_s5 = run_federated_training_loop(
            client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
            rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode="standard", round_surgery=5, random_state=s
        )

        runs = [
            ("Baseline (8-CNOT)", met_base, srv_base.global_vqc.cnot_mask, "None"),
            ("Canonical 5-CNOT (Calibrated)", met_c5, can_mask, "None"),
            ("Mild Surgery (Round 1)", met_m1, srv_m1.global_vqc.cnot_mask, "Round 1"),
            ("Mild Surgery (Round 5)", met_m5, srv_m5.global_vqc.cnot_mask, "Round 5"),
            ("Standard Surgery (Round 1)", met_s1, srv_s1.global_vqc.cnot_mask, "Round 1"),
            ("Standard Surgery (Round 5)", met_s5, srv_s5.global_vqc.cnot_mask, "Round 5"),
        ]

        for m_name, met, mask, timing in runs:
            cut_idx = np.where(np.array(mask) == 0)[0].tolist()
            if len(cut_idx) == 0:
                cut_layer = "None"
            elif all(i < 4 for i in cut_idx):
                cut_layer = "Layer 0"
            elif all(i >= 4 for i in cut_idx):
                cut_layer = "Layer 1"
            else:
                cut_layer = "Mixed"

            rows.append({
                "seed": s,
                "model": m_name,
                "timing": timing,
                "active_cnots": int(np.sum(mask)),
                "cut_layer": cut_layer,
                "cut_edges": str(cut_idx),
                "threshold": round(met.get("threshold", 0.5), 4),
                "accuracy": round(met["accuracy"], 4),
                "recall": round(met["recall"], 4),
                "specificity": round(met["specificity"], 4),
                "roc_auc": round(met["roc_auc"], 4),
                "auprc": round(met.get("auprc", 0.0), 4),
                "sens_at_90_spec": round(met["sens_at_90_spec"], 4),
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "phase2d_protocol_reconciliation_10seeds.csv"), index=False)
    print(f"Saved -> {os.path.join(OUT_DIR, 'phase2d_protocol_reconciliation_10seeds.csv')}")

    # Summary table
    print("\nSUMMARY ACROSS 10 SEEDS (MEAN +/- 95% CI):")
    summary = []
    for m_name, grp in df.groupby("model", sort=False):
        m_auc, h_auc, _ = t_ci(grp["roc_auc"])
        m_rec, h_rec, _ = t_ci(grp["recall"])
        m_sens, h_sens, _ = t_ci(grp["sens_at_90_spec"])
        m_auprc, h_auprc, _ = t_ci(grp["auprc"])
        m_th, h_th, _ = t_ci(grp["threshold"])
        summary.append({
            "Model": m_name,
            "Timing": grp["timing"].iloc[0],
            "Threshold": f"{m_th:.4f} +/- {h_th:.4f}",
            "ROC-AUC": f"{m_auc:.4f} +/- {h_auc:.4f}",
            "AUPRC": f"{m_auprc:.4f} +/- {h_auprc:.4f}",
            "Recall": f"{m_rec:.4f} +/- {h_rec:.4f}",
            "Sens@90%Spec": f"{m_sens:.4f} +/- {h_sens:.4f}",
        })
    df_sum = pd.DataFrame(summary)
    print(df_sum.to_string(index=False))

    # Cut analysis table
    print("\nCUT LAYER & EDGES PER SEED FOR MILD AND STANDARD SURGERY:")
    sub = df[df["model"].str.contains("Mild|Standard")][["seed", "model", "cut_layer", "cut_edges", "roc_auc", "recall"]]
    print(sub.to_string(index=False))


# ==============================================================================
# 2. CLAIMS EXPERIMENTS (L2, TreeSHAP, Calibration)
# ==============================================================================
def run_claims_experiments():
    print("\n" + "="*80)
    print("ITEM 8: DEDICATED EXPERIMENTS FOR CLAIMS TABLE")
    print("="*80)

    # A. L2 Sweep across 5 seeds
    print("\nA. L2 Regularizer Ablation (lambda in {0, 1e-4, 1e-2}) on Baseline:")
    l2_rows = []
    for lam in [0.0, 1e-4, 1e-2]:
        for s in [42, 123, 999, 101, 777]:
            X_tr, y_tr, X_val, y_val, X_te, y_te = load_splits(s)
            noisy_parts = get_noisy_partitions(X_tr, y_tr, s)
            srv, met = run_federated_training_loop(
                client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
                rounds=6, local_epochs=50, finetune_epochs=25, lambda_reg=lam, random_state=s
            )
            l2_rows.append({"lambda": lam, "seed": s, "roc_auc": met["roc_auc"], "recall": met["recall"]})
    df_l2 = pd.DataFrame(l2_rows)
    for lam, grp in df_l2.groupby("lambda"):
        m_auc, h_auc, _ = t_ci(grp["roc_auc"])
        m_rec, h_rec, _ = t_ci(grp["recall"])
        print(f"  lambda = {lam:<6}: AUC = {m_auc:.4f} +/- {h_auc:.4f}, Recall = {m_rec:.4f} +/- {h_rec:.4f}")
    df_l2.to_csv(os.path.join(OUT_DIR, "l2_regularizer_sweep.csv"), index=False)

    # B. TreeSHAP Surrogate Stability across 5 seeds
    print("\nB. TreeSHAP Surrogate Stability (Kendall tau & Top-2 Overlap):")
    feature_rankings = []
    top2_sets = []
    for s in [42, 123, 999, 101, 777]:
        X_tr, y_tr, X_val, y_val, X_te, y_te = load_splits(s)
        noisy_parts = get_noisy_partitions(X_tr, y_tr, s)
        srv, met = run_federated_training_loop(
            client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
            rounds=6, local_epochs=50, finetune_epochs=25, random_state=s
        )
        p_tr = srv.global_vqc.predict_proba(X_tr)[:, 1]
        surr = xgb.XGBRegressor(n_estimators=30, max_depth=3, random_state=s)
        surr.fit(X_tr, p_tr)
        explainer = shap.TreeExplainer(surr)
        shap_vals = explainer.shap_values(X_te)
        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        rank = np.argsort(-mean_abs)
        feature_rankings.append(rank)
        top2_sets.append(set(rank[:2]))

    taus = []
    top2_ov = []
    for i in range(len(feature_rankings)):
        for j in range(i + 1, len(feature_rankings)):
            tau, _ = stats.kendalltau(feature_rankings[i], feature_rankings[j])
            taus.append(tau)
            ov = len(top2_sets[i].intersection(top2_sets[j])) / 2.0
            top2_ov.append(ov)
    m_tau, h_tau, _ = t_ci(taus)
    m_top2, h_top2, _ = t_ci(top2_ov)
    print(f"  Surrogate Ranking Kendall tau: {m_tau:.4f} +/- {h_tau:.4f}")
    print(f"  Surrogate Top-2 Overlap:       {m_top2:.4f} +/- {h_top2:.4f}")

    # C. Calibration Comparison
    print("\nC. Calibration Ablation (Uncalibrated vs Platt vs Isotonic Brier Score):")
    calib_rows = []
    for s in [42, 123, 999, 101, 777]:
        X_tr, y_tr, X_val, y_val, X_te, y_te = load_splits(s)
        noisy_parts = get_noisy_partitions(X_tr, y_tr, s)
        srv, met = run_federated_training_loop(
            client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
            rounds=6, local_epochs=50, finetune_epochs=25, random_state=s
        )
        p_val_raw = srv.global_vqc.predict_proba(X_val)[:, 1]
        p_te_raw = srv.global_vqc.predict_proba(X_te)[:, 1]

        b_raw = brier_score_loss(y_te, p_te_raw)
        
        platt = LogisticRegression(C=1.0)
        platt.fit(p_val_raw.reshape(-1, 1), y_val)
        p_te_platt = platt.predict_proba(p_te_raw.reshape(-1, 1))[:, 1]
        b_platt = brier_score_loss(y_te, p_te_platt)

        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p_val_raw, y_val)
        p_te_iso = iso.predict(p_te_raw)
        b_iso = brier_score_loss(y_te, p_te_iso)

        calib_rows.append({"seed": s, "brier_raw": b_raw, "brier_platt": b_platt, "brier_iso": b_iso})

    df_cal = pd.DataFrame(calib_rows)
    m_raw, h_raw, _ = t_ci(df_cal["brier_raw"])
    m_platt, h_platt, _ = t_ci(df_cal["brier_platt"])
    m_iso, h_iso, _ = t_ci(df_cal["brier_iso"])
    print(f"  Uncalibrated Brier: {m_raw:.4f} +/- {h_raw:.4f}")
    print(f"  Platt Scaling Brier: {m_platt:.4f} +/- {h_platt:.4f}")
    print(f"  Isotonic Brier:     {m_iso:.4f} +/- {h_iso:.4f}")
    df_cal.to_csv(os.path.join(OUT_DIR, "calibration_ablation_5seeds.csv"), index=False)


if __name__ == "__main__":
    t0 = time.time()
    audit_surgery_cuts_and_timing()
    run_claims_experiments()
    print(f"\nAll Audits Finished in {time.time()-t0:.1f} s")
