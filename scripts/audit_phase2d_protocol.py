"""
Phase 2d Comprehensive Audit & Protocol Reconciliation Script.
Addresses Items 1, 2, 5, 6, 8 of the Phase 2d requirements:
- Protocol reconciliation (Round 1 vs Round 5 timing, layer & edges cut per seed)
- Canonical 5-CNOT threshold fix and sensitivity at 90% specificity
- Vitality formula (code vs paper)
- Dedicated experiments for Claims table:
  * L2 regularization ablation (lambda in [0, 1e-4, 1e-2])
  * TreeSHAP stability (Kendall tau & top-2 overlap)
  * Calibration ablation (Uncalibrated vs Platt vs Isotonic ECE and Brier score)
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
from sklearn.metrics import (
    roc_auc_score, recall_score, accuracy_score,
    precision_score, f1_score, matthews_corrcoef,
    brier_score_loss, precision_recall_curve, auc
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import shap
from joblib import Parallel, delayed

from src.seed import set_all_seeds
from src.data_preprocessing import prepare_dataset
from src.federated.circuit import FederatedVQC, CNOT_PAIRS_4Q
from src.federated.server import FederatedServer
from src.federated.client import HospitalClient
from src.federated.pipeline import run_federated_training_loop
from scripts.execute_phase2c import load_splits, get_noisy_partitions, t_ci

SEEDS_10 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)


# ==============================================================================
# 1. PROTOCOL RECONCILIATION & SURGERY TIMING (Item 1 & 2)
# ==============================================================================
def eval_seed_protocol(s):
    X_tr, y_tr, X_val, y_val, X_te, y_te = load_splits(s)
    noisy_parts = get_noisy_partitions(X_tr, y_tr, s)

    # Baseline (No surgery)
    srv_base, met_base = run_federated_training_loop(
        client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
        rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode=None, random_state=s
    )

    # Canonical 5-CNOT ([1, 1, 1, 0, 1, 0, 1, 0]) WITH threshold calibration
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
    # CRITICAL FIX: calibrate threshold on validation set
    srv_c5.calibrate_threshold(X_val, y_val)
    met_c5 = srv_c5.evaluate()

    # Mild Surgery - Round 1 timing
    srv_m_r1, met_m_r1 = run_federated_training_loop(
        client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
        rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode="mild", round_surgery=1, random_state=s
    )

    # Mild Surgery - Round 5 timing (Final round)
    srv_m_r5, met_m_r5 = run_federated_training_loop(
        client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
        rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode="mild", round_surgery=5, random_state=s
    )

    # Standard Surgery - Round 1 timing
    srv_s_r1, met_s_r1 = run_federated_training_loop(
        client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
        rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode="standard", round_surgery=1, random_state=s
    )

    # Standard Surgery - Round 5 timing
    srv_s_r5, met_s_r5 = run_federated_training_loop(
        client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
        rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode="standard", round_surgery=5, random_state=s
    )

    models = [
        ("Baseline (8-CNOT)", met_base, srv_base.global_vqc.cnot_mask, "None"),
        ("Canonical 5-CNOT (Fixed Calib)", met_c5, can_mask, "None"),
        ("Mild Surgery (Round 1)", met_m_r1, srv_m_r1.global_vqc.cnot_mask, "Round 1"),
        ("Mild Surgery (Round 5)", met_m_r5, srv_m_r5.global_vqc.cnot_mask, "Round 5"),
        ("Standard Surgery (Round 1)", met_s_r1, srv_s_r1.global_vqc.cnot_mask, "Round 1"),
        ("Standard Surgery (Round 5)", met_s_r5, srv_s_r5.global_vqc.cnot_mask, "Round 5"),
    ]

    records = []
    for name, met, mask, timing in models:
        cut_indices = np.where(np.array(mask) == 0)[0].tolist()
        if len(cut_indices) == 0:
            cut_layer = "None"
        elif all(i < 4 for i in cut_indices):
            cut_layer = "Layer 0"
        elif all(i >= 4 for i in cut_indices):
            cut_layer = "Layer 1"
        else:
            cut_layer = "Mixed"

        records.append({
            "seed": s,
            "model": name,
            "timing": timing,
            "active_cnots": int(np.sum(mask)),
            "cut_layer": cut_layer,
            "cut_edges": str(cut_indices),
            "threshold": round(met.get("threshold", 0.5), 4),
            "accuracy": round(met["accuracy"], 4),
            "recall": round(met["recall"], 4),
            "specificity": round(met["specificity"], 4),
            "roc_auc": round(met["roc_auc"], 4),
            "auprc": round(met.get("auprc", 0.0), 4),
            "sens_at_90_spec": round(met["sens_at_90_spec"], 4),
            "brier_score": round(met.get("brier_score", 0.0), 4),
        })
    return records


def run_protocol_reconciliation():
    print("="*80)
    print("ITEM 1 & 2: PROTOCOL RECONCILIATION & THRESHOLD FIX (10 SEEDS, PARALLEL)")
    print("="*80)

    t0 = time.time()
    nested_records = Parallel(n_jobs=4, verbose=2)(
        delayed(eval_seed_protocol)(s) for s in SEEDS_10
    )
    records = [r for sublist in nested_records for r in sublist]

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(OUT_DIR, "phase2d_protocol_reconciliation_10seeds.csv"), index=False)
    print(f"\nSaved -> {os.path.join(OUT_DIR, 'phase2d_protocol_reconciliation_10seeds.csv')} (Elapsed: {time.time()-t0:.1f} s)")

    print("\n--- SUMMARY TABLE (MEAN +/- 95% CI ACROSS 10 SEEDS) ---")
    summary = []
    for m_name, grp in df.groupby("model", sort=False):
        m_auc, h_auc, _ = t_ci(grp["roc_auc"])
        m_rec, h_rec, _ = t_ci(grp["recall"])
        m_sens, h_sens, _ = t_ci(grp["sens_at_90_spec"])
        m_auprc, h_auprc, _ = t_ci(grp["auprc"])
        m_th, h_th, _ = t_ci(grp["threshold"])
        summary.append({
            "Model": m_name,
            "Active CNOTs": grp["active_cnots"].iloc[0],
            "Threshold": f"{m_th:.4f} +/- {h_th:.4f}",
            "ROC-AUC": f"{m_auc:.4f} +/- {h_auc:.4f}",
            "AUPRC": f"{m_auprc:.4f} +/- {h_auprc:.4f}",
            "Recall": f"{m_rec:.4f} +/- {h_rec:.4f}",
            "Sens@90%Spec": f"{m_sens:.4f} +/- {h_sens:.4f}",
        })
    df_sum = pd.DataFrame(summary)
    print(df_sum.to_string(index=False))

    # Cut analysis per seed
    print("\n--- CUT LAYER & EDGES PER SEED FOR MILD AND STANDARD SURGERY ---")
    sub = df[df["model"].str.contains("Mild|Standard")][["seed", "model", "cut_layer", "cut_edges", "roc_auc", "recall"]]
    print(sub.to_string(index=False))
    return df


# ==============================================================================
# 2. VITALITY SCORE CODE VS PAPER FORMULA (Item 6)
# ==============================================================================
def run_vitality_formula_comparison():
    print("\n" + "="*80)
    print("ITEM 6: VITALITY SCORE FORMULA COMPARISON (CODE vs PAPER)")
    print("="*80)

    rows = []
    for s in SEEDS_10:
        vqc = FederatedVQC(random_state=s)
        w0_mag = float(np.mean(np.abs(vqc.weights[0])))
        w1_mag = float(np.mean(np.abs(vqc.weights[1])))

        # Code formula: S_l = mean(|theta|) * N_cnot * (1 + 0.2*stride)
        s0_code = w0_mag * 4 * (1 + 0.2 * 1) # 4.8
        s1_code = w1_mag * 4 * (1 + 0.2 * 2) # 5.6
        pick_code_init = 0 if s0_code < s1_code else 1

        # Paper formula: S_l = mean(|theta|) * (N_cnot / Q) = mean(|theta|) * (4 / 4) = mean(|theta|) * 1.0
        s0_paper = w0_mag * 1.0
        s1_paper = w1_mag * 1.0
        pick_paper_init = 0 if s0_paper < s1_paper else 1

        rows.append({
            "seed": s,
            "w0_mag_init": round(w0_mag, 4),
            "w1_mag_init": round(w1_mag, 4),
            "code_score_L0": round(s0_code, 4),
            "code_score_L1": round(s1_code, 4),
            "pick_code_init": f"Layer {pick_code_init}",
            "paper_score_L0": round(s0_paper, 4),
            "paper_score_L1": round(s1_paper, 4),
            "pick_paper_init": f"Layer {pick_paper_init}",
        })

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(os.path.join(OUT_DIR, "vitality_formula_comparison.csv"), index=False)
    return df


# ==============================================================================
# 3. DEDICATED EXPERIMENTS FOR CLAIMS TABLE (Item 8)
# ==============================================================================
def run_claims_table_experiments():
    print("\n" + "="*80)
    print("ITEM 8: DEDICATED EXPERIMENTS FOR CLAIMS STATUS")
    print("="*80)

    # 1. L2 Regularizer Ablation: lambda in [0, 1e-4, 1e-2]
    print("\nA. L2 Regularizer Ablation (lambda in {0, 1e-4, 1e-2}) on Baseline across 5 seeds:")
    l2_records = []
    for lam in [0.0, 1e-4, 1e-2]:
        for s in [42, 123, 999, 101, 777]:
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
    print("L2 Regularization Sweep Summary:")
    for lam, grp in df_l2.groupby("lambda"):
        m_auc, h_auc, _ = t_ci(grp["roc_auc"])
        print(f"  lambda = {lam:<6}: Mean AUC = {m_auc:.4f} +/- {h_auc:.4f}")

    # 2. TreeSHAP Surrogate Stability across seeds
    print("\nB. TreeSHAP Surrogate Stability (Kendall tau & Top-2 Overlap) across seeds:")
    top2_lists = []
    feature_rankings = []
    for s in [42, 123, 999, 101, 777]:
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
        feature_rankings.append(ranking)
        top2_lists.append(set(ranking[:2]))

    taus = []
    top2_overlaps = []
    for i in range(len(feature_rankings)):
        for j in range(i + 1, len(feature_rankings)):
            tau, _ = stats.kendalltau(feature_rankings[i], feature_rankings[j])
            taus.append(tau)
            overlap = len(top2_lists[i].intersection(top2_lists[j])) / 2.0
            top2_overlaps.append(overlap)

    m_tau, h_tau, _ = t_ci(taus)
    m_top2, h_top2, _ = t_ci(top2_overlaps)
    print(f"  Pairwise Kendall tau: {m_tau:.4f} +/- {h_tau:.4f}")
    print(f"  Top-2 Feature Overlap: {m_top2:.4f} +/- {h_top2:.4f}")

    # 3. Calibration Ablation (Uncalibrated vs Platt vs Isotonic)
    print("\nC. Calibration Ablation (Uncalibrated vs Platt vs Isotonic):")
    calib_records = []
    for s in [42, 123, 999, 101, 777]:
        X_tr, y_tr, X_val, y_val, X_te, y_te = load_splits(s)
        noisy_parts = get_noisy_partitions(X_tr, y_tr, s)
        srv, met = run_federated_training_loop(
            client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
            rounds=6, local_epochs=50, finetune_epochs=25, random_state=s
        )
        p_val_raw = srv.global_vqc.predict_proba(X_val)[:, 1]
        p_te_raw = srv.global_vqc.predict_proba(X_te)[:, 1]

        brier_raw = brier_score_loss(y_te, p_te_raw)
        
        platt = LogisticRegression(C=1.0)
        platt.fit(p_val_raw.reshape(-1, 1), y_val)
        p_te_platt = platt.predict_proba(p_te_raw.reshape(-1, 1))[:, 1]
        brier_platt = brier_score_loss(y_te, p_te_platt)

        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p_val_raw, y_val)
        p_te_iso = iso.predict(p_te_raw)
        brier_iso = brier_score_loss(y_te, p_te_iso)

        calib_records.append({
            "seed": s,
            "brier_raw": brier_raw,
            "brier_platt": brier_platt,
            "brier_iso": brier_iso
        })

    df_calib = pd.DataFrame(calib_records)
    print("Calibration Comparison Summary:")
    print(f"  Uncalibrated Brier: {df_calib['brier_raw'].mean():.4f} +/- {df_calib['brier_raw'].std():.4f}")
    print(f"  Platt Scaling Brier: {df_calib['brier_platt'].mean():.4f} +/- {df_calib['brier_platt'].std():.4f}")
    print(f"  Isotonic Brier:     {df_calib['brier_iso'].mean():.4f} +/- {df_calib['brier_iso'].std():.4f}")


if __name__ == "__main__":
    t0 = time.time()
    run_protocol_reconciliation()
    run_vitality_formula_comparison()
    run_claims_table_experiments()
    print(f"\nAll Phase 2d Audits Completed in {time.time()-t0:.1f} s")
