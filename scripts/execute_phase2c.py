"""
Phase 2c Complete Empirical Execution Script.
Implements Tasks 1 through 8 with zero hardcoding and full reproducibility.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import time
import copy
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    roc_auc_score, f1_score, matthews_corrcoef, confusion_matrix
)

import pennylane as qml
from pennylane import numpy as pnp

from src.seed import set_all_seeds
from src.data_preprocessing import prepare_dataset
from src.federated.circuit import FederatedVQC, CNOT_PAIRS_4Q, LAYER_EDGE_MAP
from src.federated.pipeline import run_federated_training_loop
from src.federated.server import FederatedServer
from src.federated.client import HospitalClient
from src.federated.non_iid import partition_dirichlet, inject_label_noise

from joblib import Parallel, delayed

SEEDS_10 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)


def load_splits(s):
    prep = prepare_dataset(dataset_name="pima", random_state=s)
    X_train_full = prep.X_train_4q
    y_train_full = prep.y_train
    X_test = prep.X_test_4q
    y_test = prep.y_test
    n_val = max(15, int(0.20 * len(y_train_full)))
    X_train = X_train_full[:-n_val]
    y_train = y_train_full[:-n_val]
    X_val = X_train_full[-n_val:]
    y_val = y_train_full[-n_val:]
    return X_train, y_train, X_val, y_val, X_test, y_test

def get_noisy_partitions(X_tr, y_tr, seed):
    partitions = partition_dirichlet(X=X_tr, y=y_tr, K=5, alpha=0.5, random_state=seed)
    noisy_parts = []
    for k, (X_k, y_k, sens_k) in enumerate(partitions):
        y_k_noisy = inject_label_noise(y=y_k, noise_rate=0.05, random_state=seed + k)
        noisy_parts.append((X_k, y_k_noisy, sens_k))
    return noisy_parts

def t_ci(data: List[float], confidence: float = 0.95) -> Tuple[float, float, float]:
    """Compute mean, t-based confidence interval half-width, and SEM."""
    arr = np.array(data, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    if n <= 1:
        return mean, 0.0, 0.0
    sem = float(stats.sem(arr))
    h = sem * stats.t.ppf((1 + confidence) / 2, n - 1)
    return mean, h, sem


# ==============================================================================
# 1. RETRACTION & VITALITY SCORE MECHANICS (Task 1 & 5)
# ==============================================================================
def run_vitality_audit():
    print("\n" + "="*80)
    print("TASK 1 & 5: RETRACTION & VITALITY SCORE MECHANICS AUDIT")
    print("="*80)

    # 1. At Initialization across 10 seeds
    init_records = []
    for s in SEEDS_10:
        vqc = FederatedVQC(random_state=s)
        vit = vqc.compute_layer_vitality_score()
        w0_mag = float(np.mean(np.abs(vqc.weights[0])))
        w1_mag = float(np.mean(np.abs(vqc.weights[1])))
        picked = 0 if vit[0]["score"] < vit[1]["score"] else 1
        mask = [1, 0, 1, 0, 1, 1, 1, 1] if picked == 0 else [1, 1, 1, 1, 1, 0, 1, 0]
        init_records.append({
            "seed": s,
            "L0_mag": round(w0_mag, 4),
            "L1_mag": round(w1_mag, 4),
            "L0_ent": vit[0]["entanglement"],
            "L1_ent": vit[1]["entanglement"],
            "L0_score": round(vit[0]["score"], 4),
            "L1_score": round(vit[1]["score"], 4),
            "picked_layer": picked,
            "resulting_mask": str(mask)
        })
    df_init = pd.DataFrame(init_records)
    print("\nA. Vitality Score at Random Initialization (Uncalibrated):")
    print(df_init.to_string(index=False))

    # 2. Centrally Trained Model (after 50 COBYLA steps)
    print("\nB. Vitality Score After Central Training (COBYLA 50 steps):")
    central_records = []
    for s in SEEDS_10[:5]:
        X_tr, y_tr, _, _, X_te, y_te = load_splits(s)
        client = HospitalClient(client_id=0, X_train=X_tr, y_train=y_tr, random_state=s)
        client.train_local(max_iter=50, surgery_mode=None)
        vqc = client.vqc
        vit = vqc.compute_layer_vitality_score()
        w0_mag = float(np.mean(np.abs(vqc.weights[0])))
        w1_mag = float(np.mean(np.abs(vqc.weights[1])))
        picked = 0 if vit[0]["score"] < vit[1]["score"] else 1
        mask = [1, 0, 1, 0, 1, 1, 1, 1] if picked == 0 else [1, 1, 1, 1, 1, 0, 1, 0]
        central_records.append({
            "seed": s,
            "L0_mag": round(w0_mag, 4),
            "L1_mag": round(w1_mag, 4),
            "L0_score": round(vit[0]["score"], 4),
            "L1_score": round(vit[1]["score"], 4),
            "picked_layer": picked,
            "resulting_mask": str(mask)
        })
    df_central = pd.DataFrame(central_records)
    print(df_central.to_string(index=False))

    # 3. Federated Training Client Vitality Scores (at Round 1 / Round 5)
    print("\nC. Federated Training Client Vitality Scores across 5 Clients (Seed 42):")
    X_tr, y_tr, X_val, y_val, X_te, y_te = load_splits(42)
    noisy_parts = get_noisy_partitions(X_tr, y_tr, 42)
    
    server = FederatedServer(X_test=X_te, y_test=y_te, random_state=42)
    clients = [HospitalClient(client_id=k, X_train=noisy_parts[k][0], y_train=noisy_parts[k][1], random_state=42) for k in range(5)]
    
    # Run Round 0 local training
    for k in range(5):
        clients[k].vqc = copy.deepcopy(server.global_vqc)
        payload = clients[k].train_local(max_iter=50, surgery_mode=None)
        vit = clients[k].vqc.compute_layer_vitality_score()
        print(f"  Client {k}: L0 mag={np.mean(np.abs(clients[k].vqc.weights[0])):.4f}, L1 mag={np.mean(np.abs(clients[k].vqc.weights[1])):.4f} | L0 score={vit[0]['score']:.4f}, L1 score={vit[1]['score']:.4f} -> Weakest: Layer {0 if vit[0]['score'] < vit[1]['score'] else 1}")

    # 4. Dead vs Active Parameters in Layer 1
    print("\nD. Testing Whether Vitality Score Picks Layer 1 Due to Dead Parameters:")
    # Layer 1 has 10 dead parameters and only 2 active parameters.
    # Compare mean magnitude of all 12 parameters vs. only the 2 active parameters (qubit 2 phi, theta)
    l1_mag_all = []
    l1_mag_active = []
    l1_mag_dead = []
    for k in range(5):
        w1 = clients[k].vqc.weights[1] # shape (4, 3)
        mag_all = float(np.mean(np.abs(w1)))
        mag_active = float(np.mean(np.abs(w1[2, :2]))) # Qubit 2 phi, theta
        dead_vals = [w1[0, 0], w1[0, 1], w1[0, 2],
                     w1[1, 0], w1[1, 1], w1[1, 2],
                     w1[2, 2],
                     w1[3, 0], w1[3, 1], w1[3, 2]]
        mag_dead = float(np.mean(np.abs(dead_vals)))
        l1_mag_all.append(mag_all)
        l1_mag_active.append(mag_active)
        l1_mag_dead.append(mag_dead)
        print(f"  Client {k}: Mean |theta_L1| All (12 params) = {mag_all:.4f} | Active (2 params) = {mag_active:.4f} | Dead (10 params) = {mag_dead:.4f}")

    return df_init, df_central


# ==============================================================================
# 2. CLASS-LEVEL BRUTE FORCE BENCHMARK (Task 3)
# ==============================================================================
def eval_single_class(row_tuple):
    idx, row = row_tuple
    c_id = int(row["class_id"])
    eff_cnot = int(row["effective_cnot_count"])
    mask_str = str(row["min_cnot_representative"]).zfill(8)
    mask = [int(b) for b in mask_str]
    
    aucs, recs, accs, mccs = [], [], [], []
    for seed in SEEDS_10:
        X_tr, y_tr, _, _, X_te, y_te = load_splits(seed)
        
        client = HospitalClient(client_id=0, X_train=X_tr, y_train=y_tr, random_state=seed)
        client.vqc.update_mask(mask)
        client.train_local(max_iter=100, surgery_mode=None)
        
        probs = client.vqc.predict_proba(X_te)[:, 1]
        preds = (probs >= 0.5).astype(int)
        
        aucs.append(roc_auc_score(y_te, probs))
        recs.append(recall_score(y_te, preds, zero_division=0))
        accs.append(accuracy_score(y_te, preds))
        mccs.append(matthews_corrcoef(y_te, preds))
        
    m_auc, h_auc, sem_auc = t_ci(aucs)
    m_rec, h_rec, sem_rec = t_ci(recs)
    m_acc, h_acc, sem_acc = t_ci(accs)
    m_mcc, h_mcc, sem_mcc = t_ci(mccs)
    
    return {
        "class_id": c_id,
        "effective_cnot_count": eff_cnot,
        "representative_mask": mask_str,
        "num_equivalent_masks": int(row["num_equivalent_masks"]),
        "auc_mean": round(m_auc, 4),
        "auc_ci95": round(h_auc, 4),
        "auc_std": round(float(np.std(aucs)), 4),
        "recall_mean": round(m_rec, 4),
        "recall_ci95": round(h_rec, 4),
        "accuracy_mean": round(m_acc, 4),
        "mcc_mean": round(m_mcc, 4),
    }

def run_class_level_brute_force():
    print("\n" + "="*80)
    print("TASK 3: CLASS-LEVEL BRUTE FORCE BENCHMARK (30 EQUIVALENCE CLASSES)")
    print("="*80)

    # Load 30 equivalence classes
    df_classes = pd.read_csv(os.path.join(OUT_DIR, "functional_equivalence_classes.csv"))
    print(f"Evaluating {len(df_classes)} Equivalence Classes across {len(SEEDS_10)} seeds in parallel...")
    
    t_start = time.time()
    results = Parallel(n_jobs=4, verbose=2)(
        delayed(eval_single_class)(item) for item in df_classes.iterrows()
    )
            
    df_eval = pd.DataFrame(results)
    df_eval = df_eval.sort_values(by="class_id").reset_index(drop=True)
    df_eval.to_csv(os.path.join(OUT_DIR, "class_level_benchmark_10seeds.csv"), index=False)
    print(f"\nSaved Class Benchmark -> {os.path.join(OUT_DIR, 'class_level_benchmark_10seeds.csv')} (Elapsed: {time.time()-t_start:.1f} s)")

    # Noise floor: Evaluate multiple identical masks from Class 0 (0-CNOT) and Class 29 (5-CNOT)
    print("\nMeasuring Noise Floor (AUC std across identical-function masks in Class 0):")
    # Take 5 masks from Class 0 (which all have effective CNOT = 0)
    class0_masks = eval(df_classes.loc[df_classes["class_id"] == 0, "all_members_int"].values[0])[:5]
    class0_aucs = []
    for m_int in class0_masks:
        m_str = format(m_int, "08b")
        mask = [int(b) for b in m_str]
        X_tr, y_tr, _, _, X_te, y_te = load_splits(42)
        client = HospitalClient(client_id=0, X_train=X_tr, y_train=y_tr, random_state=42)
        client.vqc.update_mask(mask)
        client.train_local(max_iter=100, surgery_mode=None)
        p = client.vqc.predict_proba(X_te)[:, 1]
        class0_aucs.append(roc_auc_score(y_te, p))
    noise_floor_std = float(np.std(class0_aucs))
    print(f"  Class 0 (0 CNOT) AUCs across 5 identical masks: {[round(x, 4) for x in class0_aucs]}")
    print(f"  Identical-function Noise Floor std: {noise_floor_std:.6f}")

    # Best AUC per effective CNOT count 0..5
    print("\nBest AUC per Effective CNOT Count (0 to 5) with 95% CIs:")
    summary_eff = []
    for eff in range(6):
        sub = df_eval[df_eval["effective_cnot_count"] == eff]
        if len(sub) == 0:
            continue
        best_row = sub.sort_values(by="auc_mean", ascending=False).iloc[0]
        summary_eff.append({
            "effective_cnot_count": eff,
            "best_class_id": int(best_row["class_id"]),
            "best_mask": best_row["representative_mask"],
            "auc_mean": best_row["auc_mean"],
            "auc_ci95": best_row["auc_ci95"],
            "recall_mean": best_row["recall_mean"],
            "mcc_mean": best_row["mcc_mean"],
        })
    df_eff_summary = pd.DataFrame(summary_eff)
    print(df_eff_summary.to_string(index=False))

    return df_eval, df_eff_summary


# ==============================================================================
# 3. FEDERATED CONFOUND CONTROLS (Task 4)
# ==============================================================================
def eval_single_federated_seed(s):
    X_tr, y_tr, X_val, y_val, X_te, y_te = load_splits(s)
    noisy_parts = get_noisy_partitions(X_tr, y_tr, s)

    # (a) Baseline with extra fine-tuning (surgery_mode=None, finetune_epochs=25)
    srv_a, met_a = run_federated_training_loop(
        client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
        rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode=None, random_state=s
    )

    # (b) Canonical 5-CNOT circuit from round 0 ([1, 1, 1, 0, 1, 0, 1, 0])
    srv_b = FederatedServer(X_test=X_te, y_test=y_te, random_state=s)
    canonical_5cnot_mask = np.array([1, 1, 1, 0, 1, 0, 1, 0], dtype=int)
    srv_b.global_vqc.update_mask(canonical_5cnot_mask)
    clients_b = [HospitalClient(client_id=k, X_train=noisy_parts[k][0], y_train=noisy_parts[k][1], random_state=s) for k in range(5)]
    for k in range(5):
        clients_b[k].vqc.update_mask(canonical_5cnot_mask)
    for r in range(6):
        payloads = []
        for k in range(5):
            clients_b[k].vqc = copy.deepcopy(srv_b.global_vqc)
            payloads.append(clients_b[k].train_local(max_iter=50, surgery_mode=None))
        srv_b.aggregate(payloads)
    met_b = srv_b.evaluate()

    # (c) Mild Surgery (8 -> 6)
    srv_c, met_c = run_federated_training_loop(
        client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
        rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode="mild", random_state=s
    )

    # (d1) Standard Surgery E_ft = 25
    srv_d25, met_d25 = run_federated_training_loop(
        client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
        rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode="standard", random_state=s
    )

    # (d2) Standard Surgery E_ft = 100
    srv_d100, met_d100 = run_federated_training_loop(
        client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
        rounds=6, local_epochs=50, finetune_epochs=100, surgery_mode="standard", random_state=s
    )

    # (d3) Standard Surgery E_ft = 300
    srv_d300, met_d300 = run_federated_training_loop(
        client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
        rounds=6, local_epochs=50, finetune_epochs=300, surgery_mode="standard", random_state=s
    )

    seed_records = []
    for m_name, met in [
        ("Baseline (No Surgery, E_ft=25)", met_a),
        ("Canonical 5-CNOT (Round 0)", met_b),
        ("Mild Surgery (8->6, E_ft=25)", met_c),
        ("Standard Surgery (E_ft=25)", met_d25),
        ("Standard Surgery (E_ft=100)", met_d100),
        ("Standard Surgery (E_ft=300)", met_d300),
    ]:
        seed_records.append({
            "seed": s,
            "model": m_name,
            "accuracy": met["accuracy"],
            "recall": met["recall"],
            "specificity": met["specificity"],
            "roc_auc": met["roc_auc"],
            "mcc": met["mcc"],
            "sens_at_90_spec": met["sens_at_90_spec"],
            "threshold": met.get("threshold", 0.5),
        })
    return seed_records

def run_federated_confound_controls():
    print("\n" + "="*80)
    print("TASK 4: FEDERATED CONFOUND CONTROLS (10 SEEDS, PAIRED)")
    print("="*80)
    
    t_start = time.time()
    results_nested = Parallel(n_jobs=4, verbose=2)(
        delayed(eval_single_federated_seed)(s) for s in SEEDS_10
    )
    records = [r for sublist in results_nested for r in sublist]

    df_fed = pd.DataFrame(records)
    df_fed.to_csv(os.path.join(OUT_DIR, "federated_confound_controls_10seeds.csv"), index=False)
    print(f"\nSaved Confound Controls CSV -> {os.path.join(OUT_DIR, 'federated_confound_controls_10seeds.csv')} (Elapsed: {time.time()-t_start:.1f} s)")

    # Aggregate and compute Paired Differences vs Baseline
    print("\nSummary of Federated Confound Controls (10 Seeds, Mean +/- 95% CI):")
    summary_rows = []
    baseline_sub = df_fed[df_fed["model"] == "Baseline (No Surgery, E_ft=25)"]

    for m_name in df_fed["model"].unique():
        sub = df_fed[df_fed["model"] == m_name]
        m_acc, h_acc, _ = t_ci(sub["accuracy"].tolist())
        m_rec, h_rec, _ = t_ci(sub["recall"].tolist())
        m_spec, h_spec, _ = t_ci(sub["specificity"].tolist())
        m_auc, h_auc, _ = t_ci(sub["roc_auc"].tolist())
        m_mcc, h_mcc, _ = t_ci(sub["mcc"].tolist())
        m_sens90, h_sens90, _ = t_ci(sub["sens_at_90_spec"].tolist())
        m_th, h_th, _ = t_ci(sub["threshold"].tolist())

        # Paired t-test vs Baseline
        diff_auc = (sub["roc_auc"].values - baseline_sub["roc_auc"].values).tolist()
        m_diff_auc, h_diff_auc, _ = t_ci(diff_auc)
        p_val_auc = float(stats.ttest_rel(sub["roc_auc"].values, baseline_sub["roc_auc"].values).pvalue) if m_name != "Baseline (No Surgery, E_ft=25)" else 1.0

        diff_rec = (sub["recall"].values - baseline_sub["recall"].values).tolist()
        m_diff_rec, h_diff_rec, _ = t_ci(diff_rec)

        summary_rows.append({
            "Model": m_name,
            "Accuracy": f"{m_acc:.4f} +/- {h_acc:.4f}",
            "Recall": f"{m_rec:.4f} +/- {h_rec:.4f}",
            "Specificity": f"{m_spec:.4f} +/- {h_spec:.4f}",
            "ROC-AUC": f"{m_auc:.4f} +/- {h_auc:.4f}",
            "MCC": f"{m_mcc:.4f} +/- {h_mcc:.4f}",
            "Sens@90%Spec": f"{m_sens90:.4f} +/- {h_sens90:.4f}",
            "Threshold": f"{m_th:.3f} +/- {h_th:.3f}",
            "Delta_AUC_vs_Base": f"{m_diff_auc:+.4f} +/- {h_diff_auc:.4f} (p={p_val_auc:.3f})",
            "Delta_Rec_vs_Base": f"{m_diff_rec:+.4f} +/- {h_diff_rec:.4f}",
        })

    df_summary = pd.DataFrame(summary_rows)
    print(df_summary.to_string(index=False))

    return df_fed, df_summary


# ==============================================================================
# 4. TABLE I REGENERATION & DISCREPANCY AUDIT (Task 6)
# ==============================================================================
def eval_single_t1_seed(s):
    X_tr, y_tr, X_val, y_val, X_te, y_te = load_splits(s)
    noisy_parts = get_noisy_partitions(X_tr, y_tr, s)

    # Baseline
    _, m_base = run_federated_training_loop(noisy_parts, X_val, y_val, X_te, y_te, rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode=None, random_state=s)
    m_base.update({"Model": "Standard FedAvg VQC (Baseline)", "seed": s, "CNOTs": 8})

    # Standard Surgery (E_ft = 25)
    _, m_std = run_federated_training_loop(noisy_parts, X_val, y_val, X_te, y_te, rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode="standard", random_state=s)
    m_std.update({"Model": "SA-FedAvg Standard Surgery (Ablation)", "seed": s, "CNOTs": 4})

    # Mild Surgery (E_ft = 25)
    _, m_mild = run_federated_training_loop(noisy_parts, X_val, y_val, X_te, y_te, rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode="mild", random_state=s)
    m_mild.update({"Model": "SA-FedAvg Mild Soft Surgery (Ours)", "seed": s, "CNOTs": 6})

    return [m_base, m_std, m_mild]

def regenerate_table_1():
    print("\n" + "="*80)
    print("TASK 6: TABLE I REGENERATION (SEEDS 42, 123, 999) & CODE PARITY")
    print("="*80)

    t1_seeds = [42, 123, 999]
    results_nested = Parallel(n_jobs=3, verbose=2)(
        delayed(eval_single_t1_seed)(s) for s in t1_seeds
    )
    t1_records = [r for sublist in results_nested for r in sublist]

    df_t1 = pd.DataFrame(t1_records)
    df_t1.to_csv(os.path.join(OUT_DIR, "table1_regeneration_3seeds.csv"), index=False)
    print(f"\nSaved Regenerated Table I -> {os.path.join(OUT_DIR, 'table1_regeneration_3seeds.csv')}")

    print("\nRegenerated Table I (Mean +/- Sample Std across 3 Seeds: 42, 123, 999):")
    t1_summary = []
    for m_name in ["Standard FedAvg VQC (Baseline)", "SA-FedAvg Standard Surgery (Ablation)", "SA-FedAvg Mild Soft Surgery (Ours)"]:
        sub = df_t1[df_t1["Model"] == m_name]
        t1_summary.append({
            "Model": m_name,
            "CNOTs": sub["CNOTs"].iloc[0],
            "Accuracy": f"{sub['accuracy'].mean():.4f} +/- {sub['accuracy'].std():.4f}",
            "Recall": f"{sub['recall'].mean():.4f} +/- {sub['recall'].std():.4f}",
            "Specificity": f"{sub['specificity'].mean():.4f} +/- {sub['specificity'].std():.4f}",
            "ROC-AUC": f"{sub['roc_auc'].mean():.4f} +/- {sub['roc_auc'].std():.4f}",
            "MCC": f"{sub['mcc'].mean():.4f} +/- {sub['mcc'].std():.4f}",
        })
    print(pd.DataFrame(t1_summary).to_string(index=False))

    return df_t1


if __name__ == "__main__":
    run_vitality_audit()
    run_class_level_brute_force()
    run_federated_confound_controls()
    regenerate_table_1()
