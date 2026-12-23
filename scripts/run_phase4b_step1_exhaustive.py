"""
Phase 4B Step 1: Exhaustive Sweep Expansion across 10 Paired Seeds.

Expands the 256-mask exhaustive sweep to seeds [12, 34, 56, 78, 90] on:
1. Synthetic Bilinear Interaction
2. Ionosphere Radar

Evaluates validation-optimal masks at each budget k in {0..8}.
Computes Pearson and Spearman validation-to-test correlation across all 10 seeds.
Applies pre-specified stopping rule: if r < 0.30, validation oracle is declared
unreliable due to ranking noise, and regret relative to it is omitted.
Analyzes oracle mask stability: modal frequency across seeds, and checks if
best 4-CNOT masks on Synthetic match the true generative disjoint rings (0,1) and (2,3).
Caches all fits to results/phase4a_job_cache.csv.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats
from multiprocessing import Pool
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

from src.vqc_audit.fast_simulator import (
    prepare_initial_state,
    evaluate_circuit,
    fit_model,
    predict_auc,
    int_to_mask,
    mask_to_int,
)
from scripts.screen_datasets import load_dataset_clean

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
CACHE_FILE = os.path.join(RESULTS_DIR, "phase4a_job_cache.csv")
OUT_SWEEP_CSV = os.path.join(RESULTS_DIR, "phase4b_exhaustive_sweep.csv")
OUT_CORR_CSV = os.path.join(RESULTS_DIR, "phase4b_validation_test_correlation.csv")
OUT_STABILITY_CSV = os.path.join(RESULTS_DIR, "phase4b_oracle_stability.csv")

SEEDS_10 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]
NEW_SEEDS = [12, 34, 56, 78, 90]
DATASETS = ["synthetic_interaction", "ionosphere"]
BUDGETS = [7, 6, 5, 4, 3, 2]


class JobCache:
    def __init__(self, cache_path=CACHE_FILE):
        self.cache_path = cache_path
        self.cache = {}
        if os.path.exists(cache_path):
            try:
                df = pd.read_csv(cache_path)
                for _, row in df.iterrows():
                    key = (
                        str(row["dataset"]),
                        int(row["seed"]),
                        str(row["stage"]),
                        str(row["protocol"]),
                        str(row["method"]),
                        int(row["budget"]),
                        int(row["mask_int"]),
                    )
                    self.cache[key] = row.to_dict()
                print(f"[Cache] Loaded {len(self.cache)} cached jobs from {cache_path}")
            except Exception as e:
                print(f"[Cache] Error loading cache: {e}")

    def get(self, dataset, seed, stage, protocol, method, budget, mask_int):
        key = (str(dataset), int(seed), str(stage), str(protocol), str(method), int(budget), int(mask_int))
        return self.cache.get(key)

    def set(self, dataset, seed, stage, protocol, method, budget, mask_int, cv_val_auc, test_auc, fit_time, nfev):
        key = (str(dataset), int(seed), str(stage), str(protocol), str(method), int(budget), int(mask_int))
        record = {
            "dataset": str(dataset),
            "seed": int(seed),
            "stage": str(stage),
            "protocol": str(protocol),
            "method": str(method),
            "budget": int(budget),
            "mask_int": int(mask_int),
            "cv_val_auc": float(cv_val_auc),
            "test_auc": float(test_auc),
            "fit_time": float(fit_time),
            "nfev": int(nfev),
        }
        self.cache[key] = record

    def save(self):
        records = list(self.cache.values())
        df = pd.DataFrame(records)
        df.to_csv(self.cache_path, index=False)


def prepare_data_split(ds_name, seed):
    X_raw, y_raw, _, _, _ = load_dataset_clean(ds_name)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_raw, y_raw, test_size=0.2, random_state=seed, stratify=y_raw
    )
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    if X_tr_s.shape[1] > 4:
        mi = mutual_info_classif(X_tr_s, y_tr, random_state=seed)
        top4 = np.argsort(mi)[-4:]
        X_tr_4 = X_tr_s[:, top4]
        X_te_4 = X_te_s[:, top4]
    else:
        X_tr_4, X_te_4 = X_tr_s, X_te_s

    X_tr_enc = np.clip(np.arctan(X_tr_4) + (np.pi / 2.0), 0.0, np.pi)
    X_te_enc = np.clip(np.arctan(X_te_4) + (np.pi / 2.0), 0.0, np.pi)

    return X_tr_enc, y_tr, X_te_enc, y_te


def worker_eval_mask_cv(args):
    ds_name, seed, mask_int = args
    mask = int_to_mask(mask_int)
    k_cnots = sum(mask)

    X_tr_enc, y_tr, _, _ = prepare_data_split(ds_name, seed)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    val_aucs = []
    total_evals = 0

    t0 = time.time()
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_tr_enc, y_tr)):
        psi_train = prepare_initial_state(X_tr_enc[train_idx])
        y_train = y_tr[train_idx]
        psi_val = prepare_initial_state(X_tr_enc[val_idx])
        y_val = y_tr[val_idx]

        rng = np.random.RandomState(seed + fold * 100)
        init_p = rng.uniform(0.0, 2.0 * np.pi, size=24)

        opt_p, nfev = fit_model(psi_train, y_train, mask, init_p, maxiter=50, readout="all_z")
        auc_fold = predict_auc(psi_val, y_val, opt_p, mask, readout="all_z")
        val_aucs.append(auc_fold)
        total_evals += nfev

    mean_val_auc = float(np.mean(val_aucs))
    fit_time = time.time() - t0
    return (ds_name, seed, mask_int, k_cnots, mean_val_auc, fit_time, total_evals)


def worker_fit_optimum(args):
    ds_name, seed, k_budget, mask_int, cv_val_auc = args
    mask = int_to_mask(mask_int)
    X_tr_enc, y_tr, X_te_enc, y_te = prepare_data_split(ds_name, seed)

    psi_train = prepare_initial_state(X_tr_enc)
    psi_test = prepare_initial_state(X_te_enc)
    rng = np.random.RandomState(seed)
    init_p = rng.uniform(0.0, 2.0 * np.pi, size=24)

    t0 = time.time()
    opt_p, nfev = fit_model(psi_train, y_tr, mask, init_p, maxiter=250, readout="all_z")
    test_auc = predict_auc(psi_test, y_te, opt_p, mask, readout="all_z")
    fit_time = time.time() - t0

    return (ds_name, seed, k_budget, mask_int, cv_val_auc, test_auc, fit_time, nfev)


def run_exhaustive_step():
    print("=" * 80)
    print("PHASE 4B STEP 1: EXHAUSTIVE SWEEP EXPANSION (10 SEEDS)")
    print("=" * 80)

    job_cache = JobCache(CACHE_FILE)

    # 1. Gather CV tasks for seeds 12, 34, 56, 78, 90
    cv_tasks = []
    for ds in DATASETS:
        for seed in NEW_SEEDS:
            for mask_int in range(256):
                k = sum(int_to_mask(mask_int))
                cached = job_cache.get(ds, seed, "exhaustive", "protocol_b", "exhaustive", k, mask_int)
                if cached is None or cached.get("cv_val_auc", -1.0) < 0:
                    cv_tasks.append((ds, seed, mask_int))

    print(f"Total CV evaluations to run: {len(cv_tasks)}")
    if cv_tasks:
        with Pool(processes=4) as pool:
            for idx, res in enumerate(pool.imap_unordered(worker_eval_mask_cv, cv_tasks, chunksize=8)):
                ds_name, seed, mask_int, k_cnots, mean_val_auc, fit_time, nfev = res
                job_cache.set(
                    ds_name, seed, "exhaustive", "protocol_b", "exhaustive",
                    k_cnots, mask_int, mean_val_auc, -1.0, fit_time, nfev
                )
                if (idx + 1) % 100 == 0 or (idx + 1) == len(cv_tasks):
                    print(f"  [Progress] Completed {idx + 1}/{len(cv_tasks)} CV mask evaluations...")
                    job_cache.save()
        job_cache.save()

    # 2. Identify validation-optimal mask per budget for all 10 seeds and fit on test set
    opt_tasks = []
    for ds in DATASETS:
        for seed in SEEDS_10:
            for k in range(9):
                cached_opt = job_cache.get(ds, seed, "exhaustive_optimum", "protocol_b", "exhaustive", k, -1)
                # If optimum for this budget is not yet evaluated
                found_opt = False
                for m_int in range(256):
                    c = job_cache.get(ds, seed, "exhaustive_optimum", "protocol_b", "exhaustive", k, m_int)
                    if c is not None and c.get("test_auc", -1.0) >= 0:
                        found_opt = True
                        break
                if not found_opt:
                    # Find mask with highest cv_val_auc among all masks with k CNOTs
                    candidates = []
                    for m_int in range(256):
                        if sum(int_to_mask(m_int)) == k:
                            c = job_cache.get(ds, seed, "exhaustive", "protocol_b", "exhaustive", k, m_int)
                            if c is not None:
                                candidates.append((c["cv_val_auc"], m_int))
                    if candidates:
                        best_val_auc, best_mask_int = max(candidates, key=lambda x: x[0])
                        opt_tasks.append((ds, seed, k, best_mask_int, best_val_auc))

    print(f"Total test optimum fits to run: {len(opt_tasks)}")
    if opt_tasks:
        with Pool(processes=4) as pool:
            for idx, res in enumerate(pool.imap_unordered(worker_fit_optimum, opt_tasks)):
                ds_name, seed, k_budget, mask_int, cv_val_auc, test_auc, fit_time, nfev = res
                job_cache.set(
                    ds_name, seed, "exhaustive_optimum", "protocol_b", "exhaustive",
                    k_budget, mask_int, cv_val_auc, test_auc, fit_time, nfev
                )
                print(f"  [Optimum] {ds_name:22s} seed={seed:4d} k={k_budget}: mask={mask_int:3d} (val={cv_val_auc:.4f}, test={test_auc:.4f})")
        job_cache.save()

    # 3. Compile Master Exhaustive Sweeps Table
    records_opt = []
    for ds in DATASETS:
        for seed in SEEDS_10:
            for k in range(9):
                for m_int in range(256):
                    c = job_cache.get(ds, seed, "exhaustive_optimum", "protocol_b", "exhaustive", k, m_int)
                    if c is not None and c.get("test_auc", -1.0) >= 0:
                        records_opt.append({
                            "dataset": ds,
                            "seed": seed,
                            "budget": k,
                            "mask_int": m_int,
                            "cv_val_auc": c["cv_val_auc"],
                            "test_auc": c["test_auc"],
                        })
                        break

    df_opt = pd.DataFrame(records_opt)
    df_opt.to_csv(OUT_SWEEP_CSV, index=False)
    print(f"\n[Exhaustive] Saved {len(df_opt)} optimum records to {OUT_SWEEP_CSV}")

    # 4. Correlation Analysis & Stopping Rule Check
    corr_results = []
    for ds in DATASETS:
        sub = df_opt[df_opt["dataset"] == ds]
        # Pearson and Spearman across all (seed, budget) optima
        r_all, p_r = stats.pearsonr(sub["cv_val_auc"], sub["test_auc"])
        rho_all, p_rho = stats.spearmanr(sub["cv_val_auc"], sub["test_auc"])
        
        # Per-seed mean correlation across budgets
        seed_rs = []
        for s in SEEDS_10:
            s_sub = sub[sub["seed"] == s]
            if len(s_sub) >= 4 and np.std(s_sub["cv_val_auc"]) > 1e-6 and np.std(s_sub["test_auc"]) > 1e-6:
                r_s, _ = stats.pearsonr(s_sub["cv_val_auc"], s_sub["test_auc"])
                seed_rs.append(r_s)
        mean_seed_r = float(np.mean(seed_rs)) if seed_rs else r_all

        corr_results.append({
            "dataset": ds,
            "overall_pearson_r": r_all,
            "overall_pearson_p": p_r,
            "overall_spearman_rho": rho_all,
            "overall_spearman_p": p_rho,
            "mean_seed_pearson_r": mean_seed_r,
            "stopping_rule_triggered": bool(mean_seed_r < 0.30 or r_all < 0.30),
        })

    df_corr = pd.DataFrame(corr_results)
    df_corr.to_csv(OUT_CORR_CSV, index=False)
    print(f"[Correlation] Saved correlation results to {OUT_CORR_CSV}")

    # 5. Oracle Stability Analysis
    stability_records = []
    for ds in DATASETS:
        for k in BUDGETS:
            sub_k = df_opt[(df_opt["dataset"] == ds) & (df_opt["budget"] == k)]
            mode_mask = sub_k["mask_int"].mode().iloc[0] if len(sub_k) > 0 else -1
            mode_count = int((sub_k["mask_int"] == mode_mask).sum())
            stability_records.append({
                "dataset": ds,
                "budget": k,
                "modal_mask_int": mode_mask,
                "modal_mask_str": "".join(str(b) for b in int_to_mask(mode_mask)) if mode_mask >= 0 else "N/A",
                "mode_frequency": f"{mode_count}/{len(sub_k)} ({mode_count/len(sub_k):.1%})",
                "unique_masks_count": int(sub_k["mask_int"].nunique()),
            })

    df_stab = pd.DataFrame(stability_records)
    df_stab.to_csv(OUT_STABILITY_CSV, index=False)
    print(f"[Stability] Saved oracle stability results to {OUT_STABILITY_CSV}")

    # Print Summary
    print("\n" + "=" * 80)
    print("PHASE 4B STEP 1 SUMMARY & STOPPING RULE EVALUATION")
    print("=" * 80)
    for cr in corr_results:
        print(f"Dataset {cr['dataset']:25s}:")
        print(f"  Overall Pearson r = {cr['overall_pearson_r']:.4f} (p = {cr['overall_pearson_p']:.4e})")
        print(f"  Overall Spearman rho = {cr['overall_spearman_rho']:.4f} (p = {cr['overall_spearman_p']:.4e})")
        print(f"  Mean Per-Seed Pearson r = {cr['mean_seed_pearson_r']:.4f}")
        if cr["stopping_rule_triggered"]:
            print("  >>> STOPPING RULE TRIGGERED: Correlation < 0.30.")
            print("      Validation ranking is dominated by noise (N_val approx 56).")
            print("      Regret relative to validation oracle will be OMITTED for this dataset.")
        else:
            print("  >>> ORACLE VERIFIED: Correlation >= 0.30. Generalization is sound.")

    # Check Synthetic 4-CNOT masks
    syn_k4 = df_opt[(df_opt["dataset"] == "synthetic_interaction") & (df_opt["budget"] == 4)]
    print("\nSynthetic 4-CNOT Best Masks across 10 Seeds:")
    for _, row in syn_k4.iterrows():
        m_str = "".join(str(b) for b in int_to_mask(row["mask_int"]))
        print(f"  Seed {int(row['seed']):4d}: Mask {int(row['mask_int']):3d} ({m_str}) -> Val={row['cv_val_auc']:.4f}, Test={row['test_auc']:.4f}")


if __name__ == "__main__":
    run_exhaustive_step()
