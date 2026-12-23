"""
Phase 4A: Pruning Study Protocol and Pre-Specification Execution.
Centralized, Reduced Scope (Stops after Phase 4A).

Key Methodological Guarantees:
1. Zero test-set leakage:
   - 80% train pool, 20% held-out test split (stratified).
   - 5-fold CV on 80% train pool to select masks (train size = 64% total data, val size = 16%).
   - Selected masks evaluated on 20% held-out test split.
   - For Phoneme: N_train=500, N_val=150, N_test=1081. Note: Exhaustive regret not available for Phoneme.
2. Dual protocols evaluated across budgets k in {7, 6, 5, 4, 3, 2}:
   - Protocol A (Fine-tune from pruned full ring, 250 COBYLA evals).
   - Protocol B (Train from scratch, 250 COBYLA evals).
3. Matched linear chain baselines (6 budgets, 10 seeds, 3 datasets).
4. Regret analysis:
   - Paired seed-wise differences: Delta_s = AUC_s(M^*_k) - AUC_s(M_k^method).
   - Bootstrap 95% CIs (B=2,000).
   - TOST non-inferiority (+/- 0.02).
   - Wilcoxon signed-rank test with Holm step-down correction.
5. Per-job caching via results/phase4a_job_cache.csv.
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
    compute_logo_scores,
    compute_fisher_scores,
    compute_vitality_scores,
    int_to_mask,
    mask_to_int,
    L0_CNOT_PAIRS,
)
from scripts.screen_datasets import load_dataset_clean

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

CACHE_FILE = os.path.join(RESULTS_DIR, "phase4a_job_cache.csv")
EXHAUSTIVE_CSV = os.path.join(RESULTS_DIR, "phase4a_exhaustive_sweep.csv")
PRUNING_CSV = os.path.join(RESULTS_DIR, "phase4a_pruning_suite.csv")
LINEAR_CSV = os.path.join(RESULTS_DIR, "phase4a_linear_baselines.csv")
REGRET_CSV = os.path.join(RESULTS_DIR, "phase4a_regret_analysis.csv")
SUMMARY_CSV = os.path.join(RESULTS_DIR, "phase4a_summary_tables.csv")

SEEDS_5 = [42, 123, 999, 101, 777]
SEEDS_10 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]
BUDGETS = [7, 6, 5, 4, 3, 2]


# ---------------------------------------------------------------------------
# Job Cache Management
# ---------------------------------------------------------------------------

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
                print(f"[Cache] Warning: could not load cache: {e}")

    def get(self, dataset, seed, stage, protocol, method, budget, mask_int):
        key = (str(dataset), int(seed), str(stage), str(protocol), str(method), int(budget), int(mask_int))
        return self.cache.get(key, None)

    def put(self, record):
        key = (
            str(record["dataset"]),
            int(record["seed"]),
            str(record["stage"]),
            str(record["protocol"]),
            str(record["method"]),
            int(record["budget"]),
            int(record["mask_int"]),
        )
        self.cache[key] = record
        df_row = pd.DataFrame([record])
        if not os.path.exists(self.cache_path):
            df_row.to_csv(self.cache_path, index=False)
        else:
            df_row.to_csv(self.cache_path, mode="a", header=False, index=False)


# ---------------------------------------------------------------------------
# Data Splitting with Strict Zero Leakage
# ---------------------------------------------------------------------------

def prepare_data_split(ds_name, seed):
    X_raw, y_raw, _, _, _ = load_dataset_clean(ds_name)
    
    if ds_name == "phoneme":
        X_tr_full, X_test, y_tr_full, y_test = train_test_split(
            X_raw, y_raw, test_size=0.20, random_state=seed, stratify=y_raw
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_tr_full, y_tr_full, test_size=0.25, random_state=seed, stratify=y_tr_full
        )
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)
        X_te_s = scaler.transform(X_test)
        
        # Subsample train to 500
        if len(X_tr_s) > 500:
            rng = np.random.RandomState(seed)
            idx0 = np.where(y_train == 0)[0]
            idx1 = np.where(y_train == 1)[0]
            n1 = int(500 * np.mean(y_train))
            n0 = 500 - n1
            s0 = rng.choice(idx0, n0, replace=False)
            s1 = rng.choice(idx1, n1, replace=False)
            sub = np.concatenate([s0, s1])
            rng.shuffle(sub)
            X_tr_s = X_tr_s[sub]
            y_train = y_train[sub]
            
        # Subsample val to 150
        if len(X_val_s) > 150:
            rng = np.random.RandomState(seed)
            idx0 = np.where(y_val == 0)[0]
            idx1 = np.where(y_val == 1)[0]
            n1 = int(150 * np.mean(y_val))
            n0 = 150 - n1
            s0 = rng.choice(idx0, n0, replace=False)
            s1 = rng.choice(idx1, n1, replace=False)
            sub = np.concatenate([s0, s1])
            rng.shuffle(sub)
            X_val_s = X_val_s[sub]
            y_val = y_val[sub]
            
        mi = mutual_info_classif(X_tr_s, y_train, random_state=seed)
        top4 = np.argsort(mi)[-4:]
        X_tr_4 = X_tr_s[:, top4]
        X_val_4 = X_val_s[:, top4]
        X_te_4 = X_te_s[:, top4]
        
        enc_tr = np.clip(np.arctan(X_tr_4) + np.pi / 2, 0, np.pi)
        enc_val = np.clip(np.arctan(X_val_4) + np.pi / 2, 0, np.pi)
        enc_test = np.clip(np.arctan(X_te_4) + np.pi / 2, 0, np.pi)
        
        return {
            "dataset": ds_name,
            "seed": seed,
            "is_cv": False,
            "psi_train": prepare_initial_state(enc_tr),
            "y_train": y_train,
            "psi_val": prepare_initial_state(enc_val),
            "y_val": y_val,
            "psi_test": prepare_initial_state(enc_test),
            "y_test": y_test,
        }
    else:
        # Ionosphere / Synthetic: 80% pool, 20% test
        X_pool, X_test, y_pool, y_test = train_test_split(
            X_raw, y_raw, test_size=0.20, random_state=seed, stratify=y_raw
        )
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        cv_folds = []
        for tr_idx, val_idx in skf.split(X_pool, y_pool):
            s = StandardScaler()
            X_f_tr = s.fit_transform(X_pool[tr_idx])
            X_f_val = s.transform(X_pool[val_idx])
            
            if X_f_tr.shape[1] > 4:
                mi = mutual_info_classif(X_f_tr, y_pool[tr_idx], random_state=seed)
                top4 = np.argsort(mi)[-4:]
                X_f_tr = X_f_tr[:, top4]
                X_f_val = X_f_val[:, top4]
                
            enc_tr = np.clip(np.arctan(X_f_tr) + np.pi / 2, 0, np.pi)
            enc_val = np.clip(np.arctan(X_f_val) + np.pi / 2, 0, np.pi)
            
            cv_folds.append({
                "psi_tr": prepare_initial_state(enc_tr),
                "y_tr": y_pool[tr_idx],
                "psi_val": prepare_initial_state(enc_val),
                "y_val": y_pool[val_idx],
            })
            
        s_full = StandardScaler()
        X_pool_s = s_full.fit_transform(X_pool)
        X_test_s = s_full.transform(X_test)
        if X_pool_s.shape[1] > 4:
            mi = mutual_info_classif(X_pool_s, y_pool, random_state=seed)
            top4 = np.argsort(mi)[-4:]
            X_pool_s = X_pool_s[:, top4]
            X_test_s = X_test_s[:, top4]
            
        enc_pool = np.clip(np.arctan(X_pool_s) + np.pi / 2, 0, np.pi)
        enc_test = np.clip(np.arctan(X_test_s) + np.pi / 2, 0, np.pi)
        
        return {
            "dataset": ds_name,
            "seed": seed,
            "is_cv": True,
            "cv_folds": cv_folds,
            "psi_pool": prepare_initial_state(enc_pool),
            "y_pool": y_pool,
            "psi_test": prepare_initial_state(enc_test),
            "y_test": y_test,
        }


# ---------------------------------------------------------------------------
# Multiprocessing Worker for Stage 1 Exhaustive Mask Evaluation
# ---------------------------------------------------------------------------

def worker_eval_mask_cv(task_args):
    """
    Evaluates 5-fold CV for a single mask on a dataset/seed.
    task_args: (ds_name, seed, mask_int, cv_folds_data)
    """
    ds_name, seed, mask_int, cv_folds_data = task_args
    mask = int_to_mask(mask_int)
    cnot_count = sum(mask)
    
    rng = np.random.RandomState(seed + mask_int)
    init_p = rng.uniform(0, 2 * np.pi, 24)
    
    fold_aucs = []
    t0 = time.time()
    for fold in cv_folds_data:
        opt_p, _ = fit_model(fold["psi_tr"], fold["y_tr"], mask, init_p, maxiter=250)
        auc = predict_auc(fold["psi_val"], fold["y_val"], opt_p, mask)
        fold_aucs.append(auc)
        
    dt = time.time() - t0
    cv_mean_auc = float(np.mean(fold_aucs))
    return ds_name, seed, mask_int, cnot_count, cv_mean_auc, dt


# ---------------------------------------------------------------------------
# Stage 1 Execution
# ---------------------------------------------------------------------------

def execute_stage1(job_cache):
    print("\n" + "=" * 80)
    print("STAGE 1: EXHAUSTIVE 256-MASK SWEEP (5 SEEDS, 5-FOLD CV, PARALLEL)")
    print("=" * 80)
    
    # Store CV validation results: (ds_name, seed, mask_int) -> cv_val_auc
    cv_val_results = {}
    
    # 1. Check cached or prepare tasks
    for ds_name in ["synthetic_interaction", "ionosphere"]:
        print(f"\n>>> Preparing Stage 1 Tasks for {ds_name} <<<")
        for seed in SEEDS_5:
            # Check if all 256 masks are already in cache
            missing_masks = []
            for m in range(256):
                k = sum(int_to_mask(m))
                cached = job_cache.get(ds_name, seed, "exhaustive", "protocol_b", "exhaustive", k, m)
                if cached is not None:
                    cv_val_results[(ds_name, seed, m)] = cached["cv_val_auc"]
                else:
                    missing_masks.append(m)
                    
            if len(missing_masks) == 0:
                print(f"  Seed {seed}: all 256 masks found in cache.")
                continue
                
            print(f"  Seed {seed}: running 5-fold CV for {len(missing_masks)} missing masks using Pool(4)...")
            bundle = prepare_data_split(ds_name, seed)
            folds_data = bundle["cv_folds"]
            
            tasks = [(ds_name, seed, m, folds_data) for m in missing_masks]
            t_seed0 = time.time()
            
            with Pool(processes=4) as pool:
                for res in pool.imap_unordered(worker_eval_mask_cv, tasks):
                    d_name, s, m_int, k, cv_auc, dt = res
                    cv_val_results[(d_name, s, m_int)] = cv_auc
                    
                    rec = {
                        "dataset": d_name,
                        "seed": s,
                        "stage": "exhaustive",
                        "protocol": "protocol_b",
                        "method": "exhaustive",
                        "budget": k,
                        "mask_int": m_int,
                        "cv_val_auc": cv_auc,
                        "test_auc": -1.0, # Will be filled for selected masks
                        "fit_time": dt,
                        "nfev": 250,
                    }
                    job_cache.put(rec)
                    
            print(f"  Seed {seed} finished in {time.time() - t_seed0:.1f}s")

    # 2. Identify Exhaustive Optimum M*_k per budget and evaluate on held-out 20% test split
    print("\n--- Selecting Exhaustive Optima M*_k and Evaluating on Held-Out Test Split ---")
    exhaustive_records = []
    
    for ds_name in ["synthetic_interaction", "ionosphere"]:
        for seed in SEEDS_5:
            bundle = prepare_data_split(ds_name, seed)
            
            # Select best mask per budget k in {7, 6, 5, 4, 3, 2, 8, 0}
            for k in [8, 7, 6, 5, 4, 3, 2, 0]:
                k_masks = [m for m in range(256) if sum(int_to_mask(m)) == k]
                best_m = max(k_masks, key=lambda m: cv_val_results[(ds_name, seed, m)])
                best_cv_auc = cv_val_results[(ds_name, seed, best_m)]
                
                # Check if test_auc is cached
                cached_opt = job_cache.get(ds_name, seed, "exhaustive_optimum", "protocol_b", "exhaustive", k, best_m)
                if cached_opt is not None and cached_opt["test_auc"] > 0:
                    test_auc = cached_opt["test_auc"]
                else:
                    mask = int_to_mask(best_m)
                    rng = np.random.RandomState(seed + best_m)
                    init_p = rng.uniform(0, 2 * np.pi, 24)
                    opt_pool_p, nfev = fit_model(bundle["psi_pool"], bundle["y_pool"], mask, init_p, maxiter=250)
                    test_auc = predict_auc(bundle["psi_test"], bundle["y_test"], opt_pool_p, mask)
                    
                    rec_opt = {
                        "dataset": ds_name,
                        "seed": seed,
                        "stage": "exhaustive_optimum",
                        "protocol": "protocol_b",
                        "method": "exhaustive",
                        "budget": k,
                        "mask_int": best_m,
                        "cv_val_auc": best_cv_auc,
                        "test_auc": float(test_auc),
                        "fit_time": 1.0,
                        "nfev": int(nfev),
                    }
                    job_cache.put(rec_opt)
                    
                exhaustive_records.append({
                    "dataset": ds_name,
                    "seed": seed,
                    "budget": k,
                    "opt_mask_int": best_m,
                    "cv_val_auc": best_cv_auc,
                    "test_auc": float(test_auc),
                })
                print(f"  [{ds_name}] Seed {seed} k={k}: M*={best_m} (CV Val AUC={best_cv_auc:.4f}, Test AUC={test_auc:.4f})")

    df_exh = pd.DataFrame(exhaustive_records)
    df_exh.to_csv(EXHAUSTIVE_CSV, index=False)
    print(f"[Stage 1] Saved {len(df_exh)} optimum records to {EXHAUSTIVE_CSV}")
    
    # Validation noise check
    print("\n--- Validation Noise Check ---")
    for ds in ["synthetic_interaction", "ionosphere"]:
        sub = df_exh[df_exh["dataset"] == ds]
        corr = sub["cv_val_auc"].corr(sub["test_auc"])
        print(f"  Dataset {ds:22s}: CV Val to Test Correlation r = {corr:.4f}")
    return df_exh


# ---------------------------------------------------------------------------
# Multiprocessing Worker for Stage 2 & 3
# ---------------------------------------------------------------------------

def worker_eval_single_fit(task_args):
    """
    Evaluates a single model fit.
    task_args: (ds_name, seed, stage, protocol, method, budget, mask, p_start, maxiter)
    """
    ds_name, seed, stage, protocol, method, budget, mask, p_start, maxiter = task_args
    m_int = mask_to_int(mask)
    
    bundle = prepare_data_split(ds_name, seed)
    if bundle["is_cv"]:
        psi_train = bundle["cv_folds"][0]["psi_tr"]
        y_train = bundle["cv_folds"][0]["y_tr"]
        psi_val = bundle["cv_folds"][0]["psi_val"]
        y_val = bundle["cv_folds"][0]["y_val"]
        psi_pool = bundle["psi_pool"]
        y_pool = bundle["y_pool"]
        psi_test = bundle["psi_test"]
        y_test = bundle["y_test"]
    else:
        psi_train = bundle["psi_train"]
        y_train = bundle["y_train"]
        psi_val = bundle["psi_val"]
        y_val = bundle["y_val"]
        psi_pool = psi_train
        y_pool = y_train
        psi_test = bundle["psi_test"]
        y_test = bundle["y_test"]
        
    t0 = time.time()
    opt_p, nfev = fit_model(psi_pool, y_pool, mask, p_start, maxiter=maxiter)
    v_auc = predict_auc(psi_val, y_val, opt_p, mask)
    t_auc = predict_auc(psi_test, y_test, opt_p, mask)
    dt = time.time() - t0
    
    return {
        "dataset": ds_name,
        "seed": seed,
        "stage": stage,
        "protocol": protocol,
        "method": method,
        "budget": budget,
        "mask_int": m_int,
        "val_auc": float(v_auc),
        "test_auc": float(t_auc),
        "fit_time": float(dt),
        "nfev": int(nfev),
    }


# ---------------------------------------------------------------------------
# Stage 2 Execution: Pruning Suite
# ---------------------------------------------------------------------------

def greedy_prune_to_budgets(scores_dict, initial_mask):
    sorted_edges = sorted(scores_dict.keys(), key=lambda e: scores_dict[e])
    pruned_masks = {}
    for k in BUDGETS:
        needed_prunes = 8 - k
        m = list(initial_mask)
        for e in sorted_edges[:needed_prunes]:
            m[e] = 0
        pruned_masks[k] = m
    return pruned_masks


def execute_stage2(job_cache):
    print("\n" + "=" * 80)
    print("STAGE 2: PRUNING SCORE SUITE (10 SEEDS, 3 DATASETS, PROTOCOLS A & B)")
    print("=" * 80)
    
    tasks = []
    cached_records = []
    
    for ds_name in ["synthetic_interaction", "ionosphere", "phoneme"]:
        print(f"\n>>> Preparing Pruning Tasks for {ds_name} <<<")
        for seed in SEEDS_10:
            bundle = prepare_data_split(ds_name, seed)
            if bundle["is_cv"]:
                psi_train = bundle["cv_folds"][0]["psi_tr"]
                y_train = bundle["cv_folds"][0]["y_tr"]
                psi_val = bundle["cv_folds"][0]["psi_val"]
                y_val = bundle["cv_folds"][0]["y_val"]
            else:
                psi_train = bundle["psi_train"]
                y_train = bundle["y_train"]
                psi_val = bundle["psi_val"]
                y_val = bundle["y_val"]
                
            # Train full ring model once for this seed
            full_mask = [1] * 8
            rng = np.random.RandomState(seed)
            init_full_p = rng.uniform(0, 2 * np.pi, 24)
            opt_full_p, _ = fit_model(psi_train, y_train, full_mask, init_full_p, maxiter=250)
            
            # Scores on validation split
            logo_s = compute_logo_scores(psi_val, y_val, opt_full_p, full_mask)
            fisher_s = compute_fisher_scores(psi_val, y_val, opt_full_p, full_mask)
            vitality_s = compute_vitality_scores(init_full_p, opt_full_p, full_mask)
            
            masks_by_method = {
                "logo": greedy_prune_to_budgets(logo_s, full_mask),
                "fisher": greedy_prune_to_budgets(fisher_s, full_mask),
                "vitality": greedy_prune_to_budgets(vitality_s, full_mask),
            }
            
            # 10 Random draws per budget
            rng_rand = np.random.RandomState(seed + 1000)
            random_masks = {}
            for k in BUDGETS:
                draws = []
                for _ in range(10):
                    chosen = rng_rand.choice(8, size=k, replace=False)
                    rm = [0] * 8
                    for c in chosen: rm[c] = 1
                    draws.append(rm)
                random_masks[k] = draws

            # Build tasks for deterministic methods
            for method in ["logo", "fisher", "vitality"]:
                for k in BUDGETS:
                    m = masks_by_method[method][k]
                    m_int = mask_to_int(m)
                    for protocol in ["protocol_a", "protocol_b"]:
                        cached = job_cache.get(ds_name, seed, "pruning_suite", protocol, method, k, m_int)
                        if cached is not None:
                            cached_records.append(cached)
                            continue
                            
                        p_start = opt_full_p.copy() if protocol == "protocol_a" else np.random.RandomState(seed + k * 10).uniform(0, 2 * np.pi, 24)
                        tasks.append((ds_name, seed, "pruning_suite", protocol, method, k, m, p_start, 250))

            # Build tasks for random draws
            for k in BUDGETS:
                for r_idx, r_m in enumerate(random_masks[k]):
                    m_int = mask_to_int(r_m)
                    method_name = f"random_{r_idx}"
                    for protocol in ["protocol_a", "protocol_b"]:
                        cached = job_cache.get(ds_name, seed, "pruning_suite", protocol, method_name, k, m_int)
                        if cached is not None:
                            cached_records.append(cached)
                            continue
                            
                        p_start = opt_full_p.copy() if protocol == "protocol_a" else np.random.RandomState(seed + k * 100 + r_idx).uniform(0, 2 * np.pi, 24)
                        tasks.append((ds_name, seed, "pruning_suite", protocol, method_name, k, r_m, p_start, 250))

    print(f"Pruning Suite: {len(cached_records)} cached, {len(tasks)} tasks to execute in parallel...")
    pruning_records = list(cached_records)
    
    if len(tasks) > 0:
        t0 = time.time()
        with Pool(processes=4) as pool:
            for rec in pool.imap_unordered(worker_eval_single_fit, tasks):
                job_cache.put(rec)
                pruning_records.append(rec)
                if len(pruning_records) % 100 == 0:
                    print(f"  Completed {len(pruning_records)}/{len(cached_records) + len(tasks)} pruning runs")
        print(f"Pruning suite execution finished in {time.time() - t0:.1f}s")
        
    df_prune = pd.DataFrame(pruning_records)
    df_prune.to_csv(PRUNING_CSV, index=False)
    print(f"[Stage 2] Saved {len(df_prune)} records to {PRUNING_CSV}")
    return df_prune


# ---------------------------------------------------------------------------
# Stage 3 Execution: Linear Chain Baselines
# ---------------------------------------------------------------------------

LINEAR_MASKS = {
    6: [1, 1, 1, 0, 1, 1, 1, 0],
    5: [1, 1, 1, 0, 1, 1, 0, 0],
    4: [1, 1, 1, 0, 1, 0, 0, 0],
    3: [1, 1, 1, 0, 0, 0, 0, 0],
    2: [1, 1, 0, 0, 0, 0, 0, 0],
}

def execute_stage3(job_cache):
    print("\n" + "=" * 80)
    print("STAGE 3: LINEAR CHAIN MATCHED BASELINES (10 SEEDS, 3 DATASETS)")
    print("=" * 80)
    
    tasks = []
    cached_records = []
    
    for ds_name in ["synthetic_interaction", "ionosphere", "phoneme"]:
        for seed in SEEDS_10:
            for k in [6, 5, 4, 3, 2]:
                mask = LINEAR_MASKS[k]
                m_int = mask_to_int(mask)
                cached = job_cache.get(ds_name, seed, "linear_baseline", "from_scratch", "linear_chain", k, m_int)
                if cached is not None:
                    cached_records.append(cached)
                    continue
                    
                p_start = np.random.RandomState(seed + k * 50).uniform(0, 2 * np.pi, 24)
                tasks.append((ds_name, seed, "linear_baseline", "from_scratch", "linear_chain", k, mask, p_start, 250))
                
    print(f"Linear Baselines: {len(cached_records)} cached, {len(tasks)} tasks to execute...")
    linear_records = list(cached_records)
    
    if len(tasks) > 0:
        with Pool(processes=4) as pool:
            for rec in pool.imap_unordered(worker_eval_single_fit, tasks):
                job_cache.put(rec)
                linear_records.append(rec)
                
    df_lin = pd.DataFrame(linear_records)
    df_lin.to_csv(LINEAR_CSV, index=False)
    print(f"[Stage 3] Saved {len(df_lin)} records to {LINEAR_CSV}")
    return df_lin


# ---------------------------------------------------------------------------
# Stage 4: Statistical Testing & Analysis
# ---------------------------------------------------------------------------

def tost_equivalence(diffs, margin=0.02):
    diffs = np.array(diffs)
    n = len(diffs)
    if n < 2: return 1.0, 1.0, 1.0
    mean_diff = np.mean(diffs)
    se = np.std(diffs, ddof=1) / np.sqrt(n)
    if se == 0: return (0.0, 0.0, 0.0) if abs(mean_diff) < margin else (1.0, 1.0, 1.0)
    t_lower = (mean_diff - (-margin)) / se
    p_lower = 1.0 - stats.t.cdf(t_lower, df=n - 1)
    t_upper = (mean_diff - margin) / se
    p_upper = stats.t.cdf(t_upper, df=n - 1)
    return float(max(p_lower, p_upper)), float(p_lower), float(p_upper)


def bootstrap_ci(diffs, B=2000, alpha=0.05, seed=42):
    diffs = np.array(diffs)
    rng = np.random.RandomState(seed)
    boot_means = [np.mean(rng.choice(diffs, size=len(diffs), replace=True)) for _ in range(B)]
    ci_lower = float(np.percentile(boot_means, 100 * (alpha / 2.0)))
    ci_upper = float(np.percentile(boot_means, 100 * (1.0 - alpha / 2.0)))
    ci_half = (ci_upper - ci_lower) / 2.0
    return float(np.mean(diffs)), ci_lower, ci_upper, ci_half


def execute_stage4(df_exh, df_prune, df_lin):
    print("\n" + "=" * 80)
    print("STAGE 4: STATISTICAL TESTING & REGRET EVALUATION")
    print("=" * 80)
    
    # 1. Regret Analysis for Ionosphere & Synthetic (5 seeds)
    regret_records = []
    for ds in ["synthetic_interaction", "ionosphere"]:
        for k in BUDGETS:
            sub_exh = df_exh[(df_exh["dataset"] == ds) & (df_exh["budget"] == k)].set_index("seed")
            
            for method in ["logo", "fisher", "vitality", "random_mean"]:
                for protocol in ["protocol_a", "protocol_b"]:
                    diffs = []
                    for seed in SEEDS_5:
                        if seed not in sub_exh.index:
                            continue
                        opt_test = sub_exh.loc[seed, "test_auc"]
                        
                        if method == "random_mean":
                            sub = df_prune[
                                (df_prune["dataset"] == ds) &
                                (df_prune["seed"] == seed) &
                                (df_prune["budget"] == k) &
                                (df_prune["protocol"] == protocol) &
                                (df_prune["method"].str.startswith("random_"))
                            ]
                            method_test = sub["test_auc"].mean()
                        else:
                            sub = df_prune[
                                (df_prune["dataset"] == ds) &
                                (df_prune["seed"] == seed) &
                                (df_prune["budget"] == k) &
                                (df_prune["protocol"] == protocol) &
                                (df_prune["method"] == method)
                            ]
                            method_test = sub["test_auc"].values[0] if len(sub) > 0 else np.nan
                            
                        if not np.isnan(method_test):
                            diffs.append(opt_test - method_test)
                            
                    if len(diffs) > 0:
                        m_reg, ci_l, ci_u, ci_h = bootstrap_ci(diffs)
                        p_tost, _, _ = tost_equivalence(diffs, margin=0.02)
                        try:
                            p_w = float(stats.wilcoxon(diffs, alternative="greater").pvalue)
                        except Exception:
                            p_w = 1.0
                            
                        regret_records.append({
                            "dataset": ds,
                            "budget": k,
                            "method": method,
                            "protocol": protocol,
                            "mean_regret": m_reg,
                            "ci_95_half": ci_h,
                            "ci_lower": ci_l,
                            "ci_upper": ci_u,
                            "p_tost_002": p_tost,
                            "p_wilcoxon": p_w,
                            "n_seeds": len(diffs),
                        })

    df_regret = pd.DataFrame(regret_records)
    # Holm step-down correction on Wilcoxon p-values per dataset
    for ds in ["synthetic_interaction", "ionosphere"]:
        idx = df_regret[df_regret["dataset"] == ds].index
        p_vals = df_regret.loc[idx, "p_wilcoxon"].values
        # Sort and apply Holm
        order = np.argsort(p_vals)
        holm_p = np.zeros(len(p_vals))
        m = len(p_vals)
        for i, rank in enumerate(order):
            holm_p[rank] = min(1.0, p_vals[rank] * (m - i))
        # Enforce monotonicity
        for i in range(1, len(order)):
            prev = order[i - 1]
            curr = order[i]
            if holm_p[curr] < holm_p[prev]:
                holm_p[curr] = holm_p[prev]
        df_regret.loc[idx, "holm_p_wilcoxon"] = holm_p
        
    df_regret.to_csv(REGRET_CSV, index=False)
    print(f"[Stage 4] Saved {len(df_regret)} regret records to {REGRET_CSV}")

    # 2. Performance Summary Table
    summary_records = []
    
    # Pruned Ring (LOGO, Fisher, Vitality)
    for (ds, method, protocol, k), grp in df_prune.groupby(["dataset", "method", "protocol", "budget"]):
        if method.startswith("random_"):
            continue
        m_auc = grp["test_auc"].mean()
        s_auc = grp["test_auc"].std()
        ci_h = 1.96 * s_auc / np.sqrt(len(grp))
        summary_records.append({
            "dataset": ds,
            "architecture": f"Pruned-Ring ({method.upper()}, {protocol.replace('_', ' ').title()})",
            "budget_k": k,
            "test_auc_mean": m_auc,
            "test_auc_std": s_auc,
            "test_auc_ci95": ci_h,
            "n_seeds": len(grp),
        })

    # Random Mean
    for (ds, protocol, k), grp in df_prune[df_prune["method"].str.startswith("random_")].groupby(["dataset", "protocol", "budget"]):
        seed_means = grp.groupby("seed")["test_auc"].mean()
        m_auc = seed_means.mean()
        s_auc = seed_means.std()
        ci_h = 1.96 * s_auc / np.sqrt(len(seed_means))
        summary_records.append({
            "dataset": ds,
            "architecture": f"Pruned-Ring (Random-Mean, {protocol.replace('_', ' ').title()})",
            "budget_k": k,
            "test_auc_mean": m_auc,
            "test_auc_std": s_auc,
            "test_auc_ci95": ci_h,
            "n_seeds": len(seed_means),
        })

    # Linear Baselines
    for (ds, k), grp in df_lin.groupby(["dataset", "budget"]):
        m_auc = grp["test_auc"].mean()
        s_auc = grp["test_auc"].std()
        ci_h = 1.96 * s_auc / np.sqrt(len(grp))
        summary_records.append({
            "dataset": ds,
            "architecture": "Linear-Chain",
            "budget_k": k,
            "test_auc_mean": m_auc,
            "test_auc_std": s_auc,
            "test_auc_ci95": ci_h,
            "n_seeds": len(grp),
        })

    # Exhaustive Optima
    for (ds, k), grp in df_exh.groupby(["dataset", "budget"]):
        m_auc = grp["test_auc"].mean()
        s_auc = grp["test_auc"].std()
        ci_h = 1.96 * s_auc / np.sqrt(len(grp))
        summary_records.append({
            "dataset": ds,
            "architecture": "Exhaustive-Optimum",
            "budget_k": k,
            "test_auc_mean": m_auc,
            "test_auc_std": s_auc,
            "test_auc_ci95": ci_h,
            "n_seeds": len(grp),
        })

    df_summary = pd.DataFrame(summary_records)
    df_summary.to_csv(SUMMARY_CSV, index=False)
    print(f"[Stage 4] Saved {len(df_summary)} summary records to {SUMMARY_CSV}")

    return df_regret, df_summary


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    print("=" * 80)
    print("STARTING FULL PHASE 4A BENCHMARK EXECUTION")
    print("=" * 80)
    
    job_cache = JobCache()
    df_exh = execute_stage1(job_cache)
    df_prune = execute_stage2(job_cache)
    df_lin = execute_stage3(job_cache)
    df_regret, df_summary = execute_stage4(df_exh, df_prune, df_lin)
    
    total_time = time.time() - t0
    print("\n" + "=" * 80)
    print(f"ALL PHASE 4A EXPERIMENTS COMPLETED IN {total_time:.2f}s ({total_time/60.0:.2f} MINUTES)!")
    print("=" * 80)


if __name__ == "__main__":
    main()
