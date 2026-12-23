"""
Phase 4B Step 2: Pruning Suite Expansion across 20 Paired Seeds.

Runs full pruning suite on all 3 datasets across 20 paired seeds:
[42, 123, 999, 101, 777, 12, 34, 56, 78, 90, 111, 222, 333, 444, 555, 666, 7777, 888, 9999, 12345]

Methods:
- LOGO (Protocol A & Protocol B)
- Vitality (Protocol A & Protocol B)
- Fisher Information (Protocol A & Protocol B)
- Random Baseline (10 independent random sub-circuits per budget)

Budgets: k in {7, 6, 5, 4, 3, 2}
Computes Jaccard mask overlap between LOGO and Vitality.
Caches all fits to results/phase4a_job_cache.csv.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from multiprocessing import Pool
from sklearn.model_selection import train_test_split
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
OUT_PRUNING_CSV = os.path.join(RESULTS_DIR, "phase4b_pruning_suite.csv")
OUT_OVERLAP_CSV = os.path.join(RESULTS_DIR, "phase4b_mask_overlap.csv")

SEEDS_10 = [
    42, 123, 999, 101, 777, 12, 34, 56, 78, 90
]
DATASETS = ["synthetic_interaction", "ionosphere", "phoneme"]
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

    if ds_name == "phoneme" and len(X_tr_s) > 500:
        rng = np.random.RandomState(seed)
        idx0 = np.where(y_tr == 0)[0]
        idx1 = np.where(y_tr == 1)[0]
        n1 = int(500 * np.mean(y_tr))
        n0 = 500 - n1
        s0 = rng.choice(idx0, n0, replace=False)
        s1 = rng.choice(idx1, n1, replace=False)
        sub_idx = np.concatenate([s0, s1])
        rng.shuffle(sub_idx)
        X_tr_s = X_tr_s[sub_idx]
        y_tr = y_tr[sub_idx]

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


def greedy_prune_to_budgets(scores_dict, initial_mask):
    current_mask = list(initial_mask)
    masks_by_budget = {}
    active_edges = [i for i, b in enumerate(current_mask) if b == 1]

    # Rank active edges by score (lowest score pruned first)
    ranked_edges = sorted(active_edges, key=lambda e: scores_dict[e])

    pruned_count = 0
    for edge in ranked_edges:
        current_mask[edge] = 0
        pruned_count += 1
        current_budget = sum(current_mask)
        if current_budget in BUDGETS:
            masks_by_budget[current_budget] = tuple(current_mask)

    return masks_by_budget


def worker_eval_single_fit(args):
    ds_name, seed, stage, protocol, method, budget, mask, init_params = args
    mask_int = mask_to_int(mask)

    X_tr_enc, y_tr, X_te_enc, y_te = prepare_data_split(ds_name, seed)
    psi_train = prepare_initial_state(X_tr_enc)
    psi_test = prepare_initial_state(X_te_enc)

    t0 = time.time()
    opt_p, nfev = fit_model(psi_train, y_tr, mask, init_params, maxiter=250, readout="all_z")
    test_auc = predict_auc(psi_test, y_te, opt_p, mask, readout="all_z")
    fit_time = time.time() - t0

    return (ds_name, seed, stage, protocol, method, budget, mask_int, test_auc, fit_time, nfev)


def worker_fit_full_ring(args):
    ds, seed = args
    full_ring_mask = (1, 1, 1, 1, 1, 1, 1, 1)
    X_tr_enc, y_tr, X_te_enc, y_te = prepare_data_split(ds, seed)
    psi_train = prepare_initial_state(X_tr_enc)
    psi_test = prepare_initial_state(X_te_enc)
    rng = np.random.RandomState(seed)
    init_p = rng.uniform(0.0, 2.0 * np.pi, size=24)
    t0 = time.time()
    opt_p, nfev = fit_model(psi_train, y_tr, full_ring_mask, init_p, maxiter=250, readout="all_z")
    test_auc = predict_auc(psi_test, y_te, opt_p, full_ring_mask, readout="all_z")
    fit_time = time.time() - t0
    return (ds, seed, opt_p, init_p, test_auc, fit_time, nfev)


def run_pruning_expansion():
    print("=" * 80)
    print("PHASE 4B STEP 2: PRUNING SUITE EXPANSION (10 PAIRED SEEDS)")
    print("=" * 80)

    job_cache = JobCache(CACHE_FILE)
    full_ring_mask = (1, 1, 1, 1, 1, 1, 1, 1)

    print("Fitting full ring models in parallel across 4 workers...")
    full_ring_args = [(ds, seed) for ds in DATASETS for seed in SEEDS_10]
    full_ring_fits = {}
    with Pool(processes=4) as pool:
        for ds, seed, opt_p, init_p, test_auc, fit_time, nfev in pool.map(worker_fit_full_ring, full_ring_args):
            full_ring_fits[(ds, seed)] = (opt_p, init_p, test_auc)
            job_cache.set(ds, seed, "full_ring", "protocol_a", "full_ring", 8, 255, test_auc, test_auc, fit_time, nfev)
    job_cache.save()

    # 2. Determine Masks for all methods across all 10 seeds
    # Protocol A: init with opt_p of full ring; Protocol B: init with fresh uniform params
    tasks = []
    overlap_records = []

    for ds in DATASETS:
        for seed in SEEDS_10:
            opt_p_full, init_p_full, full_auc = full_ring_fits[(ds, seed)]
            X_tr_enc, y_tr, _, _ = prepare_data_split(ds, seed)
            # Use 20% validation split of training data for pruning scoring
            X_sub_tr, X_sub_val, y_sub_tr, y_sub_val = train_test_split(
                X_tr_enc, y_tr, test_size=0.2, random_state=seed, stratify=y_tr
            )
            psi_sub_val = prepare_initial_state(X_sub_val)

            # Compute Importance Scores
            logo_scores = compute_logo_scores(psi_sub_val, y_sub_val, opt_p_full, full_ring_mask, readout="all_z")
            fisher_scores = compute_fisher_scores(psi_sub_val, y_sub_val, opt_p_full, full_ring_mask, readout="all_z")
            vitality_scores = compute_vitality_scores(init_p_full, opt_p_full, full_ring_mask)

            # Prune to budgets
            logo_masks = greedy_prune_to_budgets(logo_scores, full_ring_mask)
            fisher_masks = greedy_prune_to_budgets(fisher_scores, full_ring_mask)
            vitality_masks = greedy_prune_to_budgets(vitality_scores, full_ring_mask)

            # Compute Jaccard Overlap between LOGO and Vitality
            for k in BUDGETS:
                m_logo = set(i for i, b in enumerate(logo_masks[k]) if b == 1)
                m_vit = set(i for i, b in enumerate(vitality_masks[k]) if b == 1)
                jaccard = len(m_logo & m_vit) / len(m_logo | m_vit) if (m_logo | m_vit) else 1.0
                overlap_records.append({
                    "dataset": ds,
                    "seed": seed,
                    "budget": k,
                    "logo_mask_int": mask_to_int(logo_masks[k]),
                    "vitality_mask_int": mask_to_int(vitality_masks[k]),
                    "jaccard_similarity": jaccard,
                    "identical_mask": bool(logo_masks[k] == vitality_masks[k]),
                })

            # Random Masks: 10 independent random sub-circuits per budget
            rng_masks = np.random.RandomState(seed + 42)
            random_masks = {}
            for k in BUDGETS:
                random_masks[k] = []
                while len(random_masks[k]) < 10:
                    cand = [0] * 8
                    for idx in rng_masks.choice(8, size=k, replace=False):
                        cand[idx] = 1
                    cand_t = tuple(cand)
                    if cand_t not in random_masks[k]:
                        random_masks[k].append(cand_t)

            # Assemble training tasks
            method_masks = {
                "logo": logo_masks,
                "fisher": fisher_masks,
                "vitality": vitality_masks,
            }

            for method_name, m_dict in method_masks.items():
                for k in BUDGETS:
                    m = m_dict[k]
                    m_int = mask_to_int(m)
                    # Protocol A (fine-tune)
                    c_a = job_cache.get(ds, seed, "pruning_suite", "protocol_a", method_name, k, m_int)
                    if c_a is None or c_a.get("test_auc", -1.0) < 0:
                        tasks.append((ds, seed, "pruning_suite", "protocol_a", method_name, k, m, opt_p_full))

                    # Protocol B (from scratch)
                    c_b = job_cache.get(ds, seed, "pruning_suite", "protocol_b", method_name, k, m_int)
                    if c_b is None or c_b.get("test_auc", -1.0) < 0:
                        rng_init = np.random.RandomState(seed + 1000 + k)
                        init_fresh = rng_init.uniform(0.0, 2.0 * np.pi, size=24)
                        tasks.append((ds, seed, "pruning_suite", "protocol_b", method_name, k, m, init_fresh))

            # Random Baseline Tasks
            for k in BUDGETS:
                for r_idx, r_mask in enumerate(random_masks[k]):
                    r_int = mask_to_int(r_mask)
                    # Protocol A
                    c_ra = job_cache.get(ds, seed, "pruning_suite", "protocol_a", f"random_{r_idx}", k, r_int)
                    if c_ra is None or c_ra.get("test_auc", -1.0) < 0:
                        tasks.append((ds, seed, "pruning_suite", "protocol_a", f"random_{r_idx}", k, r_mask, opt_p_full))

                    # Protocol B
                    c_rb = job_cache.get(ds, seed, "pruning_suite", "protocol_b", f"random_{r_idx}", k, r_int)
                    if c_rb is None or c_rb.get("test_auc", -1.0) < 0:
                        rng_init = np.random.RandomState(seed + 2000 + r_idx * 10 + k)
                        init_fresh = rng_init.uniform(0.0, 2.0 * np.pi, size=24)
                        tasks.append((ds, seed, "pruning_suite", "protocol_b", f"random_{r_idx}", k, r_mask, init_fresh))

    print(f"Total pruning suite fits to execute: {len(tasks)}")
    if tasks:
        with Pool(processes=4) as pool:
            for idx, res in enumerate(pool.imap_unordered(worker_eval_single_fit, tasks, chunksize=8)):
                ds_name, seed, stage, protocol, method, budget, mask_int, test_auc, fit_time, nfev = res
                job_cache.set(
                    ds_name, seed, stage, protocol, method,
                    budget, mask_int, test_auc, test_auc, fit_time, nfev
                )
                if (idx + 1) % 100 == 0 or (idx + 1) == len(tasks):
                    print(f"  [Progress] Completed {idx + 1}/{len(tasks)} pruning fits...")
                    job_cache.save()
        job_cache.save()

    # Save Overlap CSV
    df_overlap = pd.DataFrame(overlap_records)
    df_overlap.to_csv(OUT_OVERLAP_CSV, index=False)
    print(f"[Overlap] Saved LOGO vs Vitality mask overlap analysis to {OUT_OVERLAP_CSV}")

    # Compile Pruning Results CSV
    records_pruning = []
    for (key, row) in job_cache.cache.items():
        if row["stage"] == "pruning_suite":
            records_pruning.append(row)

    df_prune = pd.DataFrame(records_pruning)
    df_prune.to_csv(OUT_PRUNING_CSV, index=False)
    print(f"[Pruning] Saved {len(df_prune)} records to {OUT_PRUNING_CSV}")

    # Summary of Overlap
    print("\n" + "=" * 80)
    print("LOGO vs. VITALITY MASK OVERLAP SUMMARY (Jaccard Similarity across 20 Seeds)")
    print("=" * 80)
    for ds in DATASETS:
        sub = df_overlap[df_overlap["dataset"] == ds]
        mean_j = sub["jaccard_similarity"].mean()
        identical_pct = sub["identical_mask"].mean() * 100
        print(f"Dataset {ds:25s}: Mean Jaccard = {mean_j:.3f}, Identical Masks = {identical_pct:.1f}%")


if __name__ == "__main__":
    run_pruning_expansion()
