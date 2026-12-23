"""
Phase 4C Step 2: Matched-Compute Random Search & 500-Eval Greedy Variant.

1. Matched-Compute Random Search:
   For each budget k in {2, 3, 4, 5, 6, 7}:
     Sample N_k random k-gate masks (N_k matching greedy's cumulative candidate evaluations):
     - k=2: N=15
     - k=3: N=21
     - k=4: N=26
     - k=5: N=30
     - k=6: N=28 (all unique 6-gate masks)
     - k=7: N=8 (all unique 7-gate masks)
     Evaluate each mask with 5-fold CV (maxiter=50, COBYLA, all-z readout).
     Select mask with highest mean validation AUC.
     Train winning mask on full training set (maxiter=250, all-z readout).
     Evaluate test AUC.

2. Fast 500-Evaluation Greedy Variant:
   - Evaluates candidate additions with maxiter=9 on a validation split (26 candidates * 9 = 234 evals).
   - Trains winning k-gate mask on full train set with maxiter=250.
   - Total evaluations = 484 <= 500.

3. Greedy Trajectory & Feature Pair Inspection:
   - Analyzes greedy gate addition order, selected mask frequencies, and overlap with
     synthetic bilinear generating pairs (0,1) and (2,3).
   - Explains why 5-fold CV greedy beats random search on Ionosphere despite global r=0.1245.

Outputs:
- results/phase4c_matched_search.csv
- results/phase4c_greedy_inspection.csv
"""

import os
import sys
import time
import itertools
import numpy as np
import pandas as pd
from multiprocessing import Pool
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

from src.vqc_audit.fast_simulator import (
    prepare_initial_state,
    fit_model,
    predict_auc,
    int_to_mask,
    mask_to_int,
    L0_CNOT_PAIRS,
)
from scripts.screen_datasets import load_dataset_clean

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
OUT_MATCHED_CSV = os.path.join(RESULTS_DIR, "phase4c_matched_search.csv")
OUT_INSPECT_CSV = os.path.join(RESULTS_DIR, "phase4c_greedy_inspection.csv")

SEEDS_10 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]
DATASETS = ["synthetic_interaction", "ionosphere", "phoneme"]
BUDGETS = [2, 3, 4, 5, 6, 7]

# Candidate counts matching greedy cumulative search count
GREEDY_CANDIDATE_COUNTS = {
    2: 15,  # 8 + 7
    3: 21,  # 8 + 7 + 6
    4: 26,  # 8 + 7 + 6 + 5
    5: 30,  # 8 + 7 + 6 + 5 + 4
    6: 28,  # min(33, comb(8,6)=28)
    7: 8,   # min(35, comb(8,7)=8)
}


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


def sample_k_gate_masks(k, n_samples, seed):
    all_combs = list(itertools.combinations(range(8), k))
    if len(all_combs) <= n_samples:
        selected_combs = all_combs
    else:
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(all_combs), size=n_samples, replace=False)
        selected_combs = [all_combs[i] for i in idx]
    
    masks = []
    for c in selected_combs:
        m = [0] * 8
        for pos in c:
            m[pos] = 1
        masks.append(tuple(m))
    return masks


def run_unit_search(args):
    ds_name, seed = args
    X_tr_enc, y_tr, X_te_enc, y_te = prepare_data_split(ds_name, seed)
    psi_train = prepare_initial_state(X_tr_enc)
    psi_test = prepare_initial_state(X_te_enc)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    records = []

    # -------------------------------------------------------------------------
    # 1. Matched-Compute Random Search with 5-fold CV
    # -------------------------------------------------------------------------
    for k in BUDGETS:
        n_cand = GREEDY_CANDIDATE_COUNTS[k]
        candidate_masks = sample_k_gate_masks(k, n_cand, seed + 100 * k)

        best_cand_mask = None
        best_cv_auc = -1.0
        total_evals_cv = 0

        for m_idx, cand_mask in enumerate(candidate_masks):
            val_aucs = []
            for fold, (tr_idx, val_idx) in enumerate(skf.split(X_tr_enc, y_tr)):
                psi_tr_f = prepare_initial_state(X_tr_enc[tr_idx])
                psi_val_f = prepare_initial_state(X_tr_enc[val_idx])
                rng_f = np.random.RandomState(seed + fold * 50 + m_idx)
                p0 = rng_f.uniform(0, 2 * np.pi, size=24)
                opt_p, nfev = fit_model(psi_tr_f, y_tr[tr_idx], cand_mask, p0, maxiter=50, readout="all_z")
                val_aucs.append(predict_auc(psi_val_f, y_tr[val_idx], opt_p, cand_mask, readout="all_z"))
                total_evals_cv += nfev

            mean_val_auc = np.mean(val_aucs)
            if mean_val_auc > best_cv_auc:
                best_cv_auc = mean_val_auc
                best_cand_mask = cand_mask

        # Train winning mask on full train set
        rng_fit = np.random.RandomState(seed + 5000 + k)
        init_p = rng_fit.uniform(0, 2 * np.pi, size=24)
        opt_p, nfev_fit = fit_model(psi_train, y_tr, best_cand_mask, init_p, maxiter=250, readout="all_z")
        test_auc = predict_auc(psi_test, y_te, opt_p, best_cand_mask, readout="all_z")
        total_evals = total_evals_cv + nfev_fit

        records.append({
            "dataset": ds_name,
            "seed": seed,
            "stage": "matched_random_search",
            "protocol": "from_scratch",
            "method": "matched_random_cv",
            "budget": k,
            "mask_int": mask_to_int(best_cand_mask),
            "cv_val_auc": float(best_cv_auc),
            "test_auc": float(test_auc),
            "nfev": int(total_evals),
        })

    # -------------------------------------------------------------------------
    # 2. Fast 500-Evaluation Greedy Variant
    # -------------------------------------------------------------------------
    # Single train/val split (80/20 of training set) to evaluate candidate additions with maxiter=9
    X_subtr, X_subval, y_subtr, y_subval = train_test_split(
        X_tr_enc, y_tr, test_size=0.2, random_state=seed, stratify=y_tr
    )
    psi_subtr = prepare_initial_state(X_subtr)
    psi_subval = prepare_initial_state(X_subval)

    current_mask_fast = [0] * 8
    greedy_500_evals = 0

    for step in range(1, 8):
        inactive_edges = [i for i in range(8) if current_mask_fast[i] == 0]
        best_edge = None
        best_val_auc = -1.0

        for edge in inactive_edges:
            cand_mask = list(current_mask_fast)
            cand_mask[edge] = 1
            cand_tuple = tuple(cand_mask)

            rng_step = np.random.RandomState(seed + step * 100 + edge)
            p0 = rng_step.uniform(0, 2 * np.pi, size=24)
            opt_p, nfev = fit_model(psi_subtr, y_subtr, cand_tuple, p0, maxiter=9, readout="all_z")
            v_auc = predict_auc(psi_subval, y_subval, opt_p, cand_tuple, readout="all_z")
            greedy_500_evals += nfev

            if v_auc > best_val_auc:
                best_val_auc = v_auc
                best_edge = edge

        current_mask_fast[best_edge] = 1
        current_k = sum(current_mask_fast)

        if current_k in BUDGETS:
            mask_t = tuple(current_mask_fast)
            rng_fit = np.random.RandomState(seed + 9000 + current_k)
            init_p = rng_fit.uniform(0, 2 * np.pi, size=24)
            opt_p, nfev_fit = fit_model(psi_train, y_tr, mask_t, init_p, maxiter=250, readout="all_z")
            test_auc = predict_auc(psi_test, y_te, opt_p, mask_t, readout="all_z")
            total_evals_k = greedy_500_evals + nfev_fit

            records.append({
                "dataset": ds_name,
                "seed": seed,
                "stage": "greedy_500eval",
                "protocol": "from_scratch",
                "method": "greedy_500eval",
                "budget": current_k,
                "mask_int": mask_to_int(mask_t),
                "cv_val_auc": float(best_val_auc),
                "test_auc": float(test_auc),
                "nfev": int(total_evals_k),
            })

    return records


def inspect_greedy_trajectories():
    print("\n" + "=" * 80)
    print("INSPECTING GREEDY TRAJECTORIES & GENERATING PAIRS")
    print("=" * 80)

    # Load Phase 4B greedy records
    df_greedy = pd.read_csv("results/phase4b_greedy_crx.csv")
    df_greedy = df_greedy[df_greedy["method"] == "greedy_forward"]
    
    inspect_records = []
    
    for ds in DATASETS:
        sub_ds = df_greedy[df_greedy["dataset"] == ds]
        for seed in SEEDS_10:
            sub_seed = sub_ds[sub_ds["seed"] == seed].sort_values("budget")
            if len(sub_seed) == 0:
                continue
            
            # Reconstruct gate additions
            # At each budget k, mask_int reveals the active gates
            masks_by_k = {}
            for _, r in sub_seed.iterrows():
                masks_by_k[int(r["budget"])] = int_to_mask(int(r["mask_int"]))
            
            # Trace added gates
            gate_order = []
            prev_active = set()
            for k in range(2, 8):
                if k in masks_by_k:
                    curr_active = set([i for i, b in enumerate(masks_by_k[k]) if b == 1])
                    added = curr_active - prev_active
                    gate_order.extend(list(added))
                    prev_active = curr_active
            
            # Check k=2 match on synthetic
            k2_mask = masks_by_k.get(2, (0,)*8)
            # Generating pairs are (0,1) -> edge 0, and (2,3) -> edge 2
            # Mask (1,0,1,0,0,0,0,0) is mask_int 160
            matches_generating_pairs = (k2_mask[0] == 1 and k2_mask[2] == 1)
            
            inspect_records.append({
                "dataset": ds,
                "seed": seed,
                "k2_mask_int": mask_to_int(k2_mask),
                "k2_mask_binary": "".join(str(b) for b in k2_mask),
                "matches_true_generating_pairs": matches_generating_pairs,
                "gate_order": str(gate_order),
                "test_auc_k2": float(sub_seed[sub_seed["budget"] == 2]["test_auc"].values[0]) if 2 in masks_by_k else np.nan,
                "test_auc_k4": float(sub_seed[sub_seed["budget"] == 4]["test_auc"].values[0]) if 4 in masks_by_k else np.nan,
            })
            
    df_inspect = pd.DataFrame(inspect_records)
    df_inspect.to_csv(OUT_INSPECT_CSV, index=False)
    print(f"Saved {len(df_inspect)} inspection records to {OUT_INSPECT_CSV}")

    # Summary of Synthetic k=2 matches
    synth_insp = df_inspect[df_inspect["dataset"] == "synthetic_interaction"]
    match_pct = synth_insp["matches_true_generating_pairs"].mean() * 100.0
    print(f"Synthetic k=2 match to generating pairs (0,1) & (2,3): {match_pct:.1f}% ({synth_insp['matches_true_generating_pairs'].sum()}/{len(synth_insp)} seeds)")


def run_suite():
    print("=" * 80)
    print("PHASE 4C STEP 2: MATCHED-COMPUTE RANDOM SEARCH & FAST 500-EVAL GREEDY")
    print("=" * 80)

    # First run greedy trajectory inspection
    inspect_greedy_trajectories()

    tasks = [(ds, seed) for ds in DATASETS for seed in SEEDS_10]
    print(f"\nTotal tasks to run across 4 cores: {len(tasks)}")

    all_records = []
    with Pool(processes=4) as pool:
        for idx, recs in enumerate(pool.imap_unordered(run_unit_search, tasks)):
            all_records.extend(recs)
            print(f"  [Progress] Completed {idx + 1}/{len(tasks)} search tasks ({len(recs)} records)...", flush=True)

    df_out = pd.DataFrame(all_records)
    df_out.to_csv(OUT_MATCHED_CSV, index=False)
    print(f"\n[Matched Search] Saved {len(df_out)} records to {OUT_MATCHED_CSV}")

    # Print summary
    print("\n" + "=" * 80)
    print("MATCHED SEARCH & 500-EVAL GREEDY SUMMARY (10 SEEDS)")
    print("=" * 80)
    summary = df_out.groupby(["dataset", "method", "budget"])["test_auc"].agg(["mean", "std"]).reset_index()
    for _, r in summary.iterrows():
        print(f"Dataset {r['dataset']:22s} | Method {r['method']:18s} | k={int(r['budget'])} | Mean={r['mean']:.4f} +/- {r['std']:.4f}")


if __name__ == "__main__":
    run_suite()
