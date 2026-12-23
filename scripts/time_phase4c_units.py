import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

from src.vqc_audit.fast_simulator import (
    prepare_initial_state,
    fit_model,
    predict_auc,
    int_to_mask,
    mask_to_int,
)
from scripts.screen_datasets import load_dataset_clean
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif

def prepare_split(ds_name="synthetic_interaction", seed=42):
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

def time_units():
    print("=" * 70)
    print("PHASE 4C UNIT TIMING & COMPUTE BUDGET ESTIMATION")
    print("=" * 70)
    
    X_tr_enc, y_tr, X_te_enc, y_te = prepare_split()
    psi_train = prepare_initial_state(X_tr_enc)
    psi_test = prepare_initial_state(X_te_enc)
    full_mask = (1, 1, 1, 1, 1, 1, 1, 1)
    p0 = np.random.RandomState(42).uniform(0, 2 * np.pi, 24)

    # Unit 1: Single-encoding Full Ring @ 250 evals
    t0 = time.time()
    _, nfev250 = fit_model(psi_train, y_tr, full_mask, p0, maxiter=250, readout="all_z")
    t_ring_250 = time.time() - t0
    print(f"1. Full Ring @ 250 evals: {t_ring_250:.3f} s (nfev={nfev250})")

    # Unit 2: Single-encoding Full Ring @ 500 evals
    t0 = time.time()
    _, nfev500 = fit_model(psi_train, y_tr, full_mask, p0, maxiter=500, readout="all_z")
    t_ring_500 = time.time() - t0
    print(f"2. Full Ring @ 500 evals: {t_ring_500:.3f} s (nfev={nfev500})")

    # Unit 3: Single-encoding Full Ring @ 1000 evals
    t0 = time.time()
    _, nfev1000 = fit_model(psi_train, y_tr, full_mask, p0, maxiter=1000, readout="all_z")
    t_ring_1000 = time.time() - t0
    print(f"3. Full Ring @ 1000 evals: {t_ring_1000:.3f} s (nfev={nfev1000})")

    # Unit 4: One CV-fold fit for Greedy / Random Search (50 evals)
    t0 = time.time()
    _, nfev_cv = fit_model(psi_train[:40], y_tr[:40], (1, 1, 0, 0, 0, 0, 0, 0), p0, maxiter=50, readout="all_z")
    t_fold_50 = time.time() - t0
    print(f"4. Single CV fold (maxiter=50): {t_fold_50:.4f} s (nfev={nfev_cv})")

    # Unit 5: Matched-Compute Random Search for budget k=4 (26 masks x 5 folds = 130 fits)
    t0 = time.time()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for mask_cand in [(1,1,1,1,0,0,0,0), (1,0,1,0,1,0,1,0)]: # test 2 masks
        for tr_i, val_i in skf.split(X_tr_enc, y_tr):
            _ = fit_model(psi_train[tr_i], y_tr[tr_i], mask_cand, p0, maxiter=50, readout="all_z")
    t_2masks_cv = time.time() - t0
    t_per_mask_cv = t_2masks_cv / 2.0
    print(f"5. 5-fold CV evaluation of 1 candidate mask: {t_per_mask_cv:.3f} s")

    print("\n" + "-" * 70)
    print("TOTAL COMPUTE ESTIMATE FOR PHASE 4C (10 seeds, 3 datasets, 4 parallel workers):")
    print("-" * 70)
    
    # Task 1: Full Ring @ 250, 500, 1000 evals (10 seeds x 3 datasets = 30 runs each)
    # Total runs = 90 runs
    total_ring_time = 30 * (t_ring_250 + t_ring_500 + t_ring_1000) / 4.0
    print(f"  - Full Ring suite (250, 500, 1000 evals, 90 fits): {total_ring_time:.1f} s (~{total_ring_time/60:.1f} min)")

    # Task 2: Matched-Compute Random Search (CV-based):
    # For k in {2..7}: total candidate masks across k = 15+21+26+30+33+35 = 160 masks x 5 folds = 800 fits per seed-dataset.
    # Across 30 seed-datasets: 30 * 160 * t_per_mask_cv / 4.0
    total_rand_cv_time = 30 * 160 * t_per_mask_cv / 4.0
    print(f"  - Matched-Compute Random Search (5-fold CV, 30 seed-datasets): {total_rand_cv_time:.1f} s (~{total_rand_cv_time/60:.1f} min)")

    # Task 3: 500-Eval Greedy variant (e.g. 10 evals per fold x 5 folds = 50 evals per edge test):
    # Total time is approx 20% of full greedy: ~60 s
    total_greedy_500_time = 60.0
    print(f"  - Fast 500-Eval Greedy variant: {total_greedy_500_time:.1f} s (~{total_greedy_500_time/60:.1f} min)")

    total_est = total_ring_time + total_rand_cv_time + total_greedy_500_time
    print(f"\n>>> Total estimated Phase 4C execution time across 4 workers: {total_est:.1f} s ({total_est/60:.2f} minutes) <<<")
    print("=" * 70)

if __name__ == "__main__":
    time_units()
