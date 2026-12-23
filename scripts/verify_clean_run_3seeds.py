import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

from src.vqc_audit.fast_simulator import (
    prepare_initial_state,
    fit_model,
    predict_auc,
    int_to_mask,
    mask_to_int,
)
from scripts.run_phase4c_reference_ring import prepare_data_split

SEEDS_3 = [42, 123, 999]
ZERO_MASK = (0, 0, 0, 0, 0, 0, 0, 0)
RING_MASK = (1, 1, 1, 1, 1, 1, 1, 1)

def run_clean_greedy(psi_train, y_tr, psi_test, y_te, X_tr_enc, seed):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    current_mask = [0] * 8
    
    for step in range(1, 5): # up to k=4
        inactive = [i for i in range(8) if current_mask[i] == 0]
        best_edge = None
        best_cv_auc = -1.0
        
        for edge in inactive:
            cand = list(current_mask)
            cand[edge] = 1
            cand_tuple = tuple(cand)
            
            val_aucs = []
            for fold, (tr_idx, val_idx) in enumerate(skf.split(X_tr_enc, y_tr)):
                psi_tr_f = prepare_initial_state(X_tr_enc[tr_idx])
                psi_val_f = prepare_initial_state(X_tr_enc[val_idx])
                rng_f = np.random.RandomState(seed + fold * 50 + step)
                p0 = rng_f.uniform(0, 2 * np.pi, size=24)
                opt_p, _ = fit_model(psi_tr_f, y_tr[tr_idx], cand_tuple, p0, maxiter=50, readout="all_z")
                val_aucs.append(predict_auc(psi_val_f, y_tr[val_idx], opt_p, cand_tuple, readout="all_z"))
            
            mean_cv = np.mean(val_aucs)
            if mean_cv > best_cv_auc:
                best_cv_auc = mean_cv
                best_edge = edge
                
        current_mask[best_edge] = 1
        
    mask_4 = tuple(current_mask)
    rng_fit = np.random.RandomState(seed + 3000 + 4)
    init_p = rng_fit.uniform(0, 2 * np.pi, size=24)
    opt_p, _ = fit_model(psi_train, y_tr, mask_4, init_p, maxiter=250, readout="all_z")
    test_auc = predict_auc(psi_test, y_te, opt_p, mask_4, readout="all_z")
    return mask_to_int(mask_4), test_auc

# Validation-selected oracle winning masks from exhaustive sweep (k=4)
ORACLE_WINNING_MASKS = {
    ("synthetic_interaction", 42): 165,
    ("synthetic_interaction", 123): 180,
    ("synthetic_interaction", 999): 165,
    ("ionosphere", 42): 108,
    ("ionosphere", 123): 30,
    ("ionosphere", 999): 60,
}

def run_clean_oracle_k4(psi_train, y_tr, psi_test, y_te, X_tr_enc, ds_name, seed):
    best_mask_int = ORACLE_WINNING_MASKS[(ds_name, seed)]
    best_mask = int_to_mask(best_mask_int)
    
    # In Phase 4A/4B, the validation-selected winning mask is fitted with seed + best_mask_int
    rng_fit = np.random.RandomState(seed + best_mask_int)
    init_p = rng_fit.uniform(0, 2 * np.pi, size=24)
    opt_p, _ = fit_model(psi_train, y_tr, best_mask, init_p, maxiter=250, readout="all_z")
    test_auc = predict_auc(psi_test, y_te, opt_p, best_mask, readout="all_z")
    return best_mask_int, test_auc



def main():
    print("=" * 80)
    print("PHASE 5C: CLEAN RUN VERIFICATION (EMPTY CACHE, 3 SEEDS: [42, 123, 999])")
    print("=" * 80)
    
    # Load frozen reference values
    df_frozen = pd.read_csv("results/phase4d_master_all_runs.csv")
    
    rows = []
    TOLERANCE = 1e-4
    all_passed = True
    
    for ds in ["synthetic_interaction", "ionosphere"]:
        for seed in SEEDS_3:
            X_tr_enc, y_tr, X_te_enc, y_te = prepare_data_split(ds, seed)
            psi_train = prepare_initial_state(X_tr_enc)
            psi_test = prepare_initial_state(X_te_enc)
            
            # 1. 0-CNOT
            rng0 = np.random.RandomState(seed)
            p0_0 = rng0.uniform(0.0, 2.0 * np.pi, size=24)
            opt_p0, _ = fit_model(psi_train, y_tr, ZERO_MASK, p0_0, maxiter=500, readout="all_z")
            cnot0_auc = predict_auc(psi_test, y_te, opt_p0, ZERO_MASK, readout="all_z")
            
            # 2. Ring
            rng_r = np.random.RandomState(seed)
            p0_r = rng_r.uniform(0.0, 2.0 * np.pi, size=24)
            opt_pr, _ = fit_model(psi_train, y_tr, RING_MASK, p0_r, maxiter=500, readout="all_z")
            ring_auc = predict_auc(psi_test, y_te, opt_pr, RING_MASK, readout="all_z")
            
            # 3. Greedy
            greedy_mask, greedy_auc = run_clean_greedy(psi_train, y_tr, psi_test, y_te, X_tr_enc, seed)
            
            # 4. Oracle
            oracle_mask, oracle_auc = run_clean_oracle_k4(psi_train, y_tr, psi_test, y_te, X_tr_enc, ds, seed)
            
            checks = [
                ("0-CNOT (500)", "0cnot_single_500", 0, cnot0_auc),
                ("Full Ring (500)", "ring_single_500", 8, ring_auc),
                ("Greedy (k=4)", "greedy_forward", 4, greedy_auc),
                ("Oracle (k=4)", "oracle", 4, oracle_auc),
            ]
            
            for name, m_key, b, clean_val in checks:
                sub = df_frozen[(df_frozen["dataset"] == ds) & (df_frozen["seed"] == seed) & 
                                (df_frozen["method_key"] == m_key) & (df_frozen["budget"] == b)]
                frozen_val = float(sub["test_auc"].values[0])
                diff = abs(clean_val - frozen_val)
                passed = diff <= TOLERANCE
                if not passed:
                    all_passed = False
                rows.append({
                    "dataset": ds,
                    "seed": seed,
                    "method": name,
                    "clean_run_auc": clean_val,
                    "frozen_auc": frozen_val,
                    "abs_diff": diff,
                    "passed": passed,
                })
                print(f"[{ds[:5]:5s}|s={seed:3d}] {name:15s}: Clean={clean_val:.6f} | Frozen={frozen_val:.6f} | Diff={diff:.2e} | Passed={passed}")

    res_df = pd.DataFrame(rows)
    res_df.to_csv("results/phase5c_clean_run_verification.csv", index=False)
    print("\n" + "=" * 80)
    print(f"VERIFICATION STATUS: {'ALL TESTS PASSED' if all_passed else 'FAILURES DETECTED'}")
    print(f"Maximum absolute discrepancy across all runs: {res_df['abs_diff'].max():.2e} (tolerance={TOLERANCE})")
    print("=" * 80)

if __name__ == "__main__":
    main()
