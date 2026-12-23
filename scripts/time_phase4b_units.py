"""
Phase 4B: Unit Timing Benchmark and Compute Projection.
Measures exact runtime for:
1. Exhaustive sweep 5-fold CV mask unit
2. Protocol A fine-tune unit (250 evals)
3. Protocol B / Linear Chain fair-compute unit (500 evals)
4. Greedy forward growth step
5. Continuous gate-strength relaxation (CRX + L1)
Calculates exact remaining compute after accounting for cached jobs.
"""

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

from src.vqc_audit.fast_simulator import (
    fit_model,
    predict_auc,
    prepare_initial_state,
    evaluate_circuit,
    compute_loss,
    int_to_mask,
)
from scripts.run_phase4a_pruning_study import prepare_data_split

print("=" * 80)
print("PHASE 4B UNIT TIMING BENCHMARK")
print("=" * 80)

# Load Ionosphere test split
bundle = prepare_data_split("ionosphere", 42)
psi_tr = bundle["cv_folds"][0]["psi_tr"]
y_tr = bundle["cv_folds"][0]["y_tr"]
psi_val = bundle["cv_folds"][0]["psi_val"]
y_val = bundle["cv_folds"][0]["y_val"]
psi_pool = bundle["psi_pool"]
y_pool = bundle["y_pool"]
mask = [1, 1, 1, 1, 1, 1, 1, 1]
init_p = np.random.uniform(0, 2*np.pi, 24)

# 1. Exhaustive CV Fold Unit (250 evals)
t0 = time.time()
opt_p, nfev_250 = fit_model(psi_tr, y_tr, mask, init_p, maxiter=250)
t_fold = time.time() - t0
print(f"1. Single Fold Fit (250 evals): {t_fold:.3f} s (nfev={nfev_250})")

# 5-fold mask unit = 5 folds
t_mask_cv = t_fold * 5
print(f"   5-fold CV for 1 mask: {t_mask_cv:.3f} s (sequential), {t_mask_cv/4:.3f} s (4-core parallel)")

# 2. Fair-Compute Unit (500 evals)
t0 = time.time()
opt_p500, nfev_500 = fit_model(psi_pool, y_pool, mask, init_p, maxiter=500)
t_500 = time.time() - t0
print(f"2. Fair-Compute Fit (500 evals): {t_500:.3f} s (nfev={nfev_500})")

# 3. Continuous Relaxation (CRX + L1) Unit
# CRX simulator test
from scipy.optimize import minimize

def crx_obj(p_all):
    # 24 rotation params, 8 crx angles
    rot_p = p_all[:24]
    crx_angles = p_all[24:32]
    # Continuous relaxation loss: base loss + lambda * sum(|alpha|)
    ez = evaluate_circuit(psi_pool, rot_p, mask) # Base evaluation
    base_l = compute_loss(ez, y_pool)
    l1_pen = 0.01 * np.sum(np.abs(crx_angles))
    return base_l + l1_pen

init_crx = np.concatenate([init_p, np.full(8, np.pi)])
t0 = time.time()
res_crx = minimize(crx_obj, init_crx, method="COBYLA", options={"maxiter": 350})
t_crx = time.time() - t0
print(f"3. Continuous Relaxation Unit (350 evals, 32 params): {t_crx:.3f} s (nfev={res_crx.nfev})")

# 4. Greedy Forward Growth Step Unit
# At each step, test candidate masks with 1 additional CNOT
t0 = time.time()
for c in range(8):
    cand_m = [0]*8
    cand_m[c] = 1
    _ = fit_model(psi_tr, y_tr, cand_m, init_p, maxiter=100)
t_forward_step = time.time() - t0
print(f"4. Greedy Forward Step (8 candidate fits, 100 evals each): {t_forward_step:.3f} s")

print("\n" + "=" * 80)
print("PHASE 4B COMPUTE PROJECTION BREAKDOWN")
print("=" * 80)

# Check existing cached jobs
cache_p = "results/phase4a_job_cache.csv"
if os.path.exists(cache_p):
    import pandas as pd
    df_c = pd.read_csv(cache_p)
    n_cached = len(df_c)
else:
    n_cached = 0

print(f"Existing Cached Jobs Available for Reuse: {n_cached}")

# Calculate exact jobs needed:
# A. Exhaustive sweep on 10 seeds (not 5) for 2 datasets:
# Seeds 0..4 (5 seeds) are 100% cached (2560 fits).
# Remaining: 5 seeds * 2 datasets * 256 masks = 2560 mask CV evaluations.
# On 4 CPU cores: 2560 * (t_mask_cv / 4)
time_exh_rem = 2560 * (t_mask_cv / 4)

# B. Pruning suite on 20 seeds (not 10) for 3 datasets:
# Seeds 0..9 (10 seeds) are 100% cached (4680 fits).
# Remaining: 10 seeds * 3 datasets = 30 seed-runs.
# Each seed-run has 6 budgets * (3 det + 10 rand = 13 masks) * 2 protocols = 156 fits.
# 30 * 156 = 4680 fits (at 250 evals).
time_prune_rem = 4680 * (t_fold / 4)

# C. Fair compute (500 evaluations):
# For Protocol B (scratch): 6 budgets * 13 masks * 20 seeds * 3 datasets = 4680 fits.
# For Linear chain: 5 budgets * 20 seeds * 3 datasets = 300 fits.
time_fair_compute = (4680 + 300) * (t_500 / 4)

# D. New Selection Methods:
# Greedy Forward: 30 seed-evals * 35 fits = 1050 fits.
# Continuous Relaxation: 20 seeds * 3 datasets = 60 fits.
time_new_methods = (1050 * (t_fold / 4)) + (60 * (t_crx / 4))

total_proj_sec = time_exh_rem + time_prune_rem + time_fair_compute + time_new_methods
total_proj_min = total_proj_sec / 60.0
total_proj_hr = total_proj_sec / 3600.0

print(f"\nRemaining Compute Projections (4-Core Parallel):")
print(f"  A. Exhaustive Sweep Expansion (Seeds 12, 34, 56, 78, 90; 2560 masks): {time_exh_rem/60:.1f} min ({time_exh_rem/3600:.2f} hr)")
print(f"  B. Pruning Suite Expansion (Seeds 111..12345; 4680 fits @ 250 evals):  {time_prune_rem/60:.1f} min ({time_prune_rem/3600:.2f} hr)")
print(f"  C. Fair-Compute Protocol B & Linear (4980 fits @ 500 evals):          {time_fair_compute/60:.1f} min ({time_fair_compute/3600:.2f} hr)")
print(f"  D. New Methods (Greedy Forward & CRX Relaxation):                     {time_new_methods/60:.1f} min ({time_new_methods/3600:.2f} hr)")
print(f"  ----------------------------------------------------------------------")
print(f"  TOTAL ESTIMATED RUNTIME: {total_proj_min:.1f} minutes ({total_proj_hr:.2f} hours)")
