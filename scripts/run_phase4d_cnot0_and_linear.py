"""
Phase 4D Baseline Suite:
Evaluates across 10 paired seeds [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]:
1. 0-CNOT (Single-Encoding, All-Z Readout) at 250, 500, 1000 evals
2. 0-CNOT (Data Re-uploading, All-Z Readout) at 250, 500, 1000 evals
3. 0-CNOT (Single-Encoding, Single Z0 Readout) at 500 evals
4. 0-CNOT (Data Re-uploading, Single Z0 Readout) at 500 evals
5. Canonical 6-CNOT Linear Chain (Single-Encoding, All-Z Readout) at 250, 500, 1000 evals

Outputs: results/phase4d_cnot0_and_linear.csv
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from multiprocessing import Pool
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

from src.vqc_audit.fast_simulator import (
    prepare_initial_state,
    evaluate_circuit,
    fit_model,
    predict_auc,
    rot_matrix,
    compute_loss,
    Z_ALL_DIAG,
    Z_0_DIAG,
)
from scripts.run_phase4c_reference_ring import prepare_data_split, evaluate_reuploading_circuit

SEEDS_10 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]
DATASETS = ["synthetic_interaction", "ionosphere", "phoneme"]
EVAL_BUDGETS = [250, 500, 1000]
CANONICAL_LINEAR_MASK = (1, 1, 1, 0, 1, 1, 1, 0) # 6 CNOTs, open boundary
ZERO_MASK = (0, 0, 0, 0, 0, 0, 0, 0)


def evaluate_reuploading_0cnot(X_enc, params_flat, readout="all_z"):
    """0-CNOT re-uploading circuit."""
    N = len(X_enc)
    p = params_flat.reshape(3, 4, 3)
    c = np.cos(X_enc / 2.0)
    s = np.sin(X_enc / 2.0)

    # Initial state
    psi = prepare_initial_state(X_enc)

    # Layer 0 Rotations
    u0 = [rot_matrix(*p[0, q]) for q in range(4)]
    U0 = np.kron(np.kron(np.kron(u0[0], u0[1]), u0[2]), u0[3])
    psi = psi @ U0.T

    # Layer 1 Encoding
    for q in range(4):
        shape_q = [N, 2, 2, 2, 2]
        psi_t = psi.reshape(shape_q)
        cq = c[:, q, None, None, None]
        sq = s[:, q, None, None, None]
        if q == 0:
            psi_0 = cq * psi_t[:, 0, :, :, :] - sq * psi_t[:, 1, :, :, :]
            psi_1 = sq * psi_t[:, 0, :, :, :] + cq * psi_t[:, 1, :, :, :]
            psi = np.stack([psi_0, psi_1], axis=1).reshape(N, 16)
        elif q == 1:
            psi_0 = cq * psi_t[:, :, 0, :, :] - sq * psi_t[:, :, 1, :, :]
            psi_1 = sq * psi_t[:, :, 0, :, :] + cq * psi_t[:, :, 1, :, :]
            psi = np.stack([psi_0, psi_1], axis=2).reshape(N, 16)
        elif q == 2:
            psi_0 = cq * psi_t[:, :, :, 0, :] - sq * psi_t[:, :, :, 1, :]
            psi_1 = sq * psi_t[:, :, :, 0, :] + cq * psi_t[:, :, :, 1, :]
            psi = np.stack([psi_0, psi_1], axis=3).reshape(N, 16)
        elif q == 3:
            psi_0 = cq * psi_t[:, :, :, :, 0] - sq * psi_t[:, :, :, :, 1]
            psi_1 = sq * psi_t[:, :, :, :, 0] + cq * psi_t[:, :, :, :, 1]
            psi = np.stack([psi_0, psi_1], axis=4).reshape(N, 16)

    # Layer 1 Rotations (no CNOTs)
    u1 = [rot_matrix(*p[1, q]) for q in range(4)]
    U1 = np.kron(np.kron(np.kron(u1[0], u1[1]), u1[2]), u1[3])
    psi = psi @ U1.T

    # Layer 2 Final Rotations
    u2 = [rot_matrix(*p[2, q]) for q in range(4)]
    U2 = np.kron(np.kron(np.kron(u2[0], u2[1]), u2[2]), u2[3])
    psi = psi @ U2.T

    probs = np.real(psi * np.conj(psi))
    diag = Z_ALL_DIAG if readout == "all_z" else Z_0_DIAG
    return probs @ diag


def worker_eval_baseline(args):
    ds_name, seed, model_type, maxiter, readout = args
    X_tr_enc, y_tr, X_te_enc, y_te = prepare_data_split(ds_name, seed)
    t0 = time.time()

    if model_type == "0cnot_single":
        psi_train = prepare_initial_state(X_tr_enc)
        psi_test = prepare_initial_state(X_te_enc)
        rng = np.random.RandomState(seed)
        p0 = rng.uniform(0.0, 2.0 * np.pi, size=24)
        opt_p, nfev = fit_model(psi_train, y_tr, ZERO_MASK, p0, maxiter=maxiter, readout=readout)
        test_auc = predict_auc(psi_test, y_te, opt_p, ZERO_MASK, readout=readout)
        budget = 0
    elif model_type == "linear_single":
        psi_train = prepare_initial_state(X_tr_enc)
        psi_test = prepare_initial_state(X_te_enc)
        rng = np.random.RandomState(seed)
        p0 = rng.uniform(0.0, 2.0 * np.pi, size=24)
        opt_p, nfev = fit_model(psi_train, y_tr, CANONICAL_LINEAR_MASK, p0, maxiter=maxiter, readout=readout)
        test_auc = predict_auc(psi_test, y_te, opt_p, CANONICAL_LINEAR_MASK, readout=readout)
        budget = 6
    elif model_type == "0cnot_reup":
        from scipy.optimize import minimize
        rng = np.random.RandomState(seed)
        p0 = rng.uniform(0.0, 2.0 * np.pi, size=36)
        def loss_fn(p):
            ez = evaluate_reuploading_0cnot(X_tr_enc, p, readout=readout)
            return compute_loss(ez, y_tr)
        res = minimize(loss_fn, p0, method="COBYLA", options={"maxiter": maxiter})
        opt_p = res.x
        nfev = res.nfev
        ez_te = evaluate_reuploading_0cnot(X_te_enc, opt_p, readout=readout)
        test_auc = roc_auc_score(y_te, -ez_te)
        budget = 0
    else:
        raise ValueError(f"Unknown model_type {model_type}")

    fit_time = time.time() - t0
    return (ds_name, seed, model_type, maxiter, readout, budget, test_auc, fit_time, nfev)


def run_phase4d_baselines():
    tasks = []
    for ds in DATASETS:
        for seed in SEEDS_10:
            # 1. 0-CNOT Single Encoding All-Z @ 250, 500, 1000
            for b in EVAL_BUDGETS:
                tasks.append((ds, seed, "0cnot_single", b, "all_z"))
            # 2. 0-CNOT Re-uploading All-Z @ 250, 500, 1000
            for b in EVAL_BUDGETS:
                tasks.append((ds, seed, "0cnot_reup", b, "all_z"))
            # 3. 0-CNOT Single Z0 @ 500
            tasks.append((ds, seed, "0cnot_single", 500, "single_z0"))
            tasks.append((ds, seed, "0cnot_reup", 500, "single_z0"))
            # 4. Canonical Linear Chain @ 250, 500, 1000
            for b in EVAL_BUDGETS:
                tasks.append((ds, seed, "linear_single", b, "all_z"))

    print(f"Total Phase 4D baseline tasks to run across 4 cores: {len(tasks)}")
    t_start = time.time()
    results = []
    with Pool(processes=4) as pool:
        for idx, res in enumerate(pool.imap_unordered(worker_eval_baseline, tasks, chunksize=4)):
            results.append(res)
            if (idx + 1) % 50 == 0 or (idx + 1) == len(tasks):
                print(f"  Completed {idx+1}/{len(tasks)} tasks in {time.time()-t_start:.1f}s")

    cols = ["dataset", "seed", "model_type", "budget_evals", "readout", "budget", "test_auc", "fit_time", "nfev"]
    df = pd.DataFrame(results, columns=cols)
    out_path = "results/phase4d_cnot0_and_linear.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} records to {out_path} in {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    run_phase4d_baselines()
