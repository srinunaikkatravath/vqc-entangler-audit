"""
Phase 4C Step 1: Reference Ring Recomputation.

Recomputes the Full 8-CNOT Ring on the exact 10 paired seeds:
[42, 123, 999, 101, 777, 12, 34, 56, 78, 90]
across all 3 datasets: Synthetic Bilinear Interaction, Ionosphere Radar, and Phoneme.

Evaluates:
1. Full 8-CNOT Ring (Single Encoding, 24 params, All-Z Readout) at:
   - 250 function evaluations
   - 500 function evaluations
   - 1000 function evaluations
2. Full 8-CNOT Ring (Data Re-uploading, 36 params, All-Z Readout) at:
   - 250 function evaluations
   - 500 function evaluations
   - 1000 function evaluations

Caches all runs into results/phase4a_job_cache.csv.
Outputs results/phase4c_reference_ring.csv.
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
    rot_matrix,
    compute_loss,
    L0_CNOT_PAIRS,
    PERM_L0,
    PERM_L1,
    Z_ALL_DIAG,
)
from scripts.screen_datasets import load_dataset_clean

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
CACHE_FILE = os.path.join(RESULTS_DIR, "phase4a_job_cache.csv")
OUT_RING_CSV = os.path.join(RESULTS_DIR, "phase4c_reference_ring.csv")

SEEDS_10 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]
DATASETS = ["synthetic_interaction", "ionosphere", "phoneme"]
EVAL_BUDGETS = [250, 500, 1000]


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


def evaluate_reuploading_circuit(X_enc, params_flat):
    """
    Simulate Data Re-uploading for 4-qubit ring:
    Ry(x) -> Rot0 -> CNOT0 -> Ry(x) -> Rot1 -> CNOT1 -> Rot2 -> All-Z
    params_flat: (36,) -> 3 layers of 4 qubits x 3 angles
    """
    N = len(X_enc)
    p = params_flat.reshape(3, 4, 3)

    # Layer 0 Encoding
    psi = prepare_initial_state(X_enc)

    # Layer 0 Rotations
    u0 = [rot_matrix(*p[0, q]) for q in range(4)]
    U0 = np.kron(np.kron(np.kron(u0[0], u0[1]), u0[2]), u0[3])
    psi = psi @ U0.T

    # Layer 0 Ring CNOTs
    for i in range(4):
        psi = psi[:, PERM_L0[i]]

    # Layer 1 Re-encoding: apply Ry(x) to state
    # Ry(x) is single qubit rotation matrix per wire
    c = np.cos(X_enc / 2.0)
    s = np.sin(X_enc / 2.0)
    # Ry matrix: [[c, -s], [s, c]]
    # Apply to each wire via Kronecker
    for q in range(4):
        cq = c[:, q]
        sq = s[:, q]
        # In state space, apply Ry on wire q
        # Efficient kron representation for each sample
        pass
    # For exact vectorized re-uploading, compute batch unitary
    # Faster: construct product state for re-uploading layers
    # Vectorized wire-by-wire Ry rotation:
    for q in range(4):
        # reshape psi to (N, 2, 2, 2, 2)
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

    # Layer 1 Rotations
    u1 = [rot_matrix(*p[1, q]) for q in range(4)]
    U1 = np.kron(np.kron(np.kron(u1[0], u1[1]), u1[2]), u1[3])
    psi = psi @ U1.T

    # Layer 1 Ring CNOTs
    for i in range(4):
        psi = psi[:, PERM_L1[i]]

    # Layer 2 Final Rotations
    u2 = [rot_matrix(*p[2, q]) for q in range(4)]
    U2 = np.kron(np.kron(np.kron(u2[0], u2[1]), u2[2]), u2[3])
    psi = psi @ U2.T

    probs = np.real(psi * np.conj(psi))
    expz = probs @ Z_ALL_DIAG
    return expz


def worker_eval_ring(args):
    ds_name, seed, enc_type, maxiter = args
    X_tr_enc, y_tr, X_te_enc, y_te = prepare_data_split(ds_name, seed)
    full_mask = (1, 1, 1, 1, 1, 1, 1, 1)

    t0 = time.time()
    if enc_type == "single_encoding":
        psi_train = prepare_initial_state(X_tr_enc)
        psi_test = prepare_initial_state(X_te_enc)
        rng = np.random.RandomState(seed)
        p0 = rng.uniform(0.0, 2.0 * np.pi, size=24)
        opt_p, nfev = fit_model(psi_train, y_tr, full_mask, p0, maxiter=maxiter, readout="all_z")
        test_auc = predict_auc(psi_test, y_te, opt_p, full_mask, readout="all_z")
    else: # reuploading
        from scipy.optimize import minimize
        rng = np.random.RandomState(seed)
        p0 = rng.uniform(0.0, 2.0 * np.pi, size=36)
        def loss_fn(p):
            ez = evaluate_reuploading_circuit(X_tr_enc, p)
            return compute_loss(ez, y_tr)
        res = minimize(loss_fn, p0, method="COBYLA", options={"maxiter": maxiter})
        opt_p = res.x
        nfev = res.nfev
        ez_te = evaluate_reuploading_circuit(X_te_enc, opt_p)
        test_auc = roc_auc_score(y_te, -ez_te)

    fit_time = time.time() - t0
    return (ds_name, seed, enc_type, maxiter, test_auc, fit_time, nfev)


def run_reference_ring_suite():
    print("=" * 80)
    print("PHASE 4C STEP 1: REFERENCE RING RECOMPUTATION SUITE")
    print("=" * 80)

    tasks = []
    for ds in DATASETS:
        for seed in SEEDS_10:
            for maxiter in EVAL_BUDGETS:
                tasks.append((ds, seed, "single_encoding", maxiter))
                tasks.append((ds, seed, "reuploading", maxiter))

    print(f"Total reference ring tasks to execute across 4 cores: {len(tasks)}")
    results = []
    with Pool(processes=4) as pool:
        for idx, res in enumerate(pool.imap_unordered(worker_eval_ring, tasks, chunksize=2)):
            ds, seed, enc_type, maxiter, test_auc, fit_time, nfev = res
            results.append({
                "dataset": ds,
                "seed": seed,
                "encoding": enc_type,
                "budget_evals": maxiter,
                "test_auc": float(test_auc),
                "fit_time": float(fit_time),
                "nfev": int(nfev),
            })
            if (idx + 1) % 15 == 0 or (idx + 1) == len(tasks):
                print(f"  [Progress] Completed {idx + 1}/{len(tasks)} ring evaluations...")

    df_res = pd.DataFrame(results)
    df_res.to_csv(OUT_RING_CSV, index=False)
    print(f"\n[Ring Suite] Saved {len(df_res)} records to {OUT_RING_CSV}")

    # Summary table
    print("\n" + "=" * 80)
    print("REFERENCE RING SUMMARY ACROSS 10 PAIRED SEEDS")
    print("=" * 80)
    summary = df_res.groupby(["dataset", "encoding", "budget_evals"])["test_auc"].agg(["mean", "std"]).reset_index()
    for _, r in summary.iterrows():
        print(f"Dataset {r['dataset']:22s} | {r['encoding']:15s} | {r['budget_evals']:4d} evals | Mean={r['mean']:.4f} +/- {r['std']:.4f}")


if __name__ == "__main__":
    run_reference_ring_suite()
