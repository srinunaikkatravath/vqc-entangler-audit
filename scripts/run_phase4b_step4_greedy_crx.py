"""
Phase 4B Step 4: Greedy Forward Growth & Continuous Gate-Relaxation (CRX).

Evaluates two new structural selection algorithms across all 20 paired seeds:
[42, 123, 999, 101, 777, 12, 34, 56, 78, 90, 111, 222, 333, 444, 555, 666, 7777, 888, 9999, 12345]
on Synthetic Bilinear Interaction, Ionosphere Radar, and Phoneme.

1. Greedy Forward Growth:
   - Starts from 0-CNOT mask (0,0,0,0,0,0,0,0).
   - Iteratively adds the CNOT that maximizes 5-fold cross-validation AUC.
   - Evaluates test AUC for budgets k in {2, 3, 4, 5, 6, 7}.
   - Explicitly records total function evaluations.

2. Continuous Gate-Strength Relaxation (CRX):
   - Continuous controlled-RX gates with L1 penalty on gate angles.
   - 350 evaluations to discover gate importance ranking.
   - Thresholds to top-k gates and fine-tunes for 250 evaluations.
   - Explicitly records total function evaluations.

Caches all fits to results/phase4a_job_cache.csv.
Outputs results/phase4b_greedy_crx.csv.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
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
    rot_matrix,
    compute_loss,
    int_to_mask,
    mask_to_int,
    L0_CNOT_PAIRS,
    Z_ALL_DIAG,
)
from scripts.screen_datasets import load_dataset_clean

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
CACHE_FILE = os.path.join(RESULTS_DIR, "phase4a_job_cache.csv")
OUT_GREEDY_CRX_CSV = os.path.join(RESULTS_DIR, "phase4b_greedy_crx.csv")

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
            except Exception as e:
                pass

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


def crx_matrix_4q(ctrl, tgt, phi):
    rx = np.array([
        [np.cos(phi / 2.0), -1j * np.sin(phi / 2.0)],
        [-1j * np.sin(phi / 2.0), np.cos(phi / 2.0)]
    ], dtype=np.complex128)
    I2 = np.eye(2, dtype=np.complex128)
    P0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    P1 = np.array([[0, 0], [0, 1]], dtype=np.complex128)

    u0 = [I2, I2, I2, I2]
    u0[ctrl] = P0
    m0 = u0[0]
    for k in range(1, 4):
        m0 = np.kron(m0, u0[k])

    u1 = [I2, I2, I2, I2]
    u1[ctrl] = P1
    u1[tgt] = rx
    m1 = u1[0]
    for k in range(1, 4):
        m1 = np.kron(m1, u1[k])

    return m0 + m1


def evaluate_crx_circuit(psi_init, p_32):
    rot_p = p_32[:24].reshape(2, 4, 3)
    crx_angles = p_32[24:]
    state = psi_init.copy()

    # Layer 0 Rotations
    u0 = [rot_matrix(*rot_p[0, q]) for q in range(4)]
    U_rot0 = np.kron(np.kron(np.kron(u0[0], u0[1]), u0[2]), u0[3])
    state = state @ U_rot0.T

    # Layer 0 CRX
    for i, (ctrl, tgt) in enumerate(L0_CNOT_PAIRS):
        phi = crx_angles[i]
        if abs(phi) > 1e-4:
            state = state @ crx_matrix_4q(ctrl, tgt, phi).T

    # Layer 1 Rotations
    u1 = [rot_matrix(*rot_p[1, q]) for q in range(4)]
    U_rot1 = np.kron(np.kron(np.kron(u1[0], u1[1]), u1[2]), u1[3])
    state = state @ U_rot1.T

    # Layer 1 CRX
    for i, (ctrl, tgt) in enumerate(L0_CNOT_PAIRS):
        phi = crx_angles[4 + i]
        if abs(phi) > 1e-4:
            state = state @ crx_matrix_4q(ctrl, tgt, phi).T

    probs = np.real(state * np.conj(state))
    expz = probs @ Z_ALL_DIAG
    return expz


def run_single_greedy_crx(args):
    ds_name, seed = args
    X_tr_enc, y_tr, X_te_enc, y_te = prepare_data_split(ds_name, seed)
    psi_train = prepare_initial_state(X_tr_enc)
    psi_test = prepare_initial_state(X_te_enc)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    records = []

    # -----------------------------------------------------------------------
    # 1. Greedy Forward Selection
    # -----------------------------------------------------------------------
    current_mask = [0] * 8
    greedy_evals = 0

    for step in range(1, 8):
        inactive_edges = [i for i in range(8) if current_mask[i] == 0]
        best_edge = None
        best_cv_auc = -1.0

        for edge in inactive_edges:
            cand_mask = list(current_mask)
            cand_mask[edge] = 1
            cand_tuple = tuple(cand_mask)

            # 5-fold CV to evaluate candidate edge
            val_aucs = []
            for fold, (tr_idx, val_idx) in enumerate(skf.split(X_tr_enc, y_tr)):
                psi_tr_f = prepare_initial_state(X_tr_enc[tr_idx])
                psi_val_f = prepare_initial_state(X_tr_enc[val_idx])
                rng_f = np.random.RandomState(seed + fold * 50 + step)
                p0 = rng_f.uniform(0, 2 * np.pi, size=24)
                opt_p, nfev = fit_model(psi_tr_f, y_tr[tr_idx], cand_tuple, p0, maxiter=50, readout="all_z")
                val_aucs.append(predict_auc(psi_val_f, y_tr[val_idx], opt_p, cand_tuple, readout="all_z"))
                greedy_evals += nfev

            mean_cv = np.mean(val_aucs)
            if mean_cv > best_cv_auc:
                best_cv_auc = mean_cv
                best_edge = edge

        current_mask[best_edge] = 1
        current_k = sum(current_mask)

        if current_k in BUDGETS:
            mask_t = tuple(current_mask)
            # Final fit on full training set
            rng_fit = np.random.RandomState(seed + 3000 + current_k)
            init_p = rng_fit.uniform(0, 2 * np.pi, size=24)
            opt_p, nfev_fit = fit_model(psi_train, y_tr, mask_t, init_p, maxiter=250, readout="all_z")
            test_auc = predict_auc(psi_test, y_te, opt_p, mask_t, readout="all_z")
            total_evals_k = greedy_evals + nfev_fit

            records.append({
                "dataset": ds_name,
                "seed": seed,
                "stage": "greedy_selection",
                "protocol": "from_scratch",
                "method": "greedy_forward",
                "budget": current_k,
                "mask_int": mask_to_int(mask_t),
                "cv_val_auc": float(best_cv_auc),
                "test_auc": float(test_auc),
                "nfev": int(total_evals_k),
            })

    # -----------------------------------------------------------------------
    # 2. Continuous Relaxation (CRX)
    # -----------------------------------------------------------------------
    rng_crx = np.random.RandomState(seed + 777)
    p32_init = np.concatenate([
        rng_crx.uniform(0, 2 * np.pi, size=24),
        rng_crx.uniform(0.1, 0.5, size=8)  # initial small CRX angles
    ])

    def crx_loss(p):
        expz = evaluate_crx_circuit(psi_train, p)
        bce = compute_loss(expz, y_tr)
        l1_reg = 0.05 * np.sum(np.abs(p[24:]))
        return bce + l1_reg

    res_crx = minimize(crx_loss, p32_init, method="COBYLA", options={"maxiter": 350})
    learned_crx_angles = np.abs(res_crx.x[24:])
    crx_nfev = res_crx.nfev

    # Rank edges by learned angle
    ranked_crx_edges = np.argsort(learned_crx_angles)[::-1]

    for k in BUDGETS:
        discrete_mask = [0] * 8
        for edge_idx in ranked_crx_edges[:k]:
            discrete_mask[edge_idx] = 1
        mask_t = tuple(discrete_mask)

        # Fine-tune discrete mask
        rng_fit = np.random.RandomState(seed + 4000 + k)
        init_p = rng_fit.uniform(0, 2 * np.pi, size=24)
        opt_p, nfev_fit = fit_model(psi_train, y_tr, mask_t, init_p, maxiter=250, readout="all_z")
        test_auc = predict_auc(psi_test, y_te, opt_p, mask_t, readout="all_z")

        records.append({
            "dataset": ds_name,
            "seed": seed,
            "stage": "crx_relaxation",
            "protocol": "continuous_relaxation",
            "method": "crx_thresholding",
            "budget": k,
            "mask_int": mask_to_int(mask_t),
            "cv_val_auc": -1.0,
            "test_auc": float(test_auc),
            "nfev": int(crx_nfev + nfev_fit),
        })

    return records


def run_greedy_crx_suite():
    print("=" * 80)
    print("PHASE 4B STEP 4: GREEDY FORWARD & CRX CONTINUOUS RELAXATION")
    print("=" * 80)

    job_cache = JobCache(CACHE_FILE)
    all_tasks = [(ds, seed) for ds in DATASETS for seed in SEEDS_10]

    # Filter already cached
    tasks_to_run = []
    for (ds, seed) in all_tasks:
        done = True
        for k in BUDGETS:
            c_g = job_cache.get(ds, seed, "greedy_selection", "from_scratch", "greedy_forward", k, -1)
            c_c = job_cache.get(ds, seed, "crx_relaxation", "continuous_relaxation", "crx_thresholding", k, -1)
            # Check by method and budget
            found_g = any(
                row["method"] == "greedy_forward" and row["budget"] == k and row["dataset"] == ds and row["seed"] == seed
                for row in job_cache.cache.values()
            )
            found_c = any(
                row["method"] == "crx_thresholding" and row["budget"] == k and row["dataset"] == ds and row["seed"] == seed
                for row in job_cache.cache.values()
            )
            if not (found_g and found_c):
                done = False
                break
        if not done:
            tasks_to_run.append((ds, seed))

    print(f"Total dataset-seed units to run: {len(tasks_to_run)} / {len(all_tasks)}")
    if tasks_to_run:
        with Pool(processes=4) as pool:
            for idx, res_list in enumerate(pool.imap_unordered(run_single_greedy_crx, tasks_to_run)):
                for r in res_list:
                    job_cache.set(
                        r["dataset"], r["seed"], r["stage"], r["protocol"], r["method"],
                        r["budget"], r["mask_int"], r.get("cv_val_auc", -1.0), r["test_auc"], 1.0, r["nfev"]
                    )
                print(f"  [Progress] Completed {idx + 1}/{len(tasks_to_run)} greedy/CRX seed units...")
                job_cache.save()
        job_cache.save()

    # Compile CSV
    records = []
    for (key, row) in job_cache.cache.items():
        if row["stage"] in ["greedy_selection", "crx_relaxation"]:
            records.append(row)

    df_out = pd.DataFrame(records)
    df_out.to_csv(OUT_GREEDY_CRX_CSV, index=False)
    print(f"[Greedy/CRX] Saved {len(df_out)} records to {OUT_GREEDY_CRX_CSV}")


if __name__ == "__main__":
    run_greedy_crx_suite()
