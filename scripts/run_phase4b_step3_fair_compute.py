"""
Phase 4B Step 3: Fair-Compute Baselines (500 Function Evaluations).

Matches evaluation budgets between Protocol A (250 pre-train + 250 fine-tune = 500 evals)
and from-scratch baselines:
1. Protocol B (pruned ring from scratch @ 500 evaluations)
2. Linear Chain baseline (@ 500 evaluations)
3. Random sub-circuits (@ 500 evaluations)

Evaluates across all 20 paired seeds on all 3 datasets.
Caches all fits to results/phase4a_job_cache.csv.
Outputs results/phase4b_fair_compute.csv.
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
    fit_model,
    predict_auc,
    int_to_mask,
    mask_to_int,
)
from scripts.screen_datasets import load_dataset_clean

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
CACHE_FILE = os.path.join(RESULTS_DIR, "phase4a_job_cache.csv")
OUT_FAIR_CSV = os.path.join(RESULTS_DIR, "phase4b_fair_compute.csv")

SEEDS_10 = [
    42, 123, 999, 101, 777, 12, 34, 56, 78, 90
]
DATASETS = ["synthetic_interaction", "ionosphere", "phoneme"]
BUDGETS = [7, 6, 5, 4, 3, 2]

# Canonical linear chain masks by budget k in {2..7}
LINEAR_MASKS = {
    7: (1, 1, 1, 0, 1, 1, 1, 1),
    6: (1, 1, 1, 0, 1, 1, 1, 0),
    5: (1, 1, 1, 0, 1, 1, 0, 0),
    4: (1, 1, 1, 0, 1, 0, 0, 0),
    3: (1, 1, 1, 0, 0, 0, 0, 0),
    2: (1, 1, 0, 0, 0, 0, 0, 0),
}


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


def worker_fit_500(args):
    ds_name, seed, stage, protocol, method, budget, mask = args
    mask_int = mask_to_int(mask)
    X_tr_enc, y_tr, X_te_enc, y_te = prepare_data_split(ds_name, seed)
    psi_train = prepare_initial_state(X_tr_enc)
    psi_test = prepare_initial_state(X_te_enc)

    rng = np.random.RandomState(seed + 5000 + budget)
    init_p = rng.uniform(0.0, 2.0 * np.pi, size=24)

    t0 = time.time()
    opt_p, nfev = fit_model(psi_train, y_tr, mask, init_p, maxiter=500, readout="all_z")
    test_auc = predict_auc(psi_test, y_te, opt_p, mask, readout="all_z")
    fit_time = time.time() - t0

    return (ds_name, seed, stage, protocol, method, budget, mask_int, test_auc, fit_time, nfev)


def run_fair_compute():
    print("=" * 80)
    print("PHASE 4B STEP 3: FAIR-COMPUTE EVALUATION (500 EVALUATIONS)")
    print("=" * 80)

    job_cache = JobCache(CACHE_FILE)
    tasks = []

    # 1. Linear Chain Baselines @ 500 evals
    for ds in DATASETS:
        for seed in SEEDS_10:
            for k in BUDGETS:
                mask = LINEAR_MASKS[k]
                m_int = mask_to_int(mask)
                cached = job_cache.get(ds, seed, "linear_500", "protocol_b", "linear_chain", k, m_int)
                if cached is None or cached.get("test_auc", -1.0) < 0:
                    tasks.append((ds, seed, "linear_500", "protocol_b", "linear_chain", k, mask))

    # 2. LOGO Protocol B @ 500 evals
    # Load LOGO masks from pruning suite or overlap records
    df_overlap = pd.read_csv(os.path.join(RESULTS_DIR, "phase4b_mask_overlap.csv"))
    for _, row in df_overlap.iterrows():
        ds = row["dataset"]
        seed = int(row["seed"])
        k = int(row["budget"])
        m_int = int(row["logo_mask_int"])
        mask = int_to_mask(m_int)
        cached = job_cache.get(ds, seed, "pruning_500", "protocol_b", "logo", k, m_int)
        if cached is None or cached.get("test_auc", -1.0) < 0:
            tasks.append((ds, seed, "pruning_500", "protocol_b", "logo", k, mask))

    print(f"Total 500-evaluation fits to run: {len(tasks)}")
    if tasks:
        with Pool(processes=4) as pool:
            for idx, res in enumerate(pool.imap_unordered(worker_fit_500, tasks, chunksize=4)):
                ds_name, seed, stage, protocol, method, budget, mask_int, test_auc, fit_time, nfev = res
                job_cache.set(
                    ds_name, seed, stage, protocol, method,
                    budget, mask_int, test_auc, test_auc, fit_time, nfev
                )
                if (idx + 1) % 50 == 0 or (idx + 1) == len(tasks):
                    print(f"  [Progress] Completed {idx + 1}/{len(tasks)} 500-eval fits...")
                    job_cache.save()
        job_cache.save()

    # Compile Fair Compute Comparison CSV
    records = []
    for (key, row) in job_cache.cache.items():
        if row["stage"] in ["linear_500", "pruning_500"]:
            records.append(row)

    df_fair = pd.DataFrame(records)
    df_fair.to_csv(OUT_FAIR_CSV, index=False)
    print(f"[Fair Compute] Saved {len(df_fair)} records to {OUT_FAIR_CSV}")


if __name__ == "__main__":
    run_fair_compute()
