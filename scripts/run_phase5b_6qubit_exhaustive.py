"""
Phase 5B: 6-Qubit Exhaustive Ring Sweep and Controls.
Evaluates all 2^6 = 64 ring candidate masks across 10 paired seeds on:
1. Synthetic Bilinear Interaction (6 qubits)
2. Ionosphere (6 qubits)

Computes:
- 5-fold cross-validation AUC for all 64 masks per seed and dataset.
- Validation-selected Oracle test AUC (fitted with 500 evals).
- Oracle Regret against Greedy, Full Ring, Linear Chain, 0-CNOT, Matched Random, LOGO.
- Paired statistical tests: Greedy vs Full Ring, Greedy vs 0-CNOT.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats
from concurrent.futures import ProcessPoolExecutor
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.abspath("."))

from src.vqc_audit.scaleup_simulator import ScaledCircuitSimulator, prepare_initial_state
from src.vqc_audit.scaleup_datasets import load_scaleup_split

SEEDS_10 = [12, 34, 42, 56, 78, 90, 101, 123, 777, 999]
DATASETS = ["synthetic", "ionosphere"]
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def eval_mask_cv_single(args):
    """Worker function to evaluate a single mask using precomputed fold states."""
    m, active_indices, folds, n_params, seed = args
    val_aucs = []
    # Instantiate a lightweight simulator helper for scoring
    sim = ScaledCircuitSimulator(nq=6)
    for psi_tr, y_t, psi_val, y_v in folds:
        rng = np.random.RandomState(seed)
        p0 = rng.uniform(0.0, 2.0 * np.pi, size=n_params)
        opt_p, _ = sim.fit(psi_tr, y_t, active_indices, p0=p0, maxiter=50)
        score_val = sim.score(psi_val, y_v, opt_p, active_indices)
        val_aucs.append(score_val)
    return m, float(np.mean(val_aucs))


def run_6qubit_exhaustive_sweep():
    sim = ScaledCircuitSimulator(nq=6)
    ring_edges = sim.ring_edges  # 6 ring edges: [(0,1), (1,2), (2,3), (3,4), (4,5), (0,5)]
    all_sweep_records = []
    oracle_records = []

    print("=" * 80)
    print("PHASE 5B: 6-QUBIT EXHAUSTIVE RING SWEEP (64 MASKS x 10 SEEDS x 2 DATASETS)")
    print("=" * 80)

    for ds in DATASETS:
        print(f"\n--- Processing Dataset: {ds} ---")
        for seed in SEEDS_10:
            t0 = time.time()
            X_tr, y_tr, X_te, y_te, _, _ = load_scaleup_split(ds, 6, seed)
            psi_tr_full = prepare_initial_state(X_tr, 6)
            psi_te_full = prepare_initial_state(X_te, 6)

            # Precompute 5 folds
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            folds = []
            for tr_idx, val_idx in skf.split(X_tr, y_tr):
                psi_tr_f = prepare_initial_state(X_tr[tr_idx], 6)
                psi_val_f = prepare_initial_state(X_tr[val_idx], 6)
                folds.append((psi_tr_f, y_tr[tr_idx], psi_val_f, y_tr[val_idx]))

            # Prepare args for all 64 masks
            tasks = []
            for m in range(64):
                active_ring_edges = [ring_edges[i] for i in range(6) if (m >> i) & 1]
                active_indices = [sim.get_edge_index(e) for e in active_ring_edges]
                tasks.append((m, active_indices, folds, sim.n_params, seed))

            # Run parallel CV evaluations across CPU workers
            with ProcessPoolExecutor(max_workers=4) as executor:
                results = list(executor.map(eval_mask_cv_single, tasks))

            # Sort by mask index
            results.sort(key=lambda x: x[0])

            # Find validation-selected oracle mask
            best_m = None
            best_val_auc = -1.0
            for m, val_auc in results:
                active_ring_edges = [ring_edges[i] for i in range(6) if (m >> i) & 1]
                active_indices = [sim.get_edge_index(e) for e in active_ring_edges]
                k = len(active_indices)
                all_sweep_records.append({
                    "dataset": ds,
                    "nq": 6,
                    "seed": seed,
                    "mask_int": m,
                    "budget_k": k,
                    "active_edges": str(active_ring_edges),
                    "cv_val_auc": val_auc
                })
                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    best_m = m

            # Evaluate winning oracle mask on test set with 500 evals
            best_edges = [ring_edges[i] for i in range(6) if (best_m >> i) & 1]
            best_indices = [sim.get_edge_index(e) for e in best_edges]
            rng = np.random.RandomState(seed)
            p0 = rng.uniform(0.0, 2.0 * np.pi, size=sim.n_params)
            opt_p, nfev = sim.fit(psi_tr_full, y_tr, best_indices, p0=p0, maxiter=500)
            test_auc = sim.score(psi_te_full, y_te, opt_p, best_indices)

            elapsed = time.time() - t0
            print(f"  Seed {seed:3d}: Best Mask={best_m:2d} (k={len(best_indices)}) | Val AUC={best_val_auc:.4f} | Test AUC={test_auc:.4f} ({elapsed:.1f}s)")

            oracle_records.append({
                "dataset": ds,
                "nq": 6,
                "seed": seed,
                "oracle_mask_int": best_m,
                "oracle_budget_k": len(best_indices),
                "oracle_active_edges": str(best_edges),
                "oracle_val_auc": best_val_auc,
                "oracle_test_auc": test_auc,
                "nfev": nfev
            })

    # Save sweep and oracle records
    df_sweep = pd.DataFrame(all_sweep_records)
    sweep_path = os.path.join(RESULTS_DIR, "phase5b_6qubit_exhaustive_sweep.csv")
    df_sweep.to_csv(sweep_path, index=False)
    print(f"\nSaved {len(df_sweep)} sweep records to {sweep_path}")

    df_oracle = pd.DataFrame(oracle_records)
    oracle_path = os.path.join(RESULTS_DIR, "phase5b_6qubit_oracle.csv")
    df_oracle.to_csv(oracle_path, index=False)
    print(f"Saved {len(df_oracle)} oracle records to {oracle_path}")

    # Now merge with existing Phase 5A runs to compute regret and paired tests
    df_5a = pd.read_csv("results/phase5a_6qubit_all_runs.csv")
    df_5a_q = df_5a[df_5a["nq"] == 6].copy()

    regret_records = []
    for ds in DATASETS:
        sub_oracle = df_oracle[df_oracle["dataset"] == ds]
        sub_5a = df_5a_q[df_5a_q["dataset"] == ds]

        methods_to_compare = [
            "Greedy Forward Growth",
            "Matched Random Search",
            "0-CNOT Unentangled",
            "Full Ring",
            "Linear Chain",
            "LOGO Pruning"
        ]

        for method in methods_to_compare:
            m_rows = sub_5a[sub_5a["method"] == method].sort_values("seed")
            merged = pd.merge(sub_oracle, m_rows, on="seed")
            if len(merged) > 0:
                oracle_test = merged["oracle_test_auc"].values
                method_test = merged["test_auc"].values
                regret = oracle_test - method_test
                mean_regret = float(np.mean(regret))
                std_regret = float(np.std(regret, ddof=1))
                ci95 = float(stats.t.ppf(0.975, df=len(regret)-1) * (std_regret / np.sqrt(len(regret))))

                regret_records.append({
                    "dataset": ds,
                    "nq": 6,
                    "method": method,
                    "n_seeds": len(regret),
                    "oracle_mean_auc": float(np.mean(oracle_test)),
                    "oracle_std_auc": float(np.std(oracle_test, ddof=1)),
                    "method_mean_auc": float(np.mean(method_test)),
                    "method_std_auc": float(np.std(method_test, ddof=1)),
                    "mean_regret": mean_regret,
                    "std_regret": std_regret,
                    "ci95_regret": ci95
                })

    df_regret = pd.DataFrame(regret_records)
    regret_path = os.path.join(RESULTS_DIR, "phase5b_6qubit_oracle_regret.csv")
    df_regret.to_csv(regret_path, index=False)
    print(f"Saved {len(df_regret)} regret records to {regret_path}")

    # Paired Controls: Greedy vs Full Ring, Greedy vs 0-CNOT
    control_records = []
    for ds in DATASETS:
        sub_5a = df_5a_q[df_5a_q["dataset"] == ds]
        g_rows = sub_5a[sub_5a["method"] == "Greedy Forward Growth"].sort_values("seed")
        ring_rows = sub_5a[sub_5a["method"] == "Full Ring"].sort_values("seed")
        cnot0_rows = sub_5a[sub_5a["method"] == "0-CNOT Unentangled"].sort_values("seed")

        # 1. Greedy vs Full Ring
        m_ring = pd.merge(g_rows, ring_rows, on="seed", suffixes=("_greedy", "_ring"))
        diff_ring = m_ring["test_auc_greedy"].values - m_ring["test_auc_ring"].values
        mean_diff_ring = float(np.mean(diff_ring))
        sd_diff_ring = float(np.std(diff_ring, ddof=1))
        ci95_ring = float(stats.t.ppf(0.975, df=len(diff_ring)-1) * (sd_diff_ring / np.sqrt(len(diff_ring))))
        t_stat_ring, p_val_ring = stats.ttest_rel(m_ring["test_auc_greedy"].values, m_ring["test_auc_ring"].values)
        w_res_ring = stats.wilcoxon(diff_ring)

        control_records.append({
            "dataset": ds,
            "comparison": "Greedy Forward Growth (k=3) vs Full Ring (k=6)",
            "n_seeds": len(diff_ring),
            "greedy_mean": float(np.mean(m_ring["test_auc_greedy"])),
            "greedy_std": float(np.std(m_ring["test_auc_greedy"], ddof=1)),
            "greedy_nfev": int(m_ring["nfev_greedy"].iloc[0]),
            "comparator_mean": float(np.mean(m_ring["test_auc_ring"])),
            "comparator_std": float(np.std(m_ring["test_auc_ring"], ddof=1)),
            "comparator_nfev": int(m_ring["nfev_ring"].iloc[0]),
            "mean_diff": mean_diff_ring,
            "sd_diff": sd_diff_ring,
            "ci95_diff": ci95_ring,
            "t_stat": float(t_stat_ring),
            "p_val_ttest": float(p_val_ring),
            "p_val_wilcoxon": float(w_res_ring.pvalue)
        })

        # 2. Greedy vs 0-CNOT
        m_cnot0 = pd.merge(g_rows, cnot0_rows, on="seed", suffixes=("_greedy", "_cnot0"))
        diff_cnot0 = m_cnot0["test_auc_greedy"].values - m_cnot0["test_auc_cnot0"].values
        mean_diff_cnot0 = float(np.mean(diff_cnot0))
        sd_diff_cnot0 = float(np.std(diff_cnot0, ddof=1))
        ci95_cnot0 = float(stats.t.ppf(0.975, df=len(diff_cnot0)-1) * (sd_diff_cnot0 / np.sqrt(len(diff_cnot0))))
        t_stat_cnot0, p_val_cnot0 = stats.ttest_rel(m_cnot0["test_auc_greedy"].values, m_cnot0["test_auc_cnot0"].values)
        w_res_cnot0 = stats.wilcoxon(diff_cnot0)

        control_records.append({
            "dataset": ds,
            "comparison": "Greedy Forward Growth (k=3) vs 0-CNOT Unentangled (k=0)",
            "n_seeds": len(diff_cnot0),
            "greedy_mean": float(np.mean(m_cnot0["test_auc_greedy"])),
            "greedy_std": float(np.std(m_cnot0["test_auc_greedy"], ddof=1)),
            "greedy_nfev": int(m_cnot0["nfev_greedy"].iloc[0]),
            "comparator_mean": float(np.mean(m_cnot0["test_auc_cnot0"])),
            "comparator_std": float(np.std(m_cnot0["test_auc_cnot0"], ddof=1)),
            "comparator_nfev": int(m_cnot0["nfev_cnot0"].iloc[0]),
            "mean_diff": mean_diff_cnot0,
            "sd_diff": sd_diff_cnot0,
            "ci95_diff": ci95_cnot0,
            "t_stat": float(t_stat_cnot0),
            "p_val_ttest": float(p_val_cnot0),
            "p_val_wilcoxon": float(w_res_cnot0.pvalue)
        })

    df_controls = pd.DataFrame(control_records)
    controls_path = os.path.join(RESULTS_DIR, "phase5b_6qubit_controls.csv")
    df_controls.to_csv(controls_path, index=False)
    print(f"Saved {len(df_controls)} control comparison records to {controls_path}")


if __name__ == "__main__":
    run_6qubit_exhaustive_sweep()
