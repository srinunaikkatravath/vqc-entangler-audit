import os
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats
from multiprocessing import Pool
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

from src.vqc_audit.scaleup_simulator import ScaledCircuitSimulator, prepare_initial_state
from src.vqc_audit.scaleup_datasets import load_scaleup_split

SEEDS_10 = [12, 34, 42, 56, 78, 90, 101, 123, 777, 999]
DATASETS = ["synthetic", "ionosphere"]
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

def worker_0cnot(args):
    ds, seed = args
    sim = ScaledCircuitSimulator(nq=6)
    X_tr, y_tr, X_te, y_te, _, _ = load_scaleup_split(ds, 6, seed)
    psi_tr = prepare_initial_state(X_tr, 6)
    psi_te = prepare_initial_state(X_te, 6)
    
    # 1. Matched 10,750 evaluations with COBYLA
    rng = np.random.RandomState(seed)
    p0 = rng.uniform(0.0, 2 * np.pi, size=sim.n_params)
    opt_p_matched, _ = sim.fit(psi_tr, y_tr, [], p0=p0, maxiter=10750)
    auc_matched = sim.score(psi_te, y_te, opt_p_matched, [])
    
    # 2. Multi-restart tuned COBYLA (3 restarts x 1,500 evals)
    best_val_loss = float("inf")
    best_p = None
    for r in range(3):
        rng_r = np.random.RandomState(seed + r * 1000 + 77)
        p0_r = rng_r.uniform(0.0, 2 * np.pi, size=sim.n_params)
        p_r, _ = sim.fit(psi_tr, y_tr, [], p0=p0_r, maxiter=1500)
        ez_r = sim.evaluate(psi_tr, p_r, [])
        loss_r = np.mean((ez_r - (2 * y_tr - 1.0))**2)
        if loss_r < best_val_loss:
            best_val_loss = loss_r
            best_p = p_r
    auc_tuned = sim.score(psi_te, y_te, best_p, [])
    
    print(f"[{ds[:5]:5s}|s={seed:3d}] Matched 10,750 evals={auc_matched:.4f} | Tuned Multi-Restart={auc_tuned:.4f}", flush=True)
    return {
        "dataset": ds,
        "seed": seed,
        "auc_matched_10750": auc_matched,
        "auc_tuned_restarts": auc_tuned,
    }

def main():
    print("=" * 80, flush=True)
    print("PHASE 5C: 6-QUBIT CONTROLS, MATCHED/TUNED 0-CNOT, AND TOST (PARALLEL)", flush=True)
    print("=" * 80, flush=True)
    
    tasks = [(ds, seed) for ds in DATASETS for seed in SEEDS_10]
    with Pool(processes=4) as pool:
        rows_0cnot = pool.map(worker_0cnot, tasks)
        
    df_0cnot = pd.DataFrame(rows_0cnot)
    df_0cnot.to_csv("results/phase5c_6qubit_0cnot_controls.csv", index=False)
    
    # Retest Greedy Forward Growth vs 0-CNOT variants
    df_5a_all = pd.read_csv("results/phase5a_6qubit_all_runs.csv")
    retest_rows = []
    
    for ds in DATASETS:
        sub_5a = df_5a_all[(df_5a_all["dataset"] == ds) & (df_5a_all["nq"] == 6)]
        g_rows = sub_5a[sub_5a["method"] == "Greedy Forward Growth"].sort_values("seed")
        merged = pd.merge(g_rows, df_0cnot[df_0cnot["dataset"] == ds], on="seed")
        
        g_auc = merged["test_auc"].values
        cnot_orig = sub_5a[sub_5a["method"] == "0-CNOT Unentangled"].sort_values("seed")["test_auc"].values
        cnot_matched = merged["auc_matched_10750"].values
        cnot_tuned = merged["auc_tuned_restarts"].values
        
        for name, comp_vals in [("Original 500 Evals", cnot_orig), 
                                ("Matched 10,750 Evals", cnot_matched), 
                                ("Tuned Multi-Restart", cnot_tuned)]:
            diff = g_auc - comp_vals
            mean_d = float(np.mean(diff))
            sd_d = float(np.std(diff, ddof=1))
            ci95_d = float(stats.t.ppf(0.975, df=len(diff)-1) * (sd_d / np.sqrt(len(diff))))
            t_stat, p_val = stats.ttest_rel(g_auc, comp_vals)
            retest_rows.append({
                "dataset": ds,
                "0cnot_variant": name,
                "greedy_mean": float(np.mean(g_auc)),
                "greedy_std": float(np.std(g_auc, ddof=1)),
                "cnot0_mean": float(np.mean(comp_vals)),
                "cnot0_std": float(np.std(comp_vals, ddof=1)),
                "mean_diff": mean_d,
                "sd_diff": sd_d,
                "ci95_diff": ci95_d,
                "t_stat": float(t_stat),
                "paired_t_p": float(p_val),
            })
            
    df_retest = pd.DataFrame(retest_rows)
    df_retest.to_csv("results/phase5c_6qubit_greedy_vs_0cnot_retest.csv", index=False)
    print("\n" + "=" * 80, flush=True)
    print("RETEST: Greedy Forward Growth vs 0-CNOT variants:", flush=True)
    print(df_retest[["dataset", "0cnot_variant", "greedy_mean", "cnot0_mean", "mean_diff", "paired_t_p"]].to_string(), flush=True)
    
    # Two-Sided TOST for Greedy vs Full Ring on Ionosphere (6 Qubits)
    ctrl_df = pd.read_csv("results/phase5b_6qubit_controls.csv")
    ion_ring_row = ctrl_df[(ctrl_df["dataset"] == "ionosphere") & 
                           (ctrl_df["comparison"].str.contains("Full Ring"))].iloc[0]
                           
    mean_diff = float(ion_ring_row["mean_diff"]) # -0.004957
    sd_diff = float(ion_ring_row["sd_diff"])     # 0.023358
    n = 10
    delta = 0.02
    se = sd_diff / np.sqrt(n)
    
    t1 = (mean_diff - (-delta)) / se
    p1 = float(stats.t.sf(t1, df=n-1))
    t2 = (mean_diff - delta) / se
    p2 = float(stats.t.cdf(t2, df=n-1))
    p_tost = max(p1, p2)
    tost_pass = p_tost < 0.05
    
    tost_record = {
        "dataset": "ionosphere",
        "comparison": "6-Qubit Greedy (k=3) vs Full Ring (k=6)",
        "mean_diff": mean_diff,
        "sd_diff": sd_diff,
        "se": se,
        "margin": delta,
        "ci90_low": mean_diff - stats.t.ppf(0.95, df=n-1) * se,
        "ci90_high": mean_diff + stats.t.ppf(0.95, df=n-1) * se,
        "ci95_low": mean_diff - stats.t.ppf(0.975, df=n-1) * se,
        "ci95_high": mean_diff + stats.t.ppf(0.975, df=n-1) * se,
        "t1": t1,
        "p1_lower": p1,
        "t2": t2,
        "p2_upper": p2,
        "p_tost": p_tost,
        "equivalent_002": tost_pass,
    }
    
    df_tost = pd.DataFrame([tost_record])
    df_tost.to_csv("results/phase5c_6qubit_ionosphere_tost.csv", index=False)
    print("\n" + "=" * 80, flush=True)
    print("TOST EQUIVALENCE RESULT (Greedy vs Full Ring on 6Q Ionosphere):", flush=True)
    print(f"Mean Diff: {mean_diff:+.6f} | SD Diff: {sd_diff:.6f} | SE: {se:.6f}", flush=True)
    print(f"Lower Test (t1={t1:+.4f}, p1={p1:.4f}) | Upper Test (t2={t2:+.4f}, p2={p2:.4f})", flush=True)
    print(f"p_TOST = {p_tost:.4f} | Equivalence at delta=0.02: {tost_pass}", flush=True)
    print("=" * 80, flush=True)

if __name__ == "__main__":
    main()
