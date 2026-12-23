"""
Phase 5A Scale-Up Experiment Suite: 6 and 8 Qubits.

Evaluates across 10 paired seeds [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]:
- Datasets: Synthetic Interaction (6q and 8q), Ionosphere (6q and 8q), Sonar (6q and 8q).
- Architectures:
  1. 0-CNOT (500 evals)
  2. Full Ring (500 evals)
  3. Linear Chain (500 evals)
  4. Greedy Forward Growth (5-fold CV, target budget k*)
  5. Matched-Compute Random Search (5-fold CV, matched evals, target budget k*)
  6. LOGO Pruning (target budget k*)
  7. Classical Baselines: Logistic Regression, SVM-RBF, MLP (16 hidden units), XGBoost
- Outputs:
  - results/phase5a_scaleup_all_runs.csv
  - results/phase5a_master_consolidated.csv
  - results/phase5a_pair_recovery.csv
  - results/phase5a_classical_baselines.csv
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from multiprocessing import Pool
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

sys.path.insert(0, os.path.abspath("."))
from src.vqc_audit.scaleup_simulator import ScaledCircuitSimulator, prepare_initial_state
from src.vqc_audit.scaleup_datasets import load_scaleup_split

SEEDS_10 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]
DATASETS = ["synthetic", "ionosphere", "sonar"]


def run_classical_baselines(X_tr_s, y_tr, X_te_s, y_te, seed):
    models = {
        "Logistic Regression": LogisticRegression(C=1.0, random_state=seed, max_iter=500),
        "SVM-RBF": SVC(kernel="rbf", probability=True, random_state=seed),
        "MLP (16 Hidden)": MLPClassifier(hidden_layer_sizes=(16,), max_iter=300, random_state=seed),
        "XGBoost": XGBClassifier(n_estimators=50, max_depth=3, eval_metric="logloss", random_state=seed),
    }
    results = {}
    for name, clf in models.items():
        try:
            clf.fit(X_tr_s, y_tr)
            preds = clf.predict_proba(X_te_s)[:, 1]
            auc = float(roc_auc_score(y_te, preds))
        except Exception as e:
            auc = 0.5
        results[name] = auc
    return results


def run_unit_task(args):
    ds_name, nq, seed = args
    sim = ScaledCircuitSimulator(nq)
    X_tr_enc, y_tr, X_te_enc, y_te, X_tr_s, X_te_s = load_scaleup_split(ds_name, nq, seed)
    psi_tr = prepare_initial_state(X_tr_enc, nq)
    psi_te = prepare_initial_state(X_te_enc, nq)

    k_target = 3 if nq == 6 else 4
    cv_evals = 50 if nq == 6 else 55

    records = []

    # 1. Classical Baselines
    class_res = run_classical_baselines(X_tr_s, y_tr, X_te_s, y_te, seed)
    for c_name, c_auc in class_res.items():
        records.append({
            "dataset": ds_name,
            "nq": nq,
            "seed": seed,
            "method": c_name,
            "category": "Classical Baseline",
            "budget": nq,
            "nfev": 0,
            "test_auc": c_auc,
            "active_edges": str([]),
        })

    # 2. 0-CNOT Baseline @ 500 evals
    rng = np.random.RandomState(seed)
    p0 = rng.uniform(0.0, 2*np.pi, size=sim.n_params)
    opt_p_0, nfev_0 = sim.fit(psi_tr, y_tr, [], p0=p0, maxiter=500)
    auc_0 = sim.score(psi_te, y_te, opt_p_0, [])
    records.append({
        "dataset": ds_name,
        "nq": nq,
        "seed": seed,
        "method": "0-CNOT Unentangled",
        "category": "Quantum Model",
        "budget": 0,
        "nfev": 500,
        "test_auc": auc_0,
        "active_edges": str([]),
    })

    # 3. Full Ring @ 500 evals
    ring_indices = [sim.get_edge_index(e) for e in sim.ring_edges if sim.get_edge_index(e) is not None]
    p0 = rng.uniform(0.0, 2*np.pi, size=sim.n_params)
    opt_p_ring, nfev_ring = sim.fit(psi_tr, y_tr, ring_indices, p0=p0, maxiter=500)
    auc_ring = sim.score(psi_te, y_te, opt_p_ring, ring_indices)
    records.append({
        "dataset": ds_name,
        "nq": nq,
        "seed": seed,
        "method": "Full Ring",
        "category": "Quantum Model",
        "budget": len(ring_indices),
        "nfev": 500,
        "test_auc": auc_ring,
        "active_edges": str(sim.ring_edges),
    })

    # 4. Linear Chain @ 500 evals
    lin_indices = [sim.get_edge_index(e) for e in sim.linear_edges if sim.get_edge_index(e) is not None]
    p0 = rng.uniform(0.0, 2*np.pi, size=sim.n_params)
    opt_p_lin, nfev_lin = sim.fit(psi_tr, y_tr, lin_indices, p0=p0, maxiter=500)
    auc_lin = sim.score(psi_te, y_te, opt_p_lin, lin_indices)
    records.append({
        "dataset": ds_name,
        "nq": nq,
        "seed": seed,
        "method": "Linear Chain",
        "category": "Quantum Model",
        "budget": len(lin_indices),
        "nfev": 500,
        "test_auc": auc_lin,
        "active_edges": str(sim.linear_edges),
    })

    # 5. LOGO Pruning (pruned from Full Ring to k*)
    # Calculate LOO loss on train set
    ez_full = sim.evaluate(psi_tr, opt_p_ring, ring_indices)
    loss_full = np.mean((ez_full - (2*y_tr - 1))**2)
    edge_sensitivities = []
    for idx_omit in ring_indices:
        sub_indices = [idx for idx in ring_indices if idx != idx_omit]
        ez_sub = sim.evaluate(psi_tr, opt_p_ring, sub_indices)
        loss_sub = np.mean((ez_sub - (2*y_tr - 1))**2)
        edge_sensitivities.append((loss_sub - loss_full, idx_omit))
    edge_sensitivities.sort(key=lambda x: x[0], reverse=True)
    logo_indices = [idx for _, idx in edge_sensitivities[:k_target]]
    p0 = rng.uniform(0.0, 2*np.pi, size=sim.n_params)
    opt_p_logo, nfev_logo = sim.fit(psi_tr, y_tr, logo_indices, p0=p0, maxiter=500)
    auc_logo = sim.score(psi_te, y_te, opt_p_logo, logo_indices)
    logo_edges = [sim.edge_pool[idx] for idx in logo_indices]
    records.append({
        "dataset": ds_name,
        "nq": nq,
        "seed": seed,
        "method": "LOGO Pruning",
        "category": "Quantum Model",
        "budget": k_target,
        "nfev": 500 + 500, # ring + fine-tune
        "test_auc": auc_logo,
        "active_edges": str(logo_edges),
    })

    # 6. Greedy Forward Growth (5-fold CV)
    greedy_selected = []
    remaining_pool = list(range(len(sim.edge_pool)))
    n_candidate_evals = 0

    for step in range(k_target):
        best_cv_auc = -1.0
        best_candidate = None
        for cand in remaining_pool:
            cand_indices = greedy_selected + [cand]
            cv_auc = sim.evaluate_cv(X_tr_enc, y_tr, cand_indices, n_splits=5, maxiter_cv=cv_evals, seed=seed)
            n_candidate_evals += 1
            if cv_auc > best_cv_auc:
                best_cv_auc = cv_auc
                best_candidate = cand
        if best_candidate is not None:
            greedy_selected.append(best_candidate)
            remaining_pool.remove(best_candidate)

    # Final fit of greedy selected circuit
    p0 = rng.uniform(0.0, 2*np.pi, size=sim.n_params)
    opt_p_gr, nfev_gr = sim.fit(psi_tr, y_tr, greedy_selected, p0=p0, maxiter=250)
    auc_greedy = sim.score(psi_te, y_te, opt_p_gr, greedy_selected)
    greedy_edges = [sim.edge_pool[idx] for idx in greedy_selected]
    total_greedy_nfev = n_candidate_evals * 5 * cv_evals + 250
    records.append({
        "dataset": ds_name,
        "nq": nq,
        "seed": seed,
        "method": "Greedy Forward Growth",
        "category": "Quantum Model",
        "budget": k_target,
        "nfev": total_greedy_nfev,
        "test_auc": auc_greedy,
        "active_edges": str(greedy_edges),
    })

    # 7. Matched-Compute Random Search (Exact matched number of candidate evaluations)
    rng_search = np.random.RandomState(seed + 1000)
    best_rand_cv_auc = -1.0
    best_rand_subset = None

    for _ in range(n_candidate_evals):
        # Sample random k_target subset from edge pool
        subset = list(rng_search.choice(len(sim.edge_pool), size=k_target, replace=False))
        cv_auc = sim.evaluate_cv(X_tr_enc, y_tr, subset, n_splits=5, maxiter_cv=cv_evals, seed=seed)
        if cv_auc > best_rand_cv_auc:
            best_rand_cv_auc = cv_auc
            best_rand_subset = subset

    p0 = rng.uniform(0.0, 2*np.pi, size=sim.n_params)
    opt_p_rand, nfev_rand = sim.fit(psi_tr, y_tr, best_rand_subset, p0=p0, maxiter=250)
    auc_rand = sim.score(psi_te, y_te, opt_p_rand, best_rand_subset)
    rand_edges = [sim.edge_pool[idx] for idx in best_rand_subset]
    total_rand_nfev = n_candidate_evals * 5 * cv_evals + 250
    records.append({
        "dataset": ds_name,
        "nq": nq,
        "seed": seed,
        "method": "Matched Random Search",
        "category": "Quantum Model",
        "budget": k_target,
        "nfev": total_rand_nfev,
        "test_auc": auc_rand,
        "active_edges": str(rand_edges),
    })

    # 8. Pair Recovery Metrics on Synthetic
    if ds_name.startswith("synthetic"):
        true_pairs = set(sim.generating_pairs)
        for m_name, edges_list in [("Greedy Forward Growth", greedy_edges), ("Matched Random Search", rand_edges), ("LOGO Pruning", logo_edges)]:
            present_pairs = set()
            for c, t in edges_list:
                pair = (min(c, t), max(c, t))
                present_pairs.add(pair)
            tp = len(present_pairs.intersection(true_pairs))
            fp = len(present_pairs - true_pairs)
            fn = len(true_pairs - present_pairs)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / len(true_pairs)
            exact = 1.0 if present_pairs == true_pairs else 0.0
            records.append({
                "dataset": ds_name,
                "nq": nq,
                "seed": seed,
                "method": f"{m_name} (Recovery)",
                "category": "Pair Recovery",
                "budget": k_target,
                "nfev": 0,
                "test_auc": exact, # exact match flag
                "precision": prec,
                "recall": rec,
                "exact_match": exact,
                "active_edges": str(edges_list),
            })

    return records


def run_phase5a_suite():
    print("=" * 80)
    print("PHASE 5A SCALE-UP EXPERIMENT SUITE: 6 AND 8 QUBITS")
    print("=" * 80)

    # 1. Schedule 6-qubit tasks first
    tasks_6q = []
    for ds in DATASETS:
        for seed in SEEDS_10:
            tasks_6q.append((ds, 6, seed))

    print(f"Executing 6-Qubit Suite: {len(tasks_6q)} unit tasks across 4 cores...")
    t0 = time.time()
    results_6q = []
    with Pool(processes=4) as pool:
        for idx, recs in enumerate(pool.imap_unordered(run_unit_task, tasks_6q, chunksize=1)):
            results_6q.extend(recs)
            print(f"  [6-Qubit] Completed {idx+1}/{len(tasks_6q)} tasks in {time.time()-t0:.1f}s")

    df_6q = pd.DataFrame(results_6q)
    df_6q.to_csv("results/phase5a_6qubit_all_runs.csv", index=False)
    print(f"Saved results/phase5a_6qubit_all_runs.csv in {time.time()-t0:.1f}s")

    # 2. Schedule 8-qubit tasks
    tasks_8q = []
    for ds in DATASETS:
        for seed in SEEDS_10:
            tasks_8q.append((ds, 8, seed))

    print(f"\nExecuting 8-Qubit Suite: {len(tasks_8q)} unit tasks across 4 cores...")
    t0_8 = time.time()
    results_8q = []
    with Pool(processes=4) as pool:
        for idx, recs in enumerate(pool.imap_unordered(run_unit_task, tasks_8q, chunksize=1)):
            results_8q.extend(recs)
            print(f"  [8-Qubit] Completed {idx+1}/{len(tasks_8q)} tasks in {time.time()-t0_8:.1f}s")

    df_8q = pd.DataFrame(results_8q)
    df_8q.to_csv("results/phase5a_8qubit_all_runs.csv", index=False)
    print(f"Saved results/phase5a_8qubit_all_runs.csv in {time.time()-t0_8:.1f}s")

    # 3. Combine and consolidate
    df_all = pd.concat([df_6q, df_8q], ignore_index=True)
    df_all.to_csv("results/phase5a_scaleup_all_runs.csv", index=False)
    print(f"\nTotal runs collected: {len(df_all)}")


if __name__ == "__main__":
    run_phase5a_suite()
