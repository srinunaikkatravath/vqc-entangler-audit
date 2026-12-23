import numpy as np
import pandas as pd
import os, sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scripts.screen_datasets import load_dataset_clean
from scripts.run_phase3b_benchmark import train_quantum_model
from src.vqc_audit.statistics import paired_statistical_test, tost_equivalence

SEEDS_20 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90, 111, 222, 333, 444, 555, 666, 7777, 888, 9999, 12345]

df_raw = pd.read_csv("results/phase3b_raw_runs.csv")

for ds in ["ionosphere", "phoneme", "synthetic_interaction"]:
    X_raw, y_raw, _, _, _ = load_dataset_clean(ds)
    train_only_aucs = []
    for seed in SEEDS_20:
        X_tr, X_te, y_tr, y_te = train_test_split(X_raw, y_raw, test_size=0.2, random_state=seed, stratify=y_raw)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        if ds == "phoneme" and len(X_tr_s) > 500:
            rng_sub = np.random.RandomState(seed)
            idx0 = np.where(y_tr == 0)[0]
            idx1 = np.where(y_tr == 1)[0]
            n1 = int(500 * np.mean(y_tr))
            n0 = 500 - n1
            s0 = rng_sub.choice(idx0, n0, replace=False)
            s1 = rng_sub.choice(idx1, n1, replace=False)
            sub_idx = np.concatenate([s0, s1])
            rng_sub.shuffle(sub_idx)
            X_tr_s = X_tr_s[sub_idx]
            y_tr = y_tr[sub_idx]

        if X_tr_s.shape[1] > 4:
            mi = mutual_info_classif(X_tr_s, y_tr, random_state=seed)
            top4 = np.argsort(mi)[-4:]
            X_tr_4 = X_tr_s[:, top4]
            X_te_4 = X_te_s[:, top4]
        else:
            X_tr_4, X_te_4 = X_tr_s, X_te_s

        # Strict train-only ranking
        u_tr = []
        for c in range(4):
            lr = LogisticRegression().fit(X_tr_4[:, c:c+1], y_tr)
            p_tr = lr.predict_proba(X_tr_4[:, c:c+1])[:, 1]
            a_tr = roc_auc_score(y_tr, p_tr)
            u_tr.append(max(a_tr, 1.0 - a_tr))
        best_order = np.argsort(u_tr)[::-1]
        
        X_tr_enc = np.clip(np.arctan(X_tr_4[:, best_order]) + (np.pi / 2.0), 0.0, np.pi)
        X_te_enc = np.clip(np.arctan(X_te_4[:, best_order]) + (np.pi / 2.0), 0.0, np.pi)
        
        q_res = train_quantum_model(
            topology="0-cnot", encoding="single", readout="single_z0",
            X_train_enc=X_tr_enc, y_train=y_tr, X_test_enc=X_te_enc, y_test=y_te, seed=seed
        )
        train_only_aucs.append(q_res["test_auc"])

    train_only_aucs = np.array(train_only_aucs)
    ring_z0 = df_raw[(df_raw["dataset"] == ds) & (df_raw["model_name"] == "Ring Single-Z0 (Single Enc)")].sort_values("seed")["test_auc"].values
    old_cnot0_best = df_raw[(df_raw["dataset"] == ds) & (df_raw["model_name"] == "0-CNOT Single-Z0 (Best Feature Wire 0)")].sort_values("seed")["test_auc"].values
    
    t_new = paired_statistical_test(ring_z0, train_only_aucs)
    print(f"=== {ds.upper()} ===")
    print(f"Old 0-CNOT Wire0 AUC (Test-leaked ranking): {np.mean(old_cnot0_best):.4f} +/- {np.std(old_cnot0_best, ddof=1):.4f}")
    print(f"New 0-CNOT Wire0 AUC (Strict Train-Only):   {np.mean(train_only_aucs):.4f} +/- {np.std(train_only_aucs, ddof=1):.4f}")
    print(f"H2 New Diff (Ring Z0 - Train-Only Wire0): +{t_new['mean_diff']:.4f} +/- {t_new['ci95']:.4f}, p_ttest={t_new['p_ttest']:.4e}, p_wilc={t_new['p_wilcoxon']:.4e}")
