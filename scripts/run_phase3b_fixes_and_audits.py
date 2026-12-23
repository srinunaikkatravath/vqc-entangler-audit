"""
Phase 3B Fixes, Audits, and Exploratory Re-uploading & Baseline Extensions.

Covers:
1. Exploratory Re-uploading Tests:
   (a) 0-CNOT vs Ring under re-uploading with all-Z readout (TOST margin 0.02)
   (b) 0-CNOT re-uploading vs Ring single-encoding
2. Wire 0 feature ranking audit (train-only vs train+test leakage)
3. Full raw feature classical baselines (Ionosphere 34 features, Phoneme 5 features) vs 4-feature classical baselines across all 20 seeds
4. Convergence robustness check on 10 seeds: 3x COBYLA budget (750 iterations) and Adam optimizer on Ionosphere and Phoneme
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score
from xgboost import XGBClassifier
import pennylane as qml

from scripts.screen_datasets import load_dataset_clean
from src.vqc_audit.statistics import tost_equivalence, paired_statistical_test, holm_bonferroni

SEEDS_20 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90, 111, 222, 333, 444, 555, 666, 7777, 888, 9999, 12345]
DATASETS = ["ionosphere", "phoneme", "synthetic_interaction"]

print("=" * 80)
print("1. EXPLORATORY RE-UPLOADING COMPARISONS (FROM 20-SEED PHASE 3B RUNS)")
print("=" * 80)

df_raw = pd.read_csv("results/phase3b_raw_runs.csv")

exp_records = []
for ds in DATASETS:
    ds_sub = df_raw[df_raw["dataset"] == ds]
    
    # 0-CNOT All-Z Re-uploading
    cnot0_reup = ds_sub[ds_sub["model_name"] == "0-CNOT All-Z (Re-uploading)"].sort_values("seed")["test_auc"].values
    # Ring All-Z Re-uploading
    ring_reup = ds_sub[ds_sub["model_name"] == "Ring All-Z (Re-uploading)"].sort_values("seed")["test_auc"].values
    # Ring All-Z Single Encoding
    ring_single = ds_sub[ds_sub["model_name"] == "Ring All-Z (Single Enc)"].sort_values("seed")["test_auc"].values
    
    # (a) Ring All-Z Reup vs 0-CNOT All-Z Reup
    diff_a = ring_reup - cnot0_reup
    t_a = paired_statistical_test(ring_reup, cnot0_reup)
    tost_a = tost_equivalence(diff_a, margin=0.02)
    
    exp_records.append({
        "dataset": ds,
        "comparison": "(a) Ring All-Z (Reup) vs 0-CNOT All-Z (Reup)",
        "mean_diff": t_a["mean_diff"],
        "ci95": t_a["ci95"],
        "paired_t_p": t_a["p_ttest"],
        "wilcoxon_p": t_a["p_wilcoxon"],
        "tost_p_0.02": tost_a["p_tost"],
        "tost_equivalent": tost_a["is_equivalent"],
        "label": "Exploratory"
    })
    
    # (b) 0-CNOT All-Z Reup vs Ring All-Z Single Enc
    diff_b = cnot0_reup - ring_single
    t_b = paired_statistical_test(cnot0_reup, ring_single)
    tost_b = tost_equivalence(diff_b, margin=0.02)
    
    exp_records.append({
        "dataset": ds,
        "comparison": "(b) 0-CNOT All-Z (Reup) vs Ring All-Z (Single Enc)",
        "mean_diff": t_b["mean_diff"],
        "ci95": t_b["ci95"],
        "paired_t_p": t_b["p_ttest"],
        "wilcoxon_p": t_b["p_wilcoxon"],
        "tost_p_0.02": tost_b["p_tost"],
        "tost_equivalent": tost_b["is_equivalent"],
        "label": "Exploratory"
    })

df_exp = pd.DataFrame(exp_records)
df_exp.to_csv("results/phase3b_exploratory_reuploading.csv", index=False)
print(df_exp.to_string(index=False))

print("\n" + "=" * 80)
print("2. WIRE 0 BEST FEATURE RANKING AUDIT: TRAIN-ONLY VS TEST-LEAKAGE")
print("=" * 80)

# Audit whether computing best wire 0 on train split alone changes feature choice
rank_audit = []
for ds in DATASETS:
    X_raw, y_raw, _, _, _ = load_dataset_clean(ds)
    diff_count = 0
    rank_mismatches = []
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

        u_tr = []
        u_te = []
        for c in range(4):
            lr = LogisticRegression().fit(X_tr_4[:, c:c+1], y_tr)
            p_tr = lr.predict_proba(X_tr_4[:, c:c+1])[:, 1]
            p_te = lr.predict_proba(X_te_4[:, c:c+1])[:, 1]
            a_tr = roc_auc_score(y_tr, p_tr)
            a_te = roc_auc_score(y_te, p_te)
            u_tr.append(max(a_tr, 1.0 - a_tr))
            u_te.append(max(a_te, 1.0 - a_te))
            
        best_tr = int(np.argmax(u_tr))
        best_te = int(np.argmax(u_te))
        if best_tr != best_te:
            diff_count += 1
            rank_mismatches.append((seed, best_tr, best_te))
            
    print(f"Dataset {ds:22s}: {diff_count}/20 seeds differed between train-only vs test evaluation for Wire 0")
    if rank_mismatches:
        print(f"   Mismatches (seed, best_train, best_test): {rank_mismatches}")

print("\n" + "=" * 80)
print("3. FULL RAW-FEATURE CLASSICAL BASELINES (20 SEEDS)")
print("=" * 80)

raw_baseline_records = []
t_crit = stats.t.ppf(0.975, df=len(SEEDS_20) - 1)

for ds in ["ionosphere", "phoneme", "synthetic_interaction"]:
    X_raw, y_raw, _, _, _ = load_dataset_clean(ds)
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

        # 1. LR
        lr = LogisticRegression(max_iter=1000, random_state=seed).fit(X_tr_s, y_tr)
        p_lr = lr.predict_proba(X_te_s)[:, 1]
        raw_baseline_records.append({"dataset": ds, "seed": seed, "model": "LogisticRegression (All Raw)", "auc": roc_auc_score(y_te, p_lr)})
        
        # 2. Poly-LR (if features <= 10 to avoid memory explosion)
        if X_tr_s.shape[1] <= 10:
            poly = PolynomialFeatures(degree=2, include_bias=False)
            X_tr_p = poly.fit_transform(X_tr_s)
            X_te_p = poly.transform(X_te_s)
            plr = LogisticRegression(max_iter=1000, random_state=seed).fit(X_tr_p, y_tr)
            p_plr = plr.predict_proba(X_te_p)[:, 1]
            raw_baseline_records.append({"dataset": ds, "seed": seed, "model": "Poly-LogisticRegression (All Raw)", "auc": roc_auc_score(y_te, p_plr)})
        else:
            # For 34 features, degree 2 has 629 features
            poly = PolynomialFeatures(degree=2, include_bias=False)
            X_tr_p = poly.fit_transform(X_tr_s)
            X_te_p = poly.transform(X_te_s)
            plr = LogisticRegression(max_iter=1000, random_state=seed).fit(X_tr_p, y_tr)
            p_plr = plr.predict_proba(X_te_p)[:, 1]
            raw_baseline_records.append({"dataset": ds, "seed": seed, "model": "Poly-LogisticRegression (All Raw)", "auc": roc_auc_score(y_te, p_plr)})

        # 3. SVM-RBF
        svm = SVC(kernel="rbf", probability=True, random_state=seed).fit(X_tr_s, y_tr)
        p_svm = svm.predict_proba(X_te_s)[:, 1]
        raw_baseline_records.append({"dataset": ds, "seed": seed, "model": "SVM-RBF (All Raw)", "auc": roc_auc_score(y_te, p_svm)})
        
        # 4. Tuned MLP
        X_sub_tr, X_val, y_sub_tr, y_val = train_test_split(X_tr_s, y_tr, test_size=0.20, random_state=seed, stratify=y_tr)
        best_mlp = None
        best_val = -1.0
        for h in [(16,), (32, 16), (64,)]:
            for alpha in [1e-4, 1e-2]:
                m = MLPClassifier(hidden_layer_sizes=h, alpha=alpha, max_iter=500, random_state=seed).fit(X_sub_tr, y_sub_tr)
                va = roc_auc_score(y_val, m.predict_proba(X_val)[:, 1])
                if va > best_val:
                    best_val = va
                    best_mlp = m
        best_mlp.fit(X_tr_s, y_tr)
        p_mlp = best_mlp.predict_proba(X_te_s)[:, 1]
        raw_baseline_records.append({"dataset": ds, "seed": seed, "model": "Tuned-MLP (All Raw)", "auc": roc_auc_score(y_te, p_mlp)})

        # 5. XGBoost
        xgb = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, eval_metric="logloss", random_state=seed).fit(X_tr_s, y_tr)
        p_xgb = xgb.predict_proba(X_te_s)[:, 1]
        raw_baseline_records.append({"dataset": ds, "seed": seed, "model": "XGBoost (All Raw)", "auc": roc_auc_score(y_te, p_xgb)})

df_raw_bl = pd.DataFrame(raw_baseline_records)
df_raw_bl.to_csv("results/phase3b_raw_feature_baselines.csv", index=False)

summary_raw_bl = []
for (ds, m), sub in df_raw_bl.groupby(["dataset", "model"]):
    aucs = sub["auc"].values
    m_auc = float(np.mean(aucs))
    s_auc = float(np.std(aucs, ddof=1))
    ci_auc = float(t_crit * stats.sem(aucs))
    summary_raw_bl.append({
        "dataset": ds,
        "model": m,
        "auc_mean": m_auc,
        "auc_ci95": ci_auc,
        "auc_std": s_auc,
    })

df_sum_raw_bl = pd.DataFrame(summary_raw_bl)
print(df_sum_raw_bl.to_string(index=False))
