"""
Phase 3B: Dataset Screening Script (10 Repeated Stratified Splits).

Pre-specified selection rule:
    Mean Delta_AUC = AUC_XGBoost - AUC_LogisticRegression >= 0.05
    evaluated across 10 repeated stratified splits (80/20 train/test, seeds 0..9).

Screens candidate datasets across both full features and 4-qubit quantum input features (MI top-4).
Computes mean and 95% Student's t Confidence Intervals for LR, XGBoost, and the gap.
Failing the rule shows little nonlinear structure for models to exploit.
Outputs: results/dataset_screening.csv
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from src.vqc_audit.positive_controls import generate_feature_interaction_data

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_CSV = os.path.join(OUT_DIR, "dataset_screening.csv")

SELECTION_THRESHOLD = 0.05  # Pre-specified threshold


def load_dataset_clean(name: str):
    """Loads and standardizes candidate datasets into X (float array), y (0/1 array)."""
    if name == "synthetic_interaction":
        X, y = generate_feature_interaction_data(n_samples=600, n_features=4, seed=42)
        return X, y, "Synthetic (Bilinear Interaction Positive Control)", 600, 4

    path = os.path.join("data", f"{name}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}")

    df = pd.read_csv(path)

    if name == "diabetes":
        X = df.drop(columns=["Outcome"]).values
        y = df["Outcome"].values
        domain = "Medical (Endocrinology)"

    elif name == "breast_cancer":
        X = df.drop(columns=["target"]).values
        y = df["target"].values
        domain = "Medical (Oncology)"

    elif name == "heart_disease":
        target_col = "class" if "class" in df.columns else df.columns[-1]
        X = df.drop(columns=[target_col]).values
        y = df[target_col].values
        y = (y > y.min()).astype(int)
        domain = "Medical (Cardiology / Statlog)"

    elif name == "kidney_disease":
        target_col = "classification"
        X = df.drop(columns=[target_col]).values
        y = df[target_col].astype(int).values
        domain = "Medical (Nephrology)"

    elif name == "haberman":
        target_col = df.columns[-1]
        X = df.drop(columns=[target_col]).values
        y = (df[target_col].values == 2).astype(int)
        domain = "Medical (Oncology/Survival)"

    elif name == "transfusion":
        target_col = df.columns[-1]
        X = df.drop(columns=[target_col]).values
        y = (df[target_col].values == 2).astype(int)
        domain = "Medical (Hematology)"

    elif name == "liver_ilpd":
        target_col = df.columns[-1]
        df_feat = df.drop(columns=[target_col]).copy()
        if "V2" in df_feat.columns:
            df_feat["V2"] = (df_feat["V2"].astype(str).str.strip().str.lower() == "female").astype(float)
        for col in df_feat.columns:
            df_feat[col] = pd.to_numeric(df_feat[col], errors="coerce")
            df_feat[col] = df_feat[col].fillna(df_feat[col].median())
        X = df_feat.values
        y = (df[target_col].values == 1).astype(int)
        domain = "Medical (Hepatology)"

    elif name == "ionosphere":
        target_col = "class" if "class" in df.columns else df.columns[-1]
        X = df.drop(columns=[target_col]).values
        y = df[target_col].astype(int).values
        domain = "Physical (Radar)"

    elif name == "sonar":
        target_col = df.columns[-1]
        X = df.drop(columns=[target_col]).values
        raw_y = df[target_col].astype(str).str.strip()
        y = (raw_y == "Mine").astype(int).values
        domain = "Physical (Sonar Sensor)"

    elif name == "banknote":
        target_col = df.columns[-1]
        X = df.drop(columns=[target_col]).values
        y = (df[target_col].values == 2).astype(int)
        domain = "Tabular (Authentication)"

    elif name == "phoneme":
        target_col = "Class"
        X = df.drop(columns=[target_col]).values
        y = (df[target_col].values == 2).astype(int)
        domain = "Acoustic (Speech Waveform)"

    else:
        raise ValueError(f"Unknown dataset {name}")

    X = np.nan_to_num(X.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    return X, y, domain, X.shape[0], X.shape[1]


def screen_10_splits():
    print("=" * 80)
    print("PHASE 3B: DATASET SCREENING (PRE-SPECIFIED SELECTION RULE, 10 SPLITS)")
    print(f"Selection Rule: Mean Delta_AUC (XGBoost - LR) >= {SELECTION_THRESHOLD}")
    print("=" * 80)

    candidates = [
        ("diabetes", "Pima Indians Diabetes"),
        ("breast_cancer", "Breast Cancer Wisconsin"),
        ("heart_disease", "Statlog Heart Disease"),
        ("kidney_disease", "Chronic Kidney Disease"),
        ("haberman", "Haberman Survival"),
        ("transfusion", "Blood Transfusion"),
        ("liver_ilpd", "Indian Liver Patient Dataset"),
        ("ionosphere", "Ionosphere Radar"),
        ("sonar", "Sonar: Mines vs Rocks"),
        ("banknote", "Banknote Authentication"),
        ("phoneme", "Phoneme Speech Waveform"),
        ("synthetic_interaction", "Synthetic Bilinear Interaction"),
    ]

    records = []
    n_splits = 10

    for code_name, display_name in candidates:
        try:
            X, y, domain, n_samples, n_features = load_dataset_clean(code_name)

            sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=0.20, random_state=42)

            lr_aucs_full = []
            xgb_aucs_full = []
            deltas_full = []

            lr_aucs_4q = []
            xgb_aucs_4q = []
            deltas_4q = []

            for split_idx, (train_idx, test_idx) in enumerate(sss.split(X, y)):
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]

                scaler = StandardScaler()
                X_train_s = scaler.fit_transform(X_train)
                X_test_s = scaler.transform(X_test)

                # 1. Full Features
                lr_f = LogisticRegression(max_iter=1000, random_state=split_idx).fit(X_train_s, y_train)
                lr_auc_f = float(roc_auc_score(y_test, lr_f.predict_proba(X_test_s)[:, 1]))

                xgb_f = XGBClassifier(
                    n_estimators=100, max_depth=3, learning_rate=0.1, eval_metric="logloss", random_state=split_idx
                ).fit(X_train_s, y_train)
                xgb_auc_f = float(roc_auc_score(y_test, xgb_f.predict_proba(X_test_s)[:, 1]))

                lr_aucs_full.append(lr_auc_f)
                xgb_aucs_full.append(xgb_auc_f)
                deltas_full.append(xgb_auc_f - lr_auc_f)

                # 2. 4-Feature MI Subset (Quantum Representation)
                if n_features > 4:
                    mi = mutual_info_classif(X_train_s, y_train, random_state=split_idx)
                    top4_idx = np.argsort(mi)[-4:]
                    X_tr_4 = X_train_s[:, top4_idx]
                    X_te_4 = X_test_s[:, top4_idx]
                else:
                    X_tr_4 = X_train_s
                    X_te_4 = X_test_s

                lr_4 = LogisticRegression(max_iter=1000, random_state=split_idx).fit(X_tr_4, y_train)
                lr_auc_4 = float(roc_auc_score(y_test, lr_4.predict_proba(X_te_4)[:, 1]))

                xgb_4 = XGBClassifier(
                    n_estimators=100, max_depth=3, learning_rate=0.1, eval_metric="logloss", random_state=split_idx
                ).fit(X_tr_4, y_train)
                xgb_auc_4 = float(roc_auc_score(y_test, xgb_4.predict_proba(X_te_4)[:, 1]))

                lr_aucs_4q.append(lr_auc_4)
                xgb_aucs_4q.append(xgb_auc_4)
                deltas_4q.append(xgb_auc_4 - lr_auc_4)

            # Compute statistics across 10 splits
            t_crit = stats.t.ppf(0.975, df=n_splits - 1)

            # 4Q metrics
            m_lr_4 = float(np.mean(lr_aucs_4q))
            ci_lr_4 = float(t_crit * stats.sem(lr_aucs_4q))

            m_xgb_4 = float(np.mean(xgb_aucs_4q))
            ci_xgb_4 = float(t_crit * stats.sem(xgb_aucs_4q))

            m_delta_4 = float(np.mean(deltas_4q))
            ci_delta_4 = float(t_crit * stats.sem(deltas_4q))

            # Full metrics
            m_lr_f = float(np.mean(lr_aucs_full))
            ci_lr_f = float(t_crit * stats.sem(lr_aucs_full))

            m_xgb_f = float(np.mean(xgb_aucs_full))
            ci_xgb_f = float(t_crit * stats.sem(xgb_aucs_full))

            m_delta_f = float(np.mean(deltas_full))
            ci_delta_f = float(t_crit * stats.sem(deltas_full))

            selected = bool((m_delta_4 >= SELECTION_THRESHOLD) or (m_delta_f >= SELECTION_THRESHOLD))
            status_str = "SELECTED [Nonlinear Structure Present]" if selected else "DISQUALIFIED (Little nonlinear structure for models to exploit)"

            records.append({
                "dataset_id": code_name,
                "dataset_name": display_name,
                "domain": domain,
                "samples": n_samples,
                "features": n_features,
                "n_splits": n_splits,
                "lr_auc_4q_mean": m_lr_4,
                "lr_auc_4q_ci95": ci_lr_4,
                "xgb_auc_4q_mean": m_xgb_4,
                "xgb_auc_4q_ci95": ci_xgb_4,
                "delta_auc_4q_mean": m_delta_4,
                "delta_auc_4q_ci95": ci_delta_4,
                "lr_auc_full_mean": m_lr_f,
                "lr_auc_full_ci95": ci_lr_f,
                "xgb_auc_full_mean": m_xgb_f,
                "xgb_auc_full_ci95": ci_xgb_f,
                "delta_auc_full_mean": m_delta_f,
                "delta_auc_full_ci95": ci_delta_f,
                "selected": selected,
                "status": status_str,
            })
            print(f"[{domain[:22]:22s}] {display_name:28s} | 4Q Gap: {m_delta_4:+.4f} (+/-{ci_delta_4:.4f}) | Full Gap: {m_delta_f:+.4f} (+/-{ci_delta_f:.4f}) | {status_str}")

        except Exception as e:
            print(f"Error evaluating {code_name}: {e}")

    df_out = pd.DataFrame(records)
    df_out.to_csv(OUT_CSV, index=False)
    print(f"\nSaved 10-split screening catalog to {OUT_CSV}")

    selected_df = df_out[df_out["selected"]]
    print("\n" + "=" * 80)
    print(f"SCREENING SUMMARY: {len(selected_df)} OF {len(df_out)} DATASETS SELECTED")
    print("=" * 80)
    for _, row in selected_df.iterrows():
        print(f"  * {row['dataset_name']} ({row['domain']}): 4Q Gap = {row['delta_auc_4q_mean']:+.4f} (+/-{row['delta_auc_4q_ci95']:.4f})")

    return df_out


if __name__ == "__main__":
    screen_10_splits()
