"""
Data loading and preprocessing for Phase 5A Scale-Up (6 and 8 Qubits).
Ensures strict in-fold / training-split-only feature selection using Mutual Information.
Angle encoding: Ry(arctan(x) + pi/2) mapped to [0, pi].
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from scripts.screen_datasets import load_dataset_clean


def generate_synthetic_scaleup(nq, seed, n_samples=200):
    rng = np.random.RandomState(seed)
    X = rng.normal(0.0, 1.0, size=(n_samples, nq))
    if nq == 6:
        # 3 interacting pairs + 3-way interaction
        f = X[:, 0] * X[:, 1] + X[:, 2] * X[:, 3] + X[:, 4] * X[:, 5] + 0.5 * X[:, 0] * X[:, 2] * X[:, 4]
    elif nq == 8:
        # 4 interacting pairs + 3-way interaction
        f = X[:, 0] * X[:, 1] + X[:, 2] * X[:, 3] + X[:, 4] * X[:, 5] + X[:, 6] * X[:, 7] + 0.5 * X[:, 0] * X[:, 2] * X[:, 4]
    else:
        raise ValueError(f"Unsupported nq={nq}")

    noise = rng.normal(0.0, 0.1, size=n_samples)
    y = ((f + noise) >= 0.0).astype(int)
    # Ensure balanced classes
    if np.mean(y) < 0.3 or np.mean(y) > 0.7:
        med = np.median(f + noise)
        y = ((f + noise) >= med).astype(int)
    return X, y


def load_scaleup_split(ds_name, nq, seed):
    """
    Loads dataset, splits into 80% train / 20% test (stratified),
    scales with StandardScaler, selects top-nq features strictly on train split,
    and maps to angle-encoded values in [0, pi].
    Returns:
    - X_tr_enc, y_tr, X_te_enc, y_te, (and raw scaled features for classical models: X_tr_s, X_te_s)
    """
    if ds_name.startswith("synthetic"):
        X_raw, y_raw = generate_synthetic_scaleup(nq, seed, n_samples=200)
    elif ds_name == "ionosphere":
        X_raw, y_raw, _, _, _ = load_dataset_clean("ionosphere")
    elif ds_name == "sonar":
        df_sonar = pd.read_csv("data/sonar.csv")
        X_raw = df_sonar.iloc[:, :-1].values.astype(float)
        y_raw = (df_sonar.iloc[:, -1].values == "Mine").astype(int)
    else:
        raise ValueError(f"Unknown dataset {ds_name}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_raw, y_raw, test_size=0.2, random_state=seed, stratify=y_raw
    )

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    # Feature selection strictly on train split if dimension > nq
    if X_tr_s.shape[1] > nq:
        mi = mutual_info_classif(X_tr_s, y_tr, random_state=seed)
        top_idx = np.argsort(mi)[-nq:]
        X_tr_sub = X_tr_s[:, top_idx]
        X_te_sub = X_te_s[:, top_idx]
    else:
        X_tr_sub = X_tr_s
        X_te_sub = X_te_s

    # Angle encoding
    X_tr_enc = np.clip(np.arctan(X_tr_sub) + (np.pi / 2.0), 0.0, np.pi)
    X_te_enc = np.clip(np.arctan(X_te_sub) + (np.pi / 2.0), 0.0, np.pi)

    return X_tr_enc, y_tr, X_te_enc, y_te, X_tr_sub, X_te_sub
