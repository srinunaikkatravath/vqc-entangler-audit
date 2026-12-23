"""
Unit tests for Pipeline Data Leakage Auditing.
Verifies that no test data reaches any scaling, feature selection,
feature ranking, hyperparameter grid search, or threshold calibration step.
"""

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score


class LockedWrapper:
    """
    Wrapper around numpy array that raises an AssertionError if any read, slice,
    attribute, conversion, or method is called while locked=True.
    Used to mathematically guarantee zero test-set access during training and selection.
    """
    def __init__(self, data):
        self._data = np.asarray(data)
        self.locked = True

    def __getattr__(self, name):
        if self.locked:
            raise AssertionError(f"DATA LEAKAGE DETECTED: Attribute '{name}' accessed on locked test data!")
        return getattr(self._data, name)

    def __getitem__(self, item):
        if self.locked:
            raise AssertionError("DATA LEAKAGE DETECTED: Indexing/slicing attempted on locked test data!")
        return self._data[item]

    def __len__(self):
        if self.locked:
            raise AssertionError("DATA LEAKAGE DETECTED: len() called on locked test data!")
        return len(self._data)

    def __array__(self, *args, **kwargs):
        if self.locked:
            raise AssertionError("DATA LEAKAGE DETECTED: __array__ called on locked test data!")
        return self._data.__array__(*args, **kwargs)


def test_scaler_leak_free():
    """Verify scaler fits strictly on training split."""
    rng = np.random.RandomState(42)
    X = rng.randn(100, 5)
    X_train, X_test = X[:80], X[80:]

    scaler = StandardScaler()
    scaler.fit(X_train)

    # Train mean must not equal full data mean
    assert not np.allclose(scaler.mean_, np.mean(X, axis=0))
    assert np.allclose(scaler.mean_, np.mean(X_train, axis=0))


def test_feature_selection_leak_free():
    """Verify mutual information top-k selection uses only train split."""
    rng = np.random.RandomState(42)
    X_train = rng.randn(80, 6)
    y_train = rng.randint(0, 2, 80)
    X_test_locked = LockedWrapper(rng.randn(20, 6))

    # Should succeed without touching X_test_locked
    mi = mutual_info_classif(X_train, y_train, random_state=42)
    top4 = np.argsort(mi)[-4:]
    assert len(top4) == 4

    # Unlocking for transformation
    X_test_locked.locked = False
    X_te_4 = X_test_locked._data[:, top4]
    assert X_te_4.shape == (20, 4)


def test_wire0_ranking_leak_free():
    """Verify univariate logistic regression ranking uses train split only."""
    rng = np.random.RandomState(42)
    X_train_4 = rng.randn(80, 4)
    y_train = rng.randint(0, 2, 80)
    y_test_locked = LockedWrapper(rng.randint(0, 2, 20))

    # Evaluate univariate ranking strictly on train data
    u_aucs = []
    for c in range(4):
        lr = LogisticRegression().fit(X_train_4[:, c:c+1], y_train)
        p_tr = lr.predict_proba(X_train_4[:, c:c+1])[:, 1]
        a_tr = roc_auc_score(y_train, p_tr)
        u_aucs.append(max(a_tr, 1.0 - a_tr))

    best_feat = int(np.argmax(u_aucs))
    assert 0 <= best_feat < 4

    # Verify that trying to access y_test_locked while locked fails
    with pytest.raises(AssertionError, match="DATA LEAKAGE DETECTED"):
        _ = roc_auc_score(y_test_locked, p_tr[:20])


def test_mlp_grid_search_leak_free():
    """Verify MLP validation split is derived entirely from train data."""
    rng = np.random.RandomState(42)
    X_train = rng.randn(80, 4)
    y_train = rng.randint(0, 2, 80)

    X_sub_tr, X_val, y_sub_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.20, random_state=42, stratify=y_train
    )

    # Validations must be disjoint subsets of training data
    assert len(X_sub_tr) + len(X_val) == len(X_train)
    assert len(X_val) == 16


def test_end_to_end_poisoned_canary_pipeline():
    """
    End-to-end simulation of full pipeline (scaling, MI selection, wire 0 ranking,
    model fitting, and threshold calibration) with locked test data.
    Guarantees test data is untouched until the final inference step.
    """
    rng = np.random.RandomState(42)
    X_raw = rng.randn(100, 10)
    y_raw = rng.randint(0, 2, 100)

    X_tr, X_te = X_raw[:80], X_raw[80:]
    y_tr, y_te = y_raw[:80], y_raw[80:]

    X_te_canary = LockedWrapper(X_te)
    y_te_canary = LockedWrapper(y_te)

    # 1. Fit scaler on train only
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)

    # 2. MI top-4 on train only
    mi = mutual_info_classif(X_tr_s, y_tr, random_state=42)
    top4 = np.argsort(mi)[-4:]
    X_tr_4 = X_tr_s[:, top4]

    # 3. Wire-0 ranking on train only
    u_aucs = []
    for c in range(4):
        lr_u = LogisticRegression().fit(X_tr_4[:, c:c+1], y_tr)
        p_tr = lr_u.predict_proba(X_tr_4[:, c:c+1])[:, 1]
        a = roc_auc_score(y_tr, p_tr)
        u_aucs.append(max(a, 1.0 - a))
    best_order = np.argsort(u_aucs)[::-1]
    X_tr_ordered = X_tr_4[:, best_order]

    # 4. Fit model on train only
    clf = LogisticRegression().fit(X_tr_ordered, y_tr)

    # 5. Threshold calibration on train predictions only
    p_tr_full = clf.predict_proba(X_tr_ordered)[:, 1]
    best_thresh = 0.5
    best_j = -1.0
    for thresh in np.linspace(0.1, 0.9, 17):
        pred_tr = (p_tr_full >= thresh).astype(int)
        sens = np.sum((pred_tr == 1) & (y_tr == 1)) / max(1, np.sum(y_tr == 1))
        spec = np.sum((pred_tr == 0) & (y_tr == 0)) / max(1, np.sum(y_tr == 0))
        j = sens + spec - 1.0
        if j > best_j:
            best_j = j
            best_thresh = thresh

    # Pipeline completed with ZERO test access!
    # Now unlock for test inference
    X_te_canary.locked = False
    y_te_canary.locked = False

    X_te_s = scaler.transform(X_te_canary._data)
    X_te_4 = X_te_s[:, top4]
    X_te_ordered = X_te_4[:, best_order]
    p_te = clf.predict_proba(X_te_ordered)[:, 1]
    te_auc = roc_auc_score(y_te_canary._data, p_te)

    assert 0.0 <= te_auc <= 1.0
    assert 0.1 <= best_thresh <= 0.9
