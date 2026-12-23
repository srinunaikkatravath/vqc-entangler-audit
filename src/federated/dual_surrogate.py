"""
Dual-Surrogate TreeSHAP Explainability Module for Federated VQCs.
Trains gradient-boosted tree surrogates on global VQC decision manifolds,
computes feature importance vectors via TreeSHAP, and measures explanation
drift (Spearman rho rank correlation) between baseline and post-surgery circuits.
"""

from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor

# Optional xgboost / shap import
try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import shap
    HAS_SHAP = True
except (ImportError, Exception):
    HAS_SHAP = False

from src.federated.circuit import FederatedVQC


class FederatedDualSurrogate:
    """
    Dual-Surrogate Explainability Engine for comparing baseline and pruned quantum circuits.
    
    Parameters:
        feature_names: Optional names of the 4 features (e.g. ['PC1', 'PC2', 'PC3', 'PC4']).
        n_estimators: Trees in surrogate ensemble.
        max_depth: Maximum depth of surrogate trees.
        learning_rate: Learning rate of surrogate trees.
        random_state: Seed for reproducibility.
    """

    def __init__(
        self,
        feature_names: Optional[List[str]] = None,
        n_estimators: int = 50,
        max_depth: int = 3,
        learning_rate: float = 0.1,
        random_state: int = 42,
    ):
        self.feature_names = feature_names if feature_names is not None else [f"Feature_{i}" for i in range(4)]
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.base_attr: Optional[np.ndarray] = None
        self.X_val: Optional[np.ndarray] = None

    def _fit_single_surrogate(
        self,
        vqc_model: FederatedVQC,
        X_train: np.ndarray,
        X_test: np.ndarray,
    ) -> Tuple[Any, np.ndarray]:
        """Train a tree surrogate on VQC soft probabilities and compute feature attributions."""
        train_probs = vqc_model.predict_proba(X_train)[:, 1]
        test_probs = vqc_model.predict_proba(X_test)[:, 1]

        if HAS_XGBOOST:
            surrogate = XGBRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                random_state=self.random_state,
                verbosity=0,
            )
        else:
            surrogate = GradientBoostingRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                random_state=self.random_state,
            )

        surrogate.fit(X_train, train_probs)

        # Compute feature importance via TreeSHAP or surrogate feature_importances_
        if HAS_SHAP:
            try:
                explainer = shap.TreeExplainer(surrogate)
                shap_vals = explainer.shap_values(X_test)
                # Mean absolute SHAP values across test set
                mean_shap = np.mean(np.abs(shap_vals), axis=0)
                return surrogate, mean_shap
            except Exception:
                pass

        # Fallback to normalized feature importances
        return surrogate, np.asarray(surrogate.feature_importances_, dtype=float)

    def fit_surrogates(
        self,
        baseline_vqc: FederatedVQC,
        surgery_vqc: FederatedVQC,
        X_val: np.ndarray,
    ) -> None:
        """Pre-compute baseline and surgical surrogate attributions on validation data."""
        self.X_val = np.asarray(X_val, dtype=float)
        _, self.base_attr = self._fit_single_surrogate(baseline_vqc, self.X_val, self.X_val)
        _, self.surg_attr = self._fit_single_surrogate(surgery_vqc, self.X_val, self.X_val)

    def compute_drift(
        self,
        candidate_vqc: FederatedVQC,
        X_sample: np.ndarray,
    ) -> Dict[str, Any]:
        """Compute attribution rank drift of candidate_vqc relative to baseline."""
        if self.base_attr is None or self.X_val is None:
            raise ValueError("Must call fit_surrogates before compute_drift.")

        _, cand_attr = self._fit_single_surrogate(candidate_vqc, self.X_val, X_sample)
        rho, p_val = spearmanr(self.base_attr, cand_attr)
        if np.isnan(rho):
            rho = 1.0 if np.allclose(self.base_attr, cand_attr) else 0.0

        return {
            "spearman_rho": round(float(rho), 4),
            "p_value": round(float(p_val), 4) if not np.isnan(p_val) else 1.0,
            "attributions": [round(float(v), 4) for v in cand_attr],
        }

    def evaluate_explanation_drift(
        self,
        baseline_vqc: FederatedVQC,
        surgery_vqc: FederatedVQC,
        X_train: np.ndarray,
        X_test: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Evaluate explanation stability between unpruned baseline and surgically modified model.
        
        Returns:
            Dictionary with Spearman rank correlation rho, baseline attributions,
            post-surgery attributions, and top feature agreement.
        """
        _, base_attr = self._fit_single_surrogate(baseline_vqc, X_train, X_test)
        _, surg_attr = self._fit_single_surrogate(surgery_vqc, X_train, X_test)

        # Compute Spearman rank correlation
        rho, p_val = spearmanr(base_attr, surg_attr)
        if np.isnan(rho):
            rho = 1.0 if np.allclose(base_attr, surg_attr) else 0.0

        base_ranking = np.argsort(-base_attr)
        surg_ranking = np.argsort(-surg_attr)
        top1_match = bool(base_ranking[0] == surg_ranking[0])

        return {
            "spearman_rho": round(float(rho), 4),
            "p_value": round(float(p_val), 4) if not np.isnan(p_val) else 1.0,
            "top1_feature_agreement": top1_match,
            "baseline_attributions": [round(float(v), 4) for v in base_attr],
            "surgery_attributions": [round(float(v), 4) for v in surg_attr],
            "feature_names": self.feature_names,
        }
