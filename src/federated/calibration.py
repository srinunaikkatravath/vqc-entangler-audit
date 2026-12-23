"""
Isotonic Risk Calibration Module for Federated Variational Quantum Classifiers.
Calibrates raw quantum expectation-derived probabilities using non-parametric
Isotonic Regression to eliminate diagnostic miscalibration and ensure reliable
clinical risk stratification.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
from sklearn.isotonic import IsotonicRegression
try:
    from sklearn.metrics._classification import brier_score_loss
except (ImportError, Exception):
    from sklearn.metrics import brier_score_loss

from src.federated.circuit import FederatedVQC
from src.utils import compute_ece


class CalibratedVQC:
    """
    Zero-leakage Isotonic Probability Calibrator for Federated VQCs.
    
    Parameters:
        vqc_model: Trained FederatedVQC model instance.
    """

    def __init__(self, vqc_model: FederatedVQC):
        self.vqc = vqc_model
        self.calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.is_fitted = False

    def fit_calibrator(self, X_val: np.ndarray, y_val: np.ndarray) -> "CalibratedVQC":
        """
        Fit isotonic regression on validation predictions.
        
        Args:
            X_val: Validation clinical feature array.
            y_val: Validation ground truth binary labels.
        """
        raw_probs = self.vqc.predict_proba(X_val)[:, 1]
        self.calibrator.fit(raw_probs, y_val)
        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict calibrated probabilities for test samples.
        Returns array of shape (N, 2).
        """
        raw_probs = self.vqc.predict_proba(X)[:, 1]
        if not self.is_fitted:
            calib_p1 = raw_probs
        else:
            calib_p1 = self.calibrator.predict(raw_probs)
            calib_p1 = np.clip(calib_p1, 0.0, 1.0)

        calib_p0 = 1.0 - calib_p1
        return np.column_stack([calib_p0, calib_p1])

    def evaluate_calibration(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """
        Evaluate Brier score and Expected Calibration Error (ECE) before and after calibration.
        
        Returns:
            Dictionary with uncalibrated and calibrated Brier scores and ECE metrics.
        """
        raw_probs = self.vqc.predict_proba(X_test)[:, 1]
        calib_probs = self.predict_proba(X_test)[:, 1]

        brier_pre = float(brier_score_loss(y_test, raw_probs))
        brier_post = float(brier_score_loss(y_test, calib_probs))

        ece_pre = float(compute_ece(y_test, raw_probs))
        ece_post = float(compute_ece(y_test, calib_probs))

        return {
            "brier_score_uncalibrated": round(brier_pre, 4),
            "brier_score_calibrated": round(brier_post, 4),
            "brier_improvement_pct": round(max(0.0, (brier_pre - brier_post) / max(1e-6, brier_pre) * 100.0), 2),
            "ece_uncalibrated": round(ece_pre, 4),
            "ece_calibrated": round(ece_post, 4),
        }
