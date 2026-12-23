"""
Federated Server Module for Surgery-Aware Federated Aggregation (SA-FedAvg).
Coordinates cross-silo rounds, performs dual-stream consensus over both
continuous variational rotation angles and discrete topological surgery masks,
and evaluates global test set performance.
"""

from typing import Dict, Any, Optional, Tuple, List
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    average_precision_score,
    brier_score_loss,
)

from src.federated.circuit import FederatedVQC
from src.federated.non_iid import compute_demographic_parity_gap


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        bin_mask = (probs >= bin_edges[i]) & (
            probs < bin_edges[i + 1] if i < n_bins - 1 else probs <= bin_edges[i + 1]
        )
        if np.sum(bin_mask) > 0:
            bin_acc = np.mean(y_true[bin_mask])
            bin_conf = np.mean(probs[bin_mask])
            ece += (np.sum(bin_mask) / n) * np.abs(bin_acc - bin_conf)
    return float(ece)


class FederatedServer:
    """
    Central orchestrator implementing Surgery-Aware Federated Aggregation (SA-FedAvg).
    
    Parameters:
        X_test: Holdout clinical test features (N_test, 4).
        y_test: Holdout clinical ground truth labels (N_test,).
        sensitive_attr_test: Optional test demographic attribute for fairness tracking.
        surgery_threshold: Consensus voting threshold tau_surgery in (0, 1] (default: 0.5).
        n_qubits: Number of quantum wires.
        n_layers: Depth of variational ansatz.
        kappa: Scaling factor for sigmoid mapping.
        random_state: Seed for reproducibility.
    """

    def __init__(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        sensitive_attr_test: Optional[np.ndarray] = None,
        surgery_threshold: float = 0.5,
        n_qubits: int = 4,
        n_layers: int = 2,
        kappa: float = 1.0,
        random_state: int = 42,
    ):
        self.X_test = np.asarray(X_test, dtype=float)
        self.y_test = np.asarray(y_test, dtype=int)
        self.sensitive_attr_test = sensitive_attr_test
        self.surgery_threshold = float(surgery_threshold)
        self.n_qubits = int(n_qubits)
        self.n_layers = int(n_layers)
        self.kappa = float(kappa)
        self.random_state = int(random_state)

        self.global_vqc = FederatedVQC(
            n_qubits=self.n_qubits,
            n_layers=self.n_layers,
            kappa=self.kappa,
            random_state=self.random_state,
        )
        self.global_param_mask = None
        self.history: List[Dict[str, Any]] = []

    def aggregate(self, client_payloads: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Execute Surgery-Aware Federated Aggregation (SA-FedAvg).
        
        Tier 1: Topological Consensus via sample-weighted majority voting on CNOT masks.
        Tier 2: Mask-Aware Parameter Averaging over variational parameters.
        """
        total_samples = sum(p["num_samples"] for p in client_payloads)
        assert total_samples > 0, "Total client samples must be positive."

        # --- Tier 1: Topological Consensus on CNOT Mask ---
        weighted_mask_votes = np.zeros(8, dtype=float)
        for p in client_payloads:
            weight = p["num_samples"] / total_samples
            weighted_mask_votes += weight * p["cnot_mask"]

        # Consensus mask: CNOT is active if weighted vote >= tau_surgery
        consensus_cnot_mask = (weighted_mask_votes >= self.surgery_threshold).astype(int)

        # --- Tier 2: Mask-Aware Parameter Averaging ---
        aggregated_weights = np.zeros_like(self.global_vqc.weights, dtype=float)
        aggregated_bias = 0.0

        for p in client_payloads:
            weight = p["num_samples"] / total_samples
            aggregated_weights += weight * p["weights"]
            aggregated_bias += weight * p["bias"]

        # Apply global parameter mask if present (for magnitude pruning)
        if self.global_param_mask is not None:
            aggregated_weights = aggregated_weights * self.global_param_mask

        # Update global model
        self.global_vqc.weights = aggregated_weights
        self.global_vqc.bias = float(aggregated_bias)
        self.global_vqc.update_mask(consensus_cnot_mask)

        # Track client mask disagreement frequency relative to consensus
        disagreement_freq = float(
            np.mean([np.abs(p["cnot_mask"] - consensus_cnot_mask) for p in client_payloads])
        )

        return {
            "consensus_cnot_mask": consensus_cnot_mask,
            "weighted_mask_votes": weighted_mask_votes,
            "active_cnots": int(np.sum(consensus_cnot_mask)),
            "disagreement_frequency": round(disagreement_freq, 4),
        }

    def evaluate(self, threshold: Optional[float] = None) -> Dict[str, Any]:
        """
        Evaluate current global model on holdout test set with comprehensive clinical metrics.
        
        Returns:
            Dictionary containing standard clinical metrics, MCC, AUPRC, Specificity,
            Sensitivity at 90% Specificity, ECE, Brier score, and fairness gap.
        """
        probs = self.global_vqc.predict_proba(self.X_test)[:, 1]

        # Use tuned threshold or default
        th = self.global_vqc.threshold if threshold is None else threshold
        preds = (probs >= th).astype(int)

        acc = float(accuracy_score(self.y_test, preds))
        prec = float(precision_score(self.y_test, preds, zero_division=0))
        rec = float(recall_score(self.y_test, preds, zero_division=0))
        f1 = float(f1_score(self.y_test, preds, zero_division=0))

        # Matthews Correlation Coefficient
        mcc = float(matthews_corrcoef(self.y_test, preds))

        # Specificity = TN / (TN + FP)
        tn = int(np.sum((self.y_test == 0) & (preds == 0)))
        fp = int(np.sum((self.y_test == 0) & (preds == 1)))
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

        # Sensitivity at 90% Specificity
        # Scan operating thresholds to find maximum sensitivity where specificity >= 0.90
        eval_ths = np.linspace(0.0, 1.0, 101)
        sens_at_90_spec = 0.0
        for t in eval_ths:
            t_preds = (probs >= t).astype(int)
            t_tn = np.sum((self.y_test == 0) & (t_preds == 0))
            t_fp = np.sum((self.y_test == 0) & (t_preds == 1))
            t_spec = float(t_tn / (t_tn + t_fp)) if (t_tn + t_fp) > 0 else 0.0
            if t_spec >= 0.90:
                t_tp = np.sum((self.y_test == 1) & (t_preds == 1))
                t_fn = np.sum((self.y_test == 1) & (t_preds == 0))
                t_sens = float(t_tp / (t_tp + t_fn)) if (t_tp + t_fn) > 0 else 0.0
                if t_sens > sens_at_90_spec:
                    sens_at_90_spec = t_sens

        try:
            auc = float(roc_auc_score(self.y_test, probs))
        except Exception:
            auc = 0.5

        try:
            auprc = float(average_precision_score(self.y_test, probs))
        except Exception:
            auprc = 0.0

        ece = compute_ece(probs, self.y_test, n_bins=10)
        brier = float(brier_score_loss(self.y_test, probs))

        # Demographic Parity Gap
        if self.sensitive_attr_test is not None:
            dp_gap = compute_demographic_parity_gap(preds, self.sensitive_attr_test)
        else:
            dp_gap = 0.0

        metrics = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "specificity": round(specificity, 4),
            "f1": round(f1, 4),
            "mcc": round(mcc, 4),
            "roc_auc": round(auc, 4),
            "auprc": round(auprc, 4),
            "sens_at_90_spec": round(sens_at_90_spec, 4),
            "ece": round(ece, 4),
            "brier_score": round(brier, 4),
            "active_cnots": self.global_vqc.active_cnot_count,
            "demographic_parity_gap": round(dp_gap, 4),
            "threshold": round(th, 3),
        }
        return metrics

    def calibrate_threshold(self, X_val: np.ndarray, y_val: np.ndarray) -> float:
        """Calibrate decision threshold to optimize Balanced Accuracy while preserving clinical recall."""
        val_probs = self.global_vqc.predict_proba(X_val)[:, 1]
        best_score = -1.0
        best_th = 0.5

        for th in np.linspace(0.30, 0.70, 41):
            preds = (val_probs >= th).astype(int)
            rec = recall_score(y_val, preds, zero_division=0)
            prec = precision_score(y_val, preds, zero_division=0)
            f1 = f1_score(y_val, preds, zero_division=0)
            # Specificity (True Negative Rate)
            spec = np.mean(preds[y_val == 0] == 0) if np.sum(y_val == 0) > 0 else 0.0
            bacc = (rec + spec) / 2.0

            # Penalize degenerate trivial predictors (predicting all 1s or all 0s)
            if rec >= 0.50 and spec >= 0.30:
                score = 0.6 * bacc + 0.4 * f1
            else:
                score = 0.5 * bacc

            if score > best_score:
                best_score = score
                best_th = th

        self.global_vqc.threshold = float(best_th)
        return float(best_th)
