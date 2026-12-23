"""
Hospital Client Module for Federated Quantum Machine Learning.
Simulates a localized healthcare institution executing local VQC training with
clinical weighted cross-entropy, calculating Composite Layer Vitality Scores,
and executing local Soft Circuit Surgery prior to federated upload.
"""

from typing import Dict, Any, Optional, Tuple, List, Union
import numpy as np
from scipy.optimize import minimize

from src.federated.circuit import FederatedVQC, sigmoid


class HospitalClient:
    """
    Simulated hospital node in cross-silo federated learning.
    
    Parameters:
        client_id: Unique integer identifier for the hospital silo.
        X_train: Local patient feature vectors in [0, pi] (N_k, 4).
        y_train: Local diagnostic labels with potential label noise (N_k,).
        sensitive_attr: Optional binary demographic attribute (e.g., Age >= 50).
        pos_weight: Loss weight multiplier for positive class (clinical false-negative penalty).
        pos_weight_bounds: (min_w, max_w) bounds for square-root class weighting.
        lambda_reg: L2 regularization strength for variational weights.
        cobyla_rhobeg: Initial step size for COBYLA optimizer.
        cobyla_tol: Convergence tolerance for COBYLA.
        cobyla_min_iter: Minimum optimization steps for COBYLA.
        n_qubits: Number of quantum wires.
        n_layers: Depth of variational ansatz.
        kappa: Scaling factor for sigmoid mapping.
        random_state: Random seed for local operations.
    """

    def __init__(
        self,
        client_id: int,
        X_train: np.ndarray,
        y_train: np.ndarray,
        sensitive_attr: Optional[np.ndarray] = None,
        pos_weight: Optional[float] = None,
        pos_weight_bounds: Tuple[float, float] = (1.0, 1.8),
        lambda_reg: float = 1e-4,
        cobyla_rhobeg: float = 0.2,
        cobyla_tol: float = 1e-3,
        cobyla_min_iter: int = 30,
        n_qubits: int = 4,
        n_layers: int = 2,
        kappa: float = 1.0,
        random_state: int = 42,
    ):
        self.client_id = client_id
        self.X_train = np.asarray(X_train, dtype=float)
        self.y_train = np.asarray(y_train, dtype=int)
        self.sensitive_attr = sensitive_attr
        self.random_state = random_state + client_id
        self.num_samples = len(self.y_train)
        self.lambda_reg = float(lambda_reg)
        self.cobyla_rhobeg = float(cobyla_rhobeg)
        self.cobyla_tol = float(cobyla_tol)
        self.cobyla_min_iter = int(cobyla_min_iter)
        self.kappa = float(kappa)

        # Calibrated clinical positive class weighting (square-root scaling to prevent class-imbalance collapse)
        n_pos = max(1, int(np.sum(self.y_train == 1)))
        n_neg = max(1, int(np.sum(self.y_train == 0)))
        if pos_weight is None:
            w_min, w_max = pos_weight_bounds
            self.pos_weight = float(np.clip(np.sqrt(n_neg / n_pos), w_min, w_max))
        else:
            self.pos_weight = float(pos_weight)

        self.vqc = FederatedVQC(
            n_qubits=n_qubits,
            n_layers=n_layers,
            kappa=self.kappa,
            random_state=self.random_state,
        )

    def synchronize(
        self,
        global_weights: np.ndarray,
        global_bias: float,
        global_cnot_mask: np.ndarray,
        param_mask: Optional[np.ndarray] = None,
    ) -> None:
        """Receive global model parameters and consensus surgery mask from server."""
        self.vqc.weights = np.copy(global_weights)
        self.vqc.bias = float(global_bias)
        self.vqc.param_mask = None if param_mask is None else np.copy(param_mask)
        self.vqc.update_mask(global_cnot_mask)

    def _optimize(self, max_iter: int, param_mask: Optional[np.ndarray] = None) -> None:
        """Internal optimization routine using weighted binary cross-entropy."""
        w_shape = self.vqc.weights.shape
        init_params = np.append(self.vqc.weights.flatten(), self.vqc.bias)

        def objective(p):
            weights_flat = p[:-1]
            bias = p[-1]
            weights = weights_flat.reshape(w_shape)

            if param_mask is not None:
                eff_weights = weights * param_mask
            else:
                eff_weights = weights

            # Vectorized circuit evaluation for massive speedup
            try:
                expvals = np.asarray(self.vqc.qnode(self.X_train, eff_weights), dtype=float)
                raw = expvals + bias
            except Exception:
                raw = np.array([float(self.vqc.qnode(x, eff_weights)) + bias for x in self.X_train])

            probs = sigmoid(raw, kappa=self.kappa)
            probs = np.clip(probs, 1e-6, 1.0 - 1e-6)

            # Weighted binary cross-entropy with parameterized L2 regularization
            bce_loss = -np.mean(
                self.pos_weight * self.y_train * np.log(probs)
                + (1.0 - self.y_train) * np.log(1.0 - probs)
            )
            l2_reg = self.lambda_reg * np.sum(eff_weights ** 2)
            return float(bce_loss + l2_reg)

        # Run optimization (minimum bounds configurable via cobyla_min_iter)
        opt_iter = max(self.cobyla_min_iter, max_iter)
        res = minimize(
            objective,
            init_params,
            method="COBYLA",
            options={"maxiter": opt_iter, "rhobeg": self.cobyla_rhobeg, "tol": self.cobyla_tol},
        )

        new_w = res.x[:-1].reshape(w_shape)
        if param_mask is not None:
            new_w = new_w * param_mask
        self.vqc.weights = new_w
        self.vqc.bias = float(res.x[-1])

    def train_local(
        self,
        max_iter: int = 30,
        surgery_mode: Optional[str] = None,
        finetune_epochs: int = 15,
    ) -> Dict[str, Any]:
        """
        Execute local client-side optimization using clinical weighted cross-entropy.
        
        Args:
            max_iter: Local optimization iterations prior to surgery.
            surgery_mode: None, 'mild', or 'standard'.
            finetune_epochs: Local fine-tuning steps executed after CNOT surgery.
                          
        Returns:
            Dictionary payload for federated upload.
        """
        param_mask = self.vqc.param_mask

        # 1. Primary local optimization pass
        self._optimize(max_iter=max_iter, param_mask=param_mask)

        # 2. Local Soft Circuit Surgery & Post-Surgery Fine-Tuning
        vitality_scores = self.vqc.compute_layer_vitality_score(self.X_train)
        if surgery_mode in ["mild", "standard"]:
            # Excise physical CNOT gates from circuit tape based on vitality scores
            self.vqc.apply_surgery(surgery_type=surgery_mode)

            # Fine-tune remaining rotation parameters on surgically trimmed circuit
            if finetune_epochs > 0:
                self._optimize(max_iter=finetune_epochs, param_mask=param_mask)

        # 3. Return upload payload to coordinator
        return {
            "client_id": self.client_id,
            "weights": np.copy(self.vqc.weights),
            "bias": float(self.vqc.bias),
            "cnot_mask": np.copy(self.vqc.cnot_mask),
            "num_samples": self.num_samples,
            "param_mask": None if param_mask is None else np.copy(param_mask),
            "vitality_scores": vitality_scores,
        }
