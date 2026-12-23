"""
Variational Quantum Classifier (VQC) Module for Disease Risk Stratification.
Built using PennyLane classical simulators (default.qubit).
Features:
- Angle Embedding for data encoding.
- Primary Ansatz: Strongly Entangling Layers.
- Secondary Ansatz: Basic Entangler Layers.
- Measurement: Pauli-Z expectation on first qubit with classical bias term.
- Optimizers: COBYLA (default) and Adam.
- Scikit-learn estimator API (fit, predict, predict_proba).
- Training history tracking (loss, accuracy).
- Parameter masking support for adaptive circuit compression / pruning.
"""

import time
from typing import Dict, Any, Optional, Tuple, List, Union
import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin

import pennylane as qml
from src.utils import set_seed, compute_metrics


def sigmoid(z: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Numerically stable sigmoid function."""
    z = np.clip(z, -50.0, 50.0)
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


class VariationalQuantumClassifier(BaseEstimator, ClassifierMixin):
    """
    Research-Grade Variational Quantum Classifier (VQC) for Google Colab CPU execution.
    
    Parameters:
        n_qubits: Number of quantum wires (e.g., 4 or 6).
        n_layers: Depth / number of variational ansatz repetitions (e.g., 1, 2, 3).
        ansatz_type: 'strongly_entangling' (primary) or 'basic_entangler' (secondary).
        optimizer: 'COBYLA' (default, gradient-free, fast) or 'adam' (gradient-based).
        max_iter: Maximum optimization iterations / steps.
        learning_rate: Learning rate for Adam optimizer.
        batch_size: Subsample batch size per step (None for full batch).
        random_state: Random seed for deterministic reproducibility.
    """

    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2,
        ansatz_type: str = "strongly_entangling",
        optimizer: str = "COBYLA",
        max_iter: int = 60,
        learning_rate: float = 0.05,
        batch_size: Optional[int] = 64,
        random_state: int = 42,
        de_entangled_layers: Optional[Union[List[int], Dict[int, Any]]] = None,
    ):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.ansatz_type = ansatz_type.lower()
        self.optimizer = optimizer
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.random_state = random_state
        if isinstance(de_entangled_layers, dict):
            self.de_entangled_layers = dict(de_entangled_layers)
        elif de_entangled_layers is not None:
            self.de_entangled_layers = list(de_entangled_layers)
        else:
            self.de_entangled_layers = {}

        # Internal state
        self.dev = None
        self.qnode = None
        self.weights_ = None
        self.bias_ = 0.0
        self.mask_ = None  # Parameter mask for compression/pruning
        self.history_: Dict[str, List[float]] = {"loss": [], "accuracy": []}
        self.fit_time_: float = 0.0
        self.classes_ = np.array([0, 1])

        self._build_circuit()

    def __getstate__(self):
        """Prepare state for pickle/joblib serialization by omitting unpicklable QNode closures."""
        state = self.__dict__.copy()
        state["dev"] = None
        state["qnode"] = None
        return state

    def __setstate__(self, state):
        """Reconstruct QNode and device after unpickling."""
        self.__dict__.update(state)
        if not hasattr(self, "de_entangled_layers"):
            self.de_entangled_layers = []
        self._build_circuit()

    def _get_omitted_cnots(self, layer_idx: int) -> set:
        """Return the set of CNOT indices (0 to n_qubits - 1) omitted in layer_idx."""
        if not hasattr(self, "de_entangled_layers") or self.de_entangled_layers is None:
            return set()
        
        config = self.de_entangled_layers
        if isinstance(config, (list, tuple, set)):
            if layer_idx in config:
                return set(range(self.n_qubits))
            return set()
        elif isinstance(config, dict):
            if layer_idx not in config:
                return set()
            val = config[layer_idx]
            if isinstance(val, (int, float)):
                if val >= 1.0:
                    return set(range(self.n_qubits))
                elif val <= 0.0:
                    return set()
                num_omit = int(round(val * self.n_qubits))
                # Alternating selection [1, 3, 0, 2] ensures maximal disjoint pair connectivity
                candidates = list(range(1, self.n_qubits, 2)) + list(range(0, self.n_qubits, 2))
                return set(candidates[:num_omit])
            elif isinstance(val, (list, tuple, set)):
                return set(val)
        return set()

    def _build_circuit(self) -> None:
        """Construct PennyLane device and QNode."""
        self.dev = qml.device("default.qubit", wires=self.n_qubits)
        has_de_ent = bool(self.de_entangled_layers)

        @qml.qnode(self.dev, interface="autograd" if self.optimizer.lower() == "adam" else None)
        def circuit(features, weights):
            # 1. State preparation via Angle Embedding
            qml.AngleEmbedding(features, wires=range(self.n_qubits), rotation="Y")

            # 2. Variational Ansatz
            if self.ansatz_type == "strongly_entangling":
                if not has_de_ent:
                    qml.StronglyEntanglingLayers(weights, wires=range(self.n_qubits))
                else:
                    for l in range(self.n_layers):
                        for i in range(self.n_qubits):
                            qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)
                        omitted = self._get_omitted_cnots(l)
                        stride = (l % max(1, self.n_qubits - 1)) + 1
                        for i in range(self.n_qubits):
                            if i not in omitted:
                                qml.CNOT(wires=[i, (i + stride) % self.n_qubits])
            elif self.ansatz_type == "basic_entangler":
                if not has_de_ent:
                    qml.BasicEntanglerLayers(weights, wires=range(self.n_qubits))
                else:
                    for l in range(self.n_layers):
                        for i in range(self.n_qubits):
                            qml.RX(weights[l, i], wires=i)
                        omitted = self._get_omitted_cnots(l)
                        for i in range(self.n_qubits):
                            if i not in omitted:
                                qml.CNOT(wires=[i, (i + 1) % self.n_qubits])
            else:
                raise ValueError(f"Unsupported ansatz_type: {self.ansatz_type}. Choose 'strongly_entangling' or 'basic_entangler'.")

            # 3. Measurement: Expectation of Pauli-Z on first qubit
            return qml.expval(qml.PauliZ(0))

        self.qnode = circuit

    def _init_weights(self) -> np.ndarray:
        """Initialize variational parameters."""
        rng = np.random.RandomState(self.random_state)
        if self.ansatz_type == "strongly_entangling":
            shape = (self.n_layers, self.n_qubits, 3)
            # Uniform initial angles in [0, 2*pi]
            weights = rng.uniform(0.0, 2.0 * np.pi, size=shape)
        elif self.ansatz_type == "basic_entangler":
            shape = (self.n_layers, self.n_qubits)
            weights = rng.uniform(0.0, 2.0 * np.pi, size=shape)
        else:
            raise ValueError(f"Unknown ansatz: {self.ansatz_type}")
        return weights

    @property
    def num_parameters(self) -> int:
        """Total number of trainable rotational parameters (excluding bias)."""
        if self.ansatz_type == "strongly_entangling":
            return self.n_layers * self.n_qubits * 3
        return self.n_layers * self.n_qubits

    @property
    def active_num_parameters(self) -> int:
        """Active parameter count considering pruning mask."""
        if self.mask_ is not None:
            return int(np.sum(self.mask_))
        return self.num_parameters

    @property
    def circuit_depth(self) -> int:
        """Theoretical circuit depth taking soft surgery into account."""
        depth = 0
        for l in range(self.n_layers):
            omitted = self._get_omitted_cnots(l)
            if self.ansatz_type == "strongly_entangling":
                depth += 3  # 3 rotation sublayers
                if len(omitted) < self.n_qubits:
                    depth += 1  # CNOT sublayer
            else:
                depth += 1
                if len(omitted) < self.n_qubits:
                    depth += 1
        return max(1, depth)

    @property
    def entangling_gate_count(self) -> int:
        """Number of active two-qubit entangling gates in circuit."""
        total = 0
        for l in range(self.n_layers):
            omitted = self._get_omitted_cnots(l)
            total += max(0, self.n_qubits - len(omitted))
        return total

    def _forward_sample(self, x: np.ndarray, weights: np.ndarray, bias: float) -> float:
        """Evaluate circuit for a single feature vector."""
        if self.mask_ is not None:
            effective_weights = weights * self.mask_
        else:
            effective_weights = weights
        expval = self.qnode(x, effective_weights)
        return float(expval) + bias

    def _predict_raw(self, X: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
        """Compute raw expectation values f(x) = <Z_0> + bias for a batch."""
        if self.mask_ is not None:
            eff_weights = weights * self.mask_
        else:
            eff_weights = weights
            
        outputs = np.zeros(len(X), dtype=float)
        for i, x in enumerate(X):
            outputs[i] = float(self.qnode(x, eff_weights)) + bias
        return outputs

    def fit(self, X: np.ndarray, y: np.ndarray, mask: Optional[np.ndarray] = None) -> "VariationalQuantumClassifier":
        """
        Train the VQC model using the selected optimizer.
        
        Args:
            X: Training feature matrix (scaled to [0, pi]). Shape (N, n_qubits).
            y: Binary target vector (0 or 1).
            mask: Optional boolean parameter mask for fine-tuning after pruning.
        """
        set_seed(self.random_state)
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        assert X.shape[1] == self.n_qubits, f"Feature dimension {X.shape[1]} != n_qubits {self.n_qubits}"

        self.mask_ = mask
        if self.weights_ is None:
            self.weights_ = self._init_weights()
            # Initialize bias to class prior log-odds
            p_pos = np.mean(y == 1)
            self.bias_ = float(np.log(p_pos / max(1e-4, 1.0 - p_pos)))

        if self.mask_ is not None:
            self.weights_ = self.weights_ * self.mask_

        self.history_ = {"loss": [], "accuracy": []}
        t0 = time.time()

        if self.optimizer.upper() == "COBYLA":
            self._fit_cobyla(X, y)
        elif self.optimizer.lower() == "adam":
            self._fit_adam(X, y)
        else:
            raise ValueError(f"Unsupported optimizer: {self.optimizer}. Use 'COBYLA' or 'adam'.")

        self.fit_time_ = time.time() - t0

        # Calibrate optimal decision threshold on training set for balanced F1 and Accuracy
        train_probs = self.predict_proba(X)[:, 1]
        best_score, best_th = -1.0, 0.5
        for th in np.linspace(0.30, 0.70, 41):
            preds = (train_probs >= th).astype(int)
            f1 = 2 * np.sum((preds == 1) & (y == 1)) / max(1, np.sum(preds == 1) + np.sum(y == 1))
            acc = np.mean(preds == y)
            score = (f1 + acc) / 2.0
            if score > best_score:
                best_score = score
                best_th = th
        self.threshold_ = float(best_th)

        return self

    def _fit_cobyla(self, X: np.ndarray, y: np.ndarray) -> None:
        """Optimize parameters using gradient-free COBYLA (highly stable on CPU simulator)."""
        w_shape = self.weights_.shape
        init_bias = self.bias_
        init_params = np.append(self.weights_.flatten(), init_bias)

        # Class-weighting factor to account for diabetes class imbalance
        pos_weight = float(np.sum(y == 0)) / max(1.0, float(np.sum(y == 1)))

        step_counter = 0

        def cost_func(params):
            nonlocal step_counter
            w = params[:-1].reshape(w_shape)
            b = params[-1]
            if self.mask_ is not None:
                w = w * self.mask_

            # Subsample mini-batch if requested for speed
            if self.batch_size is not None and self.batch_size < len(X):
                rng = np.random.RandomState(self.random_state + step_counter)
                idx = rng.choice(len(X), size=self.batch_size, replace=False)
                X_batch, y_batch = X[idx], y[idx]
            else:
                X_batch, y_batch = X, y

            raw_scores = self._predict_raw(X_batch, w, b)
            probs = sigmoid(raw_scores)
            probs = np.clip(probs, 1e-7, 1.0 - 1e-7)

            # Class-weighted binary cross-entropy loss
            loss = -np.mean(pos_weight * y_batch * np.log(probs) + (1 - y_batch) * np.log(1 - probs))

            # Record periodic telemetry
            preds = (probs >= 0.5).astype(int)
            acc = np.mean(preds == y_batch)
            self.history_["loss"].append(float(loss))
            self.history_["accuracy"].append(float(acc))

            step_counter += 1
            return loss

        # Run SciPy COBYLA minimization
        res = minimize(
            cost_func,
            init_params,
            method="COBYLA",
            options={"maxiter": self.max_iter, "rhobeg": 0.3},
        )

        final_w = res.x[:-1].reshape(w_shape)
        if self.mask_ is not None:
            final_w = final_w * self.mask_
        self.weights_ = final_w
        self.bias_ = float(res.x[-1])

    def _fit_adam(self, X: np.ndarray, y: np.ndarray) -> None:
        """Optimize parameters using PennyLane Adam gradient descent."""
        # Using PennyLane autograd numpy wrapper
        import pennylane.numpy as pnp

        w_pnp = pnp.array(self.weights_, requires_grad=True)
        b_pnp = pnp.array(self.bias_, requires_grad=True)
        opt = qml.AdamOptimizer(stepsize=self.learning_rate)

        def cost_fn(weights, bias, X_b, y_b):
            if self.mask_ is not None:
                weights = weights * self.mask_
            loss = 0.0
            for xi, yi in zip(X_b, y_b):
                raw = self.qnode(xi, weights) + bias
                # Numerically stable sigmoid BCE
                p = 1.0 / (1.0 + pnp.exp(-raw))
                p = pnp.clip(p, 1e-7, 1.0 - 1e-7)
                loss = loss - (yi * pnp.log(p) + (1.0 - yi) * pnp.log(1.0 - p))
            return loss / len(X_b)

        batch_sz = self.batch_size if self.batch_size is not None else min(32, len(X))

        for step in range(self.max_iter):
            rng = np.random.RandomState(self.random_state + step)
            idx = rng.choice(len(X), size=batch_sz, replace=False)
            X_b, y_b = X[idx], y[idx]

            (w_pnp, b_pnp), loss_val = opt.step_and_cost(lambda w, b: cost_fn(w, b, X_b, y_b), w_pnp, b_pnp)

            # Record telemetry
            raws = np.array([float(self.qnode(xi, w_pnp)) + float(b_pnp) for xi in X_b])
            probs = sigmoid(raws)
            preds = (probs >= 0.5).astype(int)
            acc = float(np.mean(preds == y_b))

            self.history_["loss"].append(float(loss_val))
            self.history_["accuracy"].append(acc)

        self.weights_ = np.array(w_pnp)
        if self.mask_ is not None:
            self.weights_ = self.weights_ * self.mask_
        self.bias_ = float(b_pnp)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Compute class probabilities for input features.
        
        Args:
            X: Matrix of angle-encoded features, shape (N, n_qubits).
            
        Returns:
            Probabilities matrix, shape (N, 2).
        """
        X = np.asarray(X, dtype=float)
        raw_scores = self._predict_raw(X, self.weights_, self.bias_)
        pos_probs = sigmoid(raw_scores)
        pos_probs = np.clip(pos_probs, 0.0, 1.0)
        neg_probs = 1.0 - pos_probs
        return np.column_stack([neg_probs, pos_probs])

    def predict(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """Predict binary classification labels using calibrated threshold."""
        th = threshold if threshold is not None else getattr(self, "threshold_", 0.5)
        probs = self.predict_proba(X)[:, 1]
        return (probs >= th).astype(int)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Calculate classification accuracy."""
        preds = self.predict(X)
        return float(np.mean(preds == np.asarray(y, dtype=int)))
