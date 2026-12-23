"""
Positive-Control Suite for Variational Quantum Classifiers.

Provides synthetic datasets with known non-linear interaction structures:
1. XOR Problem (2-feature non-linear parity embedded in N features).
2. k-Parity Problem (k=2 and k=3 bit parity with distractor features).
3. Pairwise Bilinear Interaction Problem (zero linear marginals, pure pairwise product interaction).

These serve as positive controls to verify that a quantum circuit and optimizer
can genuinely learn multi-qubit entanglement when the data demands it.
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np


def generate_xor_data(
    n_samples: int = 500,
    n_features: int = 4,
    noise: float = 0.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates an XOR dataset embedded in n_features dimensions.
    Features 0 and 1 define the XOR boundary; features 2..n-1 are independent noise.
    Data is scaled to [0, pi] for direct Ry(x) angle encoding.
    """
    rng = np.random.RandomState(seed)
    # Generate points centered around 0 in [-1, 1]
    raw = rng.uniform(-1.0, 1.0, size=(n_samples, n_features))

    # XOR condition on first two features
    y = ((raw[:, 0] > 0.0) ^ (raw[:, 1] > 0.0)).astype(int)

    # Optional label noise
    if noise > 0.0:
        flip_mask = rng.binomial(1, noise, size=n_samples).astype(bool)
        y[flip_mask] = 1 - y[flip_mask]

    # Map raw from [-1, 1] to [0.0, pi] for Ry angle encoding
    X = (raw + 1.0) * (np.pi / 2.0)
    return X, y


def generate_k_parity_data(
    n_samples: int = 500,
    k: int = 2,
    n_features: int = 4,
    noise: float = 0.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates a k-bit parity dataset embedded in n_features dimensions.
    Parity is computed over thresholded values of the first k features:
        y = sum(x_i > median) mod 2 for i in 0..k-1.
    Remaining features k..n_features-1 are uncorrelated distractors.
    Data is scaled to [0, pi] for Ry(x) angle encoding.
    """
    if k > n_features:
        raise ValueError(f"k ({k}) cannot exceed n_features ({n_features})")
    if k not in (2, 3):
        raise ValueError(f"k must be 2 or 3, got {k}")

    rng = np.random.RandomState(seed)
    raw = rng.uniform(-1.0, 1.0, size=(n_samples, n_features))

    bits = (raw[:, :k] > 0.0).astype(int)
    y = np.bitwise_xor.reduce(bits, axis=1)

    if noise > 0.0:
        flip_mask = rng.binomial(1, noise, size=n_samples).astype(bool)
        y[flip_mask] = 1 - y[flip_mask]

    X = (raw + 1.0) * (np.pi / 2.0)
    return X, y


def generate_feature_interaction_data(
    n_samples: int = 500,
    n_features: int = 4,
    noise: float = 0.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates a pairwise bilinear interaction dataset:
        y = sign((x0 - m0)(x1 - m1) + (x2 - m2)(x3 - m3) > 0)
    This dataset has near-zero linear marginal correlation with each individual feature,
    meaning linear classifiers (Logistic Regression) and unentangled 0-CNOT circuits
    collapse to chance level (AUC ~ 0.50), while entangled circuits readily solve it.
    Data is scaled to [0, pi].
    """
    if n_features < 4:
        raise ValueError(f"n_features must be >= 4 for pairwise interaction, got {n_features}")

    rng = np.random.RandomState(seed)
    raw = rng.uniform(-1.0, 1.0, size=(n_samples, n_features))

    interaction = raw[:, 0] * raw[:, 1]
    if n_features >= 4:
        interaction += raw[:, 2] * raw[:, 3]

    y = (interaction > 0.0).astype(int)

    if noise > 0.0:
        flip_mask = rng.binomial(1, noise, size=n_samples).astype(bool)
        y[flip_mask] = 1 - y[flip_mask]

    X = (raw + 1.0) * (np.pi / 2.0)
    return X, y


def get_positive_control_suite(
    n_samples: int = 500,
    seed: int = 42,
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Returns a complete dictionary of standard positive control benchmarks.
    """
    X_xor, y_xor = generate_xor_data(n_samples=n_samples, seed=seed)
    X_p2, y_p2 = generate_k_parity_data(n_samples=n_samples, k=2, seed=seed)
    X_p3, y_p3 = generate_k_parity_data(n_samples=n_samples, k=3, seed=seed)
    X_int, y_int = generate_feature_interaction_data(n_samples=n_samples, seed=seed)

    return {
        "xor": {"X": X_xor, "y": y_xor, "description": "2-bit XOR on wires 0-1"},
        "parity_2": {"X": X_p2, "y": y_p2, "description": "2-bit parity on wires 0-1"},
        "parity_3": {"X": X_p3, "y": y_p3, "description": "3-bit parity on wires 0-2"},
        "feature_interaction": {"X": X_int, "y": y_int, "description": "Bilinear interaction (0*1 + 2*3)"},
    }
