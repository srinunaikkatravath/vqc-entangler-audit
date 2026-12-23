"""
Data Partitioning and Non-IID Heterogeneity Simulation Module.
Handles:
1. Dirichlet Non-IID cohort distribution across K=5 hospital silos (alpha in {0.1, 0.5, 1.0}).
2. Inter-hospital clinical diagnostic label noise injection (eta in {0%, 5%, 10%, 20%}).
3. Demographic Parity Gap evaluation across sensitive patient attributes (e.g., age strata).
"""

from typing import List, Tuple, Dict, Any, Optional
import numpy as np


def partition_dirichlet(
    X: np.ndarray,
    y: np.ndarray,
    K: int = 5,
    alpha: float = 0.5,
    min_samples_per_class: int = 3,
    random_state: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Partition dataset across K clients using a Dirichlet distribution over class labels.
    
    Args:
        X: Feature matrix of shape (N, d).
        y: Binary labels of shape (N,).
        K: Number of client hospital nodes (default: 5).
        alpha: Dirichlet concentration parameter.
               alpha = 1.0 -> moderate non-IID
               alpha = 0.5 -> severe non-IID
               alpha = 0.1 -> extreme / pathological non-IID
        min_samples_per_class: Minimum samples guaranteed per class per client to prevent degenerate collapse.
        random_state: Seed for reproducibility.
        
    Returns:
        List of tuples: [(X_k, y_k, indices_k) for k in range(K)]
    """
    rng = np.random.RandomState(random_state)
    N = len(y)
    client_indices = [[] for _ in range(K)]

    classes = np.unique(y)
    for c in classes:
        idx_c = np.where(y == c)[0]
        rng.shuffle(idx_c)
        n_c = len(idx_c)

        # Ensure minimum samples per client if possible
        min_needed = min_samples_per_class * K
        if n_c > min_needed:
            # Reserve guaranteed samples
            guaranteed = idx_c[:min_needed]
            remaining = idx_c[min_needed:]

            for k in range(K):
                client_indices[k].extend(guaranteed[k * min_samples_per_class : (k + 1) * min_samples_per_class])

            # Distribute remaining samples via Dirichlet proportions
            proportions = rng.dirichlet(np.repeat(alpha, K))
            counts = rng.multinomial(len(remaining), proportions)

            start = 0
            for k in range(K):
                end = start + counts[k]
                client_indices[k].extend(remaining[start:end])
                start = end
        else:
            # Class count is too small for strict reservation, distribute round-robin
            for i, idx in enumerate(idx_c):
                client_indices[i % K].append(idx)

    # Construct partitioned client datasets
    client_datasets = []
    for k in range(K):
        indices_k = np.array(client_indices[k], dtype=int)
        rng.shuffle(indices_k)
        X_k = X[indices_k]
        y_k = y[indices_k]
        client_datasets.append((X_k, y_k, indices_k))

    return client_datasets


def inject_label_noise(
    y: np.ndarray,
    noise_rate: float = 0.0,
    random_state: int = 42,
) -> np.ndarray:
    """
    Simulate inter-hospital diagnostic error and misannotation via symmetric label noise.
    
    Args:
        y: Original ground truth labels (0 or 1).
        noise_rate: Probability eta of flipping label (e.g. 0.0, 0.05, 0.10, 0.20).
        random_state: Seed for reproducibility.
        
    Returns:
        Noisy binary labels array.
    """
    if noise_rate <= 0.0:
        return y.copy()

    rng = np.random.RandomState(random_state)
    y_noisy = y.copy()
    flip_mask = rng.uniform(0.0, 1.0, size=len(y)) < noise_rate
    # Symmetric bit flip: 0 -> 1, 1 -> 0
    y_noisy[flip_mask] = 1 - y_noisy[flip_mask]
    return y_noisy


def compute_demographic_parity_gap(
    y_pred: np.ndarray,
    sensitive_attr: np.ndarray,
) -> float:
    """
    Calculate Demographic Parity Gap:
    Delta_DP = | P(Y_hat = 1 | A = 1) - P(Y_hat = 1 | A = 0) |
    
    Args:
        y_pred: Binary model predictions (0 or 1).
        sensitive_attr: Binary sensitive attribute A (e.g., Age >= 50).
        
    Returns:
        Demographic parity gap as a float in [0, 1].
    """
    y_pred = np.asarray(y_pred, dtype=int)
    attr = np.asarray(sensitive_attr, dtype=int)

    group1 = (attr == 1)
    group0 = (attr == 0)

    p1 = np.mean(y_pred[group1] == 1) if np.sum(group1) > 0 else 0.0
    p0 = np.mean(y_pred[group0] == 1) if np.sum(group0) > 0 else 0.0

    return float(np.abs(p1 - p0))
