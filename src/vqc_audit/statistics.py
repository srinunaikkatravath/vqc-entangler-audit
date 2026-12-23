"""
Statistical Audit and Equivalence Testing Module.

Provides:
1. Two One-Sided Tests (TOST) for statistical equivalence within a +/- Delta margin.
2. Paired hypothesis testing (Student's paired t-test and Wilcoxon signed-rank test).
3. Student's t-based 95% Confidence Intervals.
4. Holm-Bonferroni family-wise error rate correction.
"""

from typing import Tuple, List, Union, Dict, Any, Optional
import numpy as np
from scipy import stats


def tost_equivalence(
    diff_array: Union[List[float], np.ndarray],
    margin: float = 0.02,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Performs Two One-Sided Tests (TOST) for statistical equivalence within [-margin, +margin].
    
    H0: |mu| >= margin (models are meaningfully different)
    H1: -margin < mu < margin (models are functionally equivalent)
    
    Returns:
        Dictionary with p_tost, is_equivalent, t1, t2, mean_diff, sem, df, ci95.
    """
    diffs = np.asarray(diff_array, dtype=np.float64)
    n = len(diffs)
    if n < 2:
        raise ValueError(f"TOST requires at least 2 paired observations, got {n}")

    mean_d = float(np.mean(diffs))
    sem = float(stats.sem(diffs))
    df = n - 1

    if sem == 0.0 or np.isclose(sem, 0.0):
        # All differences are identical
        if abs(mean_d) < margin:
            return {
                "mean_diff": mean_d,
                "sem": 0.0,
                "df": df,
                "ci95": 0.0,
                "t1": np.inf,
                "t2": -np.inf,
                "p1": 0.0,
                "p2": 0.0,
                "p_tost": 0.0,
                "is_equivalent": True,
                "margin": margin,
            }
        else:
            return {
                "mean_diff": mean_d,
                "sem": 0.0,
                "df": df,
                "ci95": 0.0,
                "t1": -np.inf,
                "t2": np.inf,
                "p1": 1.0,
                "p2": 1.0,
                "p_tost": 1.0,
                "is_equivalent": False,
                "margin": margin,
            }

    # Test 1: H01: mu <= -margin vs H11: mu > -margin
    t1 = (mean_d - (-margin)) / sem
    p1 = 1.0 - stats.t.cdf(t1, df=df)

    # Test 2: H02: mu >= +margin vs H12: mu < +margin
    t2 = (mean_d - margin) / sem
    p2 = stats.t.cdf(t2, df=df)

    p_tost = float(max(p1, p2))
    ci95 = float(stats.t.ppf(1.0 - alpha / 2.0, df=df) * sem)

    return {
        "mean_diff": mean_d,
        "sem": sem,
        "df": df,
        "ci95": ci95,
        "t1": float(t1),
        "t2": float(t2),
        "p1": float(p1),
        "p2": float(p2),
        "p_tost": p_tost,
        "is_equivalent": bool(p_tost < alpha),
        "margin": margin,
    }


def paired_statistical_test(
    scores_a: Union[List[float], np.ndarray],
    scores_b: Union[List[float], np.ndarray],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Computes paired difference statistics between two sets of paired observations (e.g. across seeds):
    - Paired difference: scores_a - scores_b
    - Mean difference and Student's t 95% Confidence Interval
    - Student's paired t-test p-value
    - Wilcoxon signed-rank test p-value
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)

    if len(a) != len(b):
        raise ValueError(f"Input arrays must have identical length, got {len(a)} and {len(b)}")
    n = len(a)
    if n < 2:
        raise ValueError(f"Paired testing requires at least 2 observations, got {n}")

    diff = a - b
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1))
    sem = float(stats.sem(diff))
    df = n - 1

    ci95 = float(stats.t.ppf(1.0 - alpha / 2.0, df=df) * sem) if sem > 0.0 else 0.0

    if np.allclose(diff, 0.0):
        p_ttest = 1.0
        p_wilcoxon = 1.0
    else:
        # Paired t-test
        p_ttest = float(stats.ttest_rel(a, b).pvalue)

        # Wilcoxon signed-rank test
        non_zero = diff[~np.isclose(diff, 0.0)]
        if len(non_zero) < 5:
            # For small non-zero differences, fall back to exact or t-test
            p_wilcoxon = p_ttest
        else:
            try:
                res = stats.wilcoxon(diff, alternative="two-sided")
                p_wilcoxon = float(res.pvalue)
            except Exception:
                p_wilcoxon = p_ttest

    return {
        "n": n,
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "sem": sem,
        "ci95": ci95,
        "p_ttest": p_ttest,
        "p_wilcoxon": p_wilcoxon,
        "is_significant_ttest": bool(p_ttest < alpha),
        "is_significant_wilcoxon": bool(p_wilcoxon < alpha),
    }


def holm_bonferroni(p_values: Union[List[float], np.ndarray]) -> np.ndarray:
    """
    Applies the Holm-Bonferroni step-down procedure to adjust a list of p-values
    for family-wise error rate control.
    """
    p_vals = np.asarray(p_values, dtype=np.float64)
    m = len(p_vals)
    if m == 0:
        return np.array([])
    if m == 1:
        return p_vals

    sort_indices = np.argsort(p_vals)
    sorted_p = p_vals[sort_indices]

    adjusted = np.zeros(m, dtype=np.float64)
    cum_max = 0.0
    for k in range(m):
        raw_adj = sorted_p[k] * (m - k)
        raw_adj = min(1.0, max(cum_max, raw_adj))
        cum_max = raw_adj
        adjusted[k] = raw_adj

    # Unsort back to original input order
    original_order_adjusted = np.zeros(m, dtype=np.float64)
    original_order_adjusted[sort_indices] = adjusted
    return original_order_adjusted
