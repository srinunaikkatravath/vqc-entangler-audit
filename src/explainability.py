"""
Surrogate-Based Quantum Explainability Module with SHAP.
Trains an XGBoost surrogate model to faithfully approximate the VQC prediction manifold,
evaluates fidelity metrics (Agreement %, R^2, Spearman rank correlation),
generates global SHAP importance, beeswarm summary plots, and patient-specific waterfall explanations.
Also compares feature attribution profiles between pure classical XGBoost and the Quantum Surrogate.
"""

import os
from typing import Dict, Any, Tuple, Optional, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import r2_score, mean_absolute_error, brier_score_loss
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from xgboost import XGBRegressor, XGBClassifier

# Safe import for shap with numba compatibility shim if DLL load is restricted on Windows
try:
    import shap
except (ImportError, Exception):
    import types
    numba_mod = types.ModuleType("numba")
    numba_mod.__file__ = "numba.py"
    numba_mod.__path__ = []
    def _decorator(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return lambda f: f
    numba_mod.njit = _decorator
    numba_mod.jit = _decorator
    numba_mod.vectorize = _decorator
    numba_mod.guvectorize = _decorator
    numba_mod.prange = range
    import sys
    sys.modules["numba"] = numba_mod

    numba_typed = types.ModuleType("numba.typed")
    numba_typed.List = list
    numba_typed.Dict = dict
    sys.modules["numba.typed"] = numba_typed
    numba_mod.typed = numba_typed
    import shap

from src.quantum_model import VariationalQuantumClassifier
from src.utils import save_model, save_json, compute_ece


class QuantumSurrogateExplainer:
    """
    Surrogate-based explainability engine for Variational Quantum Classifiers.
    Uses gradient boosted trees (XGBoost) to mirror the quantum decision landscape
    and applies TreeSHAP for global and patient-level risk attribution.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.surrogate_model = None
        self.fidelity_metrics_: Dict[str, Any] = {}
        self.explainer = None
        self.shap_values = None

    def fit_surrogate(
        self,
        vqc_model: VariationalQuantumClassifier,
        X_train: np.ndarray,
        X_test: np.ndarray,
        feature_names: Optional[List[str]] = None,
        save_path: Optional[str] = "results/models/quantum_surrogate.joblib",
    ) -> Dict[str, Any]:
        """
        Train the XGBoost surrogate on VQC soft output probabilities.
        
        Args:
            vqc_model: Trained VariationalQuantumClassifier.
            X_train: Training features corresponding to VQC inputs.
            X_test: Testing features.
            feature_names: Descriptive names for each feature column.
            save_path: Path to save trained surrogate.
        """
        self.feature_names = (
            feature_names if feature_names is not None else [f"Feature_{i+1}" for i in range(X_train.shape[1])]
        )

        # 1. Query VQC to obtain continuous probability landscape
        print("  Querying VQC probabilities for surrogate training...")
        y_train_vqc_prob = vqc_model.predict_proba(X_train)[:, 1]
        y_test_vqc_prob = vqc_model.predict_proba(X_test)[:, 1]

        # 2. Train XGBoost regressor to emulate continuous probabilities
        self.surrogate_model = XGBRegressor(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            random_state=self.random_state,
        )
        self.surrogate_model.fit(X_train, y_train_vqc_prob)

        # 3. Evaluate Fidelity on Unseen Test Partition
        y_surr_test_pred = np.clip(self.surrogate_model.predict(X_test), 0.0, 1.0)

        # Hard label decisions (threshold = 0.5)
        vqc_test_labels = (y_test_vqc_prob >= 0.5).astype(int)
        surr_test_labels = (y_surr_test_pred >= 0.5).astype(int)

        agreement = float(np.mean(vqc_test_labels == surr_test_labels) * 100.0)
        r2 = float(r2_score(y_test_vqc_prob, y_surr_test_pred))
        mae = float(mean_absolute_error(y_test_vqc_prob, y_surr_test_pred))
        rho, _ = spearmanr(y_test_vqc_prob, y_surr_test_pred)

        self.fidelity_metrics_ = {
            "Agreement (%)": round(agreement, 2),
            "R2 Score": round(r2, 4),
            "Spearman Rho": round(float(rho), 4),
            "Mean Absolute Error": round(mae, 4),
        }

        print(f"  Surrogate Fidelity: Agreement={agreement:.1f}% | R^2={r2:.4f} | Spearman rho={rho:.4f} | MAE={mae:.4f}")

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            save_model(self.surrogate_model, save_path)

        # 4. Initialize TreeSHAP
        self.explainer = shap.TreeExplainer(self.surrogate_model)
        self.shap_values = self.explainer(pd.DataFrame(X_test, columns=self.feature_names))

        return self.fidelity_metrics_

    def plot_shap_summary(
        self,
        X_test: np.ndarray,
        save_path: Optional[str] = "results/figures/shap_summary_beeswarm.png",
    ) -> None:
        """Generate SHAP beeswarm summary plot illustrating distribution of impact."""
        df_test = pd.DataFrame(X_test, columns=self.feature_names)
        fig, ax = plt.subplots(figsize=(8, 5))
        plt.sca(ax)
        shap.summary_plot(
            self.shap_values.values,
            df_test,
            show=False,
            plot_type="dot",
        )
        plt.title("Quantum Surrogate: SHAP Summary (Beeswarm) Plot", fontsize=13, weight="bold", pad=12)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

    def plot_global_importance(
        self,
        save_path: Optional[str] = "results/figures/shap_global_importance.png",
    ) -> plt.Figure:
        """Plot global mean absolute SHAP feature importance bar plot."""
        mean_shap = np.mean(np.abs(self.shap_values.values), axis=0)
        df_imp = pd.DataFrame({"Feature": self.feature_names, "Mean |SHAP|": mean_shap})
        df_imp = df_imp.sort_values(by="Mean |SHAP|", ascending=True)

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.barh(df_imp["Feature"], df_imp["Mean |SHAP|"], color="#41b6c4", edgecolor="#225ea8")
        ax.set_xlabel("Mean Absolute SHAP Value (Impact on Model Output)", fontsize=11)
        ax.set_title("Quantum Surrogate: Global Feature Importance", fontsize=13, weight="bold", pad=12)
        ax.grid(axis="x", linestyle=":", alpha=0.6)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
        return fig

    def plot_local_waterfall(
        self,
        sample_idx: int,
        title: Optional[str] = None,
        save_path: Optional[str] = None,
    ) -> None:
        """Generate patient-specific SHAP waterfall plot showing risk drivers."""
        fig = plt.figure(figsize=(8, 4.5))
        shap.plots.waterfall(self.shap_values[sample_idx], show=False)
        if title:
            plt.title(title, fontsize=12, weight="bold", pad=10)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()


def compare_feature_importance(
    classical_xgb: Any,
    surrogate_explainer: QuantumSurrogateExplainer,
    feature_names: List[str],
    save_path: Optional[str] = "results/figures/shap_feature_comparison.png",
) -> pd.DataFrame:
    """
    Compare feature importance rankings between pure Classical XGBoost and Quantum Surrogate.
    """
    # Classical feature importance
    if hasattr(classical_xgb, "feature_importances_"):
        c_imp = classical_xgb.feature_importances_
    else:
        c_imp = np.ones(len(feature_names)) / len(feature_names)

    # Normalize classical to sum to 1
    c_norm = c_imp / np.sum(c_imp)

    # Surrogate mean absolute SHAP
    q_shap = np.mean(np.abs(surrogate_explainer.shap_values.values), axis=0)
    q_norm = q_shap / np.sum(q_shap)

    df_comp = pd.DataFrame({
        "Feature": feature_names,
        "Classical XGBoost Weight": c_norm,
        "Quantum Surrogate SHAP": q_norm,
    })

    # Plot comparative bars
    melted = df_comp.melt(id_vars=["Feature"], var_name="Model Source", value_name="Relative Importance")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(data=melted, x="Feature", y="Relative Importance", hue="Model Source", palette=["#3182bd", "#31a354"], ax=ax)
    ax.set_title("Feature Attribution Comparison: Classical XGBoost vs Quantum Surrogate", fontsize=12, weight="bold", pad=12)
    ax.set_ylabel("Normalized Relative Importance", fontsize=11)
    ax.set_xlabel("Clinical Feature / Component", fontsize=11)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return df_comp


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """
    Calculate Expected Calibration Error (ECE).
    Partitions predictions into n_bins and calculates the weighted average of |acc(bin) - conf(bin)|.
    """
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()
    bin_limits = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)

    for i in range(n_bins):
        bin_lower = bin_limits[i]
        bin_upper = bin_limits[i + 1]
        if i == n_bins - 1:
            in_bin = (y_prob >= bin_lower) & (y_prob <= bin_upper)
        else:
            in_bin = (y_prob >= bin_lower) & (y_prob < bin_upper)

        bin_count = np.sum(in_bin)
        if bin_count > 0:
            bin_acc = np.mean(y_true[in_bin])
            bin_conf = np.mean(y_prob[in_bin])
            ece += (bin_count / n) * np.abs(bin_acc - bin_conf)

    return float(ece)


class ClinicalRiskCalibrator:
    """
    Clinical Risk Calibrator using Non-Parametric Isotonic Regression.
    Converts raw quantum expectation values and uncalibrated probabilities into
    rigorous, clinically reliable disease risk probabilities (0% - 100%).
    """

    def __init__(self):
        self.calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.ece_before_: float = 0.0
        self.ece_after_: float = 0.0
        self.brier_before_: float = 0.0
        self.brier_after_: float = 0.0

    def fit_and_calibrate(
        self,
        y_val: np.ndarray,
        val_probs: np.ndarray,
        y_test: np.ndarray,
        test_probs: np.ndarray,
        train_probs: Optional[np.ndarray] = None,
        y_train: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Fit isotonic regression strictly on held-out validation predictions and transform test set.
        Guarantees zero data leakage from test partition.
        """
        if y_val is None and y_train is not None:
            y_val = y_train
        if val_probs is None and train_probs is not None:
            val_probs = train_probs

        val_probs = np.asarray(val_probs).ravel()
        test_probs = np.asarray(test_probs).ravel()
        y_val = np.asarray(y_val).ravel()
        y_test = np.asarray(y_test).ravel()

        self.calibrator.fit(val_probs, y_val)
        calibrated_test_probs = self.calibrator.predict(test_probs)
        calibrated_test_probs = np.clip(calibrated_test_probs, 0.0, 1.0)

        self.ece_before_ = compute_ece(y_test, test_probs)
        self.ece_after_ = compute_ece(y_test, calibrated_test_probs)
        self.brier_before_ = float(brier_score_loss(y_test, test_probs))
        self.brier_after_ = float(brier_score_loss(y_test, calibrated_test_probs))

        metrics = {
            "ECE Before Calibration": round(self.ece_before_, 4),
            "ECE After Calibration": round(self.ece_after_, 4),
            "ECE Reduction (%)": round(((self.ece_before_ - self.ece_after_) / max(1e-5, self.ece_before_)) * 100.0, 2),
            "Brier Score Before": round(self.brier_before_, 4),
            "Brier Score After": round(self.brier_after_, 4),
        }
        return calibrated_test_probs, metrics

    def plot_calibration_curve(
        self,
        y_test: np.ndarray,
        uncalibrated_probs: np.ndarray,
        calibrated_probs: np.ndarray,
        n_bins: int = 8,
        save_path: Optional[str] = "results/figures/clinical_risk_calibration.png",
    ) -> plt.Figure:
        """Plot reliability diagrams before and after calibration."""
        prob_true_uncal, prob_pred_uncal = calibration_curve(y_test, uncalibrated_probs, n_bins=n_bins, strategy="uniform")
        prob_true_cal, prob_pred_cal = calibration_curve(y_test, calibrated_probs, n_bins=n_bins, strategy="uniform")

        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration (Ideal Clinical Reference)", lw=1.5)
        ax.plot(prob_pred_uncal, prob_true_uncal, "s-", color="#d95f02", lw=2.2, label=f"Uncalibrated VQC (Brier = {self.brier_before_:.3f})")
        ax.plot(prob_pred_cal, prob_true_cal, "o-", color="#1b9e77", lw=2.5, label=f"Isotonic Calibrated (Brier = {self.brier_after_:.3f})")

        ax.set_xlabel("Mean Predicted Disease Probability (Risk Score)", fontsize=11)
        ax.set_ylabel("Empirical Fraction of Positives (Observed Diabetes)", fontsize=11)
        ax.set_title("Clinical Risk Calibration Curve (Reliability Diagram)", fontsize=13, weight="bold", pad=12)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", frameon=True)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
        return fig


class DualSurrogateExplainer:
    """
    Dual-Surrogate Comparative Explainability:
    - Surrogate A: trained on baseline (full) VQC predictions.
    - Surrogate B: trained on surgically compressed VQC predictions.
    
    Computes:
    - Independent TreeSHAP attributions for both models.
    - Feature Importance Drift analysis post-surgery.
    - Explanation Drift Score: Spearman rank correlation between feature attribution profiles.
    - Absolute Spearman |rho| and Kendall Tau rank correlations.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.surrogate_A = QuantumSurrogateExplainer(random_state=random_state)
        self.surrogate_B = QuantumSurrogateExplainer(random_state=random_state + 1)
        self.feature_names: List[str] = []
        self.drift_score_: float = 0.0
        self.abs_drift_score_: float = 0.0
        self.kendall_tau_: float = 0.0
        self.drift_df_: Optional[pd.DataFrame] = None

    def fit(
        self,
        base_vqc: VariationalQuantumClassifier,
        compressed_vqc: VariationalQuantumClassifier,
        X_train: np.ndarray,
        X_test: np.ndarray,
        feature_names: Optional[List[str]] = None,
        save_dir: str = "results/models",
    ) -> Dict[str, Any]:
        """
        Fit both surrogates on their respective quantum classifiers and compute explanation drift metrics.
        """
        self.feature_names = (
            feature_names if feature_names is not None else [f"Feature_{i+1}" for i in range(X_train.shape[1])]
        )

        print("  Fitting Surrogate A (Baseline VQC)...")
        fid_A = self.surrogate_A.fit_surrogate(
            vqc_model=base_vqc,
            X_train=X_train,
            X_test=X_test,
            feature_names=self.feature_names,
            save_path=os.path.join(save_dir, "surrogate_baseline.joblib") if save_dir else None,
        )

        print("  Fitting Surrogate B (Surgically Compressed VQC)...")
        fid_B = self.surrogate_B.fit_surrogate(
            vqc_model=compressed_vqc,
            X_train=X_train,
            X_test=X_test,
            feature_names=self.feature_names,
            save_path=os.path.join(save_dir, "surrogate_compressed.joblib") if save_dir else None,
        )

        # Compute Mean Absolute SHAP for both
        mean_shap_A = np.mean(np.abs(self.surrogate_A.shap_values.values), axis=0)
        mean_shap_B = np.mean(np.abs(self.surrogate_B.shap_values.values), axis=0)

        norm_A = mean_shap_A / np.sum(mean_shap_A)
        norm_B = mean_shap_B / np.sum(mean_shap_B)

        # Explanation Drift Score: Spearman rank correlation between SHAP importances
        rho, _ = spearmanr(norm_A, norm_B)
        tau, _ = kendalltau(norm_A, norm_B)
        self.drift_score_ = float(rho) if not np.isnan(rho) else 1.0
        self.abs_drift_score_ = abs(self.drift_score_)
        self.kendall_tau_ = float(tau) if not np.isnan(tau) else 1.0

        # Feature drift
        drift = np.abs(norm_B - norm_A)

        self.drift_df_ = pd.DataFrame({
            "Feature": self.feature_names,
            "Baseline VQC SHAP": norm_A,
            "Compressed VQC SHAP": norm_B,
            "Absolute Drift": drift,
            "Relative Drift (%)": np.round((drift / np.maximum(1e-4, norm_A)) * 100.0, 2),
        })

        return {
            "Explanation Drift Score (Spearman rho)": round(self.drift_score_, 4),
            "Absolute Spearman rho": round(self.abs_drift_score_, 4),
            "Kendall Tau": round(self.kendall_tau_, 4),
            "Surrogate A Agreement (%)": fid_A["Agreement (%)"],
            "Surrogate A R2": fid_A["R2 Score"],
            "Surrogate B Agreement (%)": fid_B["Agreement (%)"],
            "Surrogate B R2": fid_B["R2 Score"],
        }

    def plot_feature_drift(
        self,
        save_path: Optional[str] = "results/figures/shap_feature_drift.png",
    ) -> plt.Figure:
        """Plot comparative feature importance drift between baseline and surgically compressed models."""
        assert self.drift_df_ is not None, "Must call fit() prior to plotting drift."

        melted = self.drift_df_.melt(
            id_vars=["Feature"],
            value_vars=["Baseline VQC SHAP", "Compressed VQC SHAP"],
            var_name="Model Configuration",
            value_name="Normalized SHAP Importance",
        )

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Panel 1: Side-by-side SHAP importance comparison
        sns.barplot(
            data=melted,
            x="Feature",
            y="Normalized SHAP Importance",
            hue="Model Configuration",
            palette=["#2b5c8f", "#7570b3"],
            ax=ax1,
        )
        ax1.set_title(
            f"Dual-Surrogate SHAP Drift (Drift Score: {self.drift_score_:.3f}, |rho|: {self.abs_drift_score_:.3f})",
            fontsize=12,
            weight="bold",
        )
        ax1.set_ylabel("Relative Feature Attribution", fontsize=11)
        ax1.grid(axis="y", linestyle=":", alpha=0.6)

        # Panel 2: Absolute Drift Barplot
        ax2.bar(
            self.drift_df_["Feature"],
            self.drift_df_["Absolute Drift"],
            color="#e7298a",
            width=0.45,
            edgecolor="#980043",
        )
        ax2.set_title("Absolute Attribution Shift Across Clinical Features", fontsize=12, weight="bold")
        ax2.set_ylabel("|Surrogate B - Surrogate A|", fontsize=11)
        ax2.grid(axis="y", linestyle=":", alpha=0.6)

        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
        return fig


def compute_drift_sensitivity(
    base_vqc: VariationalQuantumClassifier,
    surgery_models: Dict[str, VariationalQuantumClassifier],
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: List[str],
    output_dir: str = "results",
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Sensitivity analysis of Explanation Drift across multiple surgery strengths:
    Mild, Standard, and Progressive Soft Surgery.
    
    Evaluates:
    - Spearman rank correlation rho
    - Kendall Tau tau
    - Mean absolute attribution drift across clinical features
    """
    # 1. Fit base surrogate once
    base_surrogate = QuantumSurrogateExplainer(random_state=random_state)
    base_surrogate.fit_surrogate(base_vqc, X_train, X_test, feature_names=feature_names)
    base_shap = np.mean(np.abs(base_surrogate.shap_values.values), axis=0)
    norm_base = base_shap / np.sum(base_shap)

    records = []
    # Test each surgery strength (ignoring meta-keys like 'Best Soft Surgery')
    valid_strengths = ["Mild Soft Surgery", "Standard Soft Surgery", "Progressive Soft Surgery"]
    for strength_name in valid_strengths:
        if strength_name not in surgery_models:
            continue
        model = surgery_models[strength_name]
        surg_surrogate = QuantumSurrogateExplainer(random_state=random_state + 10)
        surg_surrogate.fit_surrogate(model, X_train, X_test, feature_names=feature_names)
        surg_shap = np.mean(np.abs(surg_surrogate.shap_values.values), axis=0)
        norm_surg = surg_shap / np.sum(surg_shap)

        rho, _ = spearmanr(norm_base, norm_surg)
        tau, _ = kendalltau(norm_base, norm_surg)
        rho_val = float(rho) if not np.isnan(rho) else 1.0
        tau_val = float(tau) if not np.isnan(tau) else 1.0
        drift = np.abs(norm_surg - norm_base)
        mean_drift = float(np.mean(drift))
        max_drift_feat = feature_names[int(np.argmax(drift))]

        records.append({
            "Surgery Strength": strength_name,
            "Spearman rho": round(rho_val, 4),
            "Absolute rho": round(abs(rho_val), 4),
            "Kendall tau": round(tau_val, 4),
            "Mean Absolute Drift": round(mean_drift, 4),
            "Max Drift Feature": max_drift_feat,
            "Explanation Retention": "100% (Zero Drift)" if abs(rho_val - 1.0) < 1e-4 else f"{(rho_val * 100):.1f}%",
        })

    df_sens = pd.DataFrame(records)
    table_dir = os.path.join(output_dir, "tables")
    os.makedirs(table_dir, exist_ok=True)
    df_sens.to_csv(os.path.join(table_dir, "dual_surrogate_sensitivity.csv"), index=False)
    return df_sens

