"""
Generate Publication-Quality Visualizations for the Federated Quantum Circuit Surgery Paper.
Generates:
1. figures/federated_recall_and_cnot_comparison.png: Cross-dataset Recall Retention and CNOT compression.
2. figures/federated_diagnostic_accuracy_auc.png: Diagnostic Accuracy and ROC-AUC comparisons.
3. figures/federated_treeshap_explanation_drift.png: Dual-Surrogate TreeSHAP Spearman rho stability.
4. figures/federated_isotonic_calibration_brier.png: Pre- vs. Post-calibration Brier reliability.
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

os.environ["MPLCONFIGDIR"] = os.path.abspath(".matplotlib")
os.makedirs(".matplotlib", exist_ok=True)
os.makedirs("figures", exist_ok=True)

MASTER_CSV = "results/federated/master_federated_benchmark_a0.5_n5.csv"


def plot_all():
    df = pd.read_csv(MASTER_CSV)
    sns.set_theme(style="whitegrid", font="sans-serif")

    dataset_map = {
        "pima": "Pima Diabetes",
        "breast_cancer": "Breast Cancer",
        "heart_disease": "Heart Disease",
        "kidney_disease": "Kidney Disease",
    }
    df["Dataset_Clean"] = df["Dataset"].map(dataset_map)

    palette = {
        "Standard FedAvg VQC (Baseline)": "#2b5c8f",
        "Fed-Magnitude Pruning (20%)": "#4c9c82",
        "SA-FedAvg Standard Surgery": "#d95f02",
        "SA-FedAvg Mild Soft Surgery (Ours)": "#7570b3",
    }

    # 1. Recall Retention & Active CNOTs (Dual Panel)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    # Left: Recall Retention %
    sns.barplot(
        data=df,
        x="Dataset_Clean",
        y="Recall_Retention_%",
        hue="Model",
        palette=palette,
        ax=axes[0],
        edgecolor="black",
        linewidth=0.8,
    )
    axes[0].set_title("(a) Clinical Recall Retention Across Silos", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Clinical Healthcare Domain", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Recall Retention (%)", fontsize=11, fontweight="bold")
    axes[0].set_ylim(40, 130)
    axes[0].axhline(100.0, color="red", linestyle="--", linewidth=1.2, alpha=0.8, label="100% Target Baseline")
    axes[0].legend(loc="upper left", fontsize=8)

    # Right: Active CNOT Gate Overhead
    sns.barplot(
        data=df,
        x="Dataset_Clean",
        y="CNOTs",
        hue="Model",
        palette=palette,
        ax=axes[1],
        edgecolor="black",
        linewidth=0.8,
    )
    axes[1].set_title("(b) Physical Two-Qubit CNOT Gate Overhead", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Clinical Healthcare Domain", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Active CNOT Count", fontsize=11, fontweight="bold")
    axes[1].set_ylim(0, 10)
    axes[1].legend().remove()

    plt.tight_layout()
    out1 = "figures/federated_recall_and_cnot_comparison.png"
    plt.savefig(out1, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out1}")

    # 2. Diagnostic Accuracy & ROC-AUC (Dual Panel)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    sns.barplot(
        data=df,
        x="Dataset_Clean",
        y="accuracy",
        hue="Model",
        palette=palette,
        ax=axes[0],
        edgecolor="black",
        linewidth=0.8,
    )
    axes[0].set_title("(a) Multi-Hospital Diagnostic Accuracy", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Clinical Healthcare Domain", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Diagnostic Test Accuracy", fontsize=11, fontweight="bold")
    axes[0].set_ylim(0.3, 1.05)
    axes[0].legend(loc="lower left", fontsize=8)

    sns.barplot(
        data=df,
        x="Dataset_Clean",
        y="roc_auc",
        hue="Model",
        palette=palette,
        ax=axes[1],
        edgecolor="black",
        linewidth=0.8,
    )
    axes[1].set_title("(b) Area Under the ROC Curve (ROC-AUC)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Clinical Healthcare Domain", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("ROC-AUC Score", fontsize=11, fontweight="bold")
    axes[1].set_ylim(0.3, 1.05)
    axes[1].legend().remove()

    plt.tight_layout()
    out2 = "figures/federated_diagnostic_accuracy_auc.png"
    plt.savefig(out2, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out2}")

    # 3. Dual-Surrogate TreeSHAP Explanation Drift (Spearman rho)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    sub_drift = df[df["Model"] != "Standard FedAvg VQC (Baseline)"].copy()

    sns.barplot(
        data=sub_drift,
        x="Dataset_Clean",
        y="TreeSHAP_rho",
        hue="Model",
        palette={
            "Fed-Magnitude Pruning (20%)": "#4c9c82",
            "SA-FedAvg Standard Surgery": "#d95f02",
            "SA-FedAvg Mild Soft Surgery (Ours)": "#7570b3",
        },
        ax=ax,
        edgecolor="black",
        linewidth=0.8,
    )
    ax.set_title("Dual-Surrogate TreeSHAP Rank Correlation (Spearman rho)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Clinical Healthcare Domain", fontsize=11, fontweight="bold")
    ax.set_ylabel("Spearman Rank Correlation (rho)", fontsize=11, fontweight="bold")
    ax.set_ylim(-1.0, 1.15)
    ax.axhline(0.0, color="black", linestyle="-", linewidth=0.8)
    ax.axhline(1.0, color="purple", linestyle=":", linewidth=1.2, label="Perfect Fidelity (rho=1.0)")
    ax.legend(loc="lower left", fontsize=9)

    plt.tight_layout()
    out3 = "figures/federated_treeshap_explanation_drift.png"
    plt.savefig(out3, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out3}")

    # 4. Calibration Improvement (Brier Score Before vs After)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    mild_df = df[df["Model"] == "SA-FedAvg Mild Soft Surgery (Ours)"].copy()

    brier_tidy = pd.melt(
        mild_df,
        id_vars=["Dataset_Clean"],
        value_vars=["Brier_Uncalib", "Brier_Calib"],
        var_name="Calibration_Status",
        value_name="Brier_Score",
    )
    brier_tidy["Status"] = brier_tidy["Calibration_Status"].map({
        "Brier_Uncalib": "Uncalibrated VQC",
        "Brier_Calib": "Isotonic Calibrated VQC (Ours)"
    })

    sns.barplot(
        data=brier_tidy,
        x="Dataset_Clean",
        y="Brier_Score",
        hue="Status",
        palette={"Uncalibrated VQC": "#e7298a", "Isotonic Calibrated VQC (Ours)": "#1b9e77"},
        ax=ax,
        edgecolor="black",
        linewidth=0.8,
    )
    ax.set_title("Clinical Risk Calibration: Brier Score Error Reduction", fontsize=12, fontweight="bold")
    ax.set_xlabel("Clinical Healthcare Domain", fontsize=11, fontweight="bold")
    ax.set_ylabel("Brier Score Loss (Lower is Better)", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    out4 = "figures/federated_isotonic_calibration_brier.png"
    plt.savefig(out4, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out4}")


if __name__ == "__main__":
    plot_all()
