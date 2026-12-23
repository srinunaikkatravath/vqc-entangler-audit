"""
Noise Resilience Analysis Module for Variational Quantum Classifiers.
Simulates realistic NISQ depolarizing noise on trained quantum circuits using PennyLane default.mixed.
Evaluates model robustness across noise strengths (p = 0.0, 0.001, 0.005, 0.01, 0.02),
quantifying degradation in Accuracy, Recall (Sensitivity), and F1-Score.
"""

import os
import time
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import pennylane as qml
from src.quantum_model import VariationalQuantumClassifier, sigmoid
from src.utils import compute_metrics


def evaluate_vqc_under_noise(
    model: VariationalQuantumClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    noise_prob: float = 0.0,
    model_name: str = "VQC",
) -> Dict[str, Any]:
    """
    Evaluate a fitted VQC on test data subject to gate-level depolarizing noise.
    
    Args:
        model: Fitted VariationalQuantumClassifier.
        X_test: Test features in [0, pi], shape (N, n_qubits).
        y_test: Test binary labels.
        noise_prob: Depolarizing probability p in [0, 1] per gate.
        model_name: Label identifier.
        
    Returns:
        Dict of computed classification metrics under noise.
    """
    assert model.weights_ is not None, "Model must be fitted prior to noise simulation."
    n_qubits = model.n_qubits
    n_layers = model.n_layers
    ansatz_type = model.ansatz_type
    weights = model.weights_
    bias = float(model.bias_)
    mask = model.mask_
    threshold = float(getattr(model, "threshold_", 0.5))

    effective_w = weights * mask if mask is not None else weights

    # Build mixed state simulator
    dev = qml.device("default.mixed", wires=n_qubits)

    @qml.qnode(dev)
    def noisy_circuit(features):
        # 1. State preparation
        qml.AngleEmbedding(features, wires=range(n_qubits), rotation="Y")
        if noise_prob > 0.0:
            for w in range(n_qubits):
                qml.DepolarizingChannel(noise_prob, wires=w)

        # 2. Ansatz with interleaved depolarizing errors
        if ansatz_type == "strongly_entangling":
            for l in range(n_layers):
                # Rotations
                for i in range(n_qubits):
                    qml.Rot(effective_w[l, i, 0], effective_w[l, i, 1], effective_w[l, i, 2], wires=i)
                    if noise_prob > 0.0:
                        qml.DepolarizingChannel(noise_prob, wires=i)

                # CNOT gates
                omitted = model._get_omitted_cnots(l)
                stride = (l % max(1, n_qubits - 1)) + 1
                for i in range(n_qubits):
                    if i not in omitted:
                        ctrl = i
                        tgt = (i + stride) % n_qubits
                        qml.CNOT(wires=[ctrl, tgt])
                        if noise_prob > 0.0:
                            qml.DepolarizingChannel(noise_prob, wires=ctrl)
                            qml.DepolarizingChannel(noise_prob, wires=tgt)
        elif ansatz_type == "basic_entangler":
            for l in range(n_layers):
                for i in range(n_qubits):
                    qml.RX(effective_w[l, i], wires=i)
                    if noise_prob > 0.0:
                        qml.DepolarizingChannel(noise_prob, wires=i)

                omitted = model._get_omitted_cnots(l)
                for i in range(n_qubits):
                    if i not in omitted:
                        ctrl = i
                        tgt = (i + 1) % n_qubits
                        qml.CNOT(wires=[ctrl, tgt])
                        if noise_prob > 0.0:
                            qml.DepolarizingChannel(noise_prob, wires=ctrl)
                            qml.DepolarizingChannel(noise_prob, wires=tgt)
        else:
            raise ValueError(f"Unsupported ansatz_type: {ansatz_type}")

        return qml.expval(qml.PauliZ(0))

    # Evaluate batch on test set
    raw_outputs = np.zeros(len(X_test), dtype=float)
    for idx, x in enumerate(X_test):
        raw_outputs[idx] = float(noisy_circuit(x)) + bias

    probs = sigmoid(raw_outputs)
    probs = np.clip(probs, 0.0, 1.0)
    preds = (probs >= threshold).astype(int)

    metrics = compute_metrics(y_test, preds, y_prob=probs, model_name=f"{model_name} (p={noise_prob})")
    metrics["Noise Level p"] = noise_prob
    metrics["Raw Model Name"] = model_name
    return metrics


def run_noise_resilience_study(
    models_dict: Dict[str, VariationalQuantumClassifier],
    X_test: np.ndarray,
    y_test: np.ndarray,
    noise_levels: List[float] = [0.0, 0.001, 0.005, 0.01, 0.02],
    output_dir: str = "results",
) -> pd.DataFrame:
    """
    Run depolarizing noise resilience benchmark across quantum model configurations.
    
    Evaluates:
    - Baseline VQC
    - Mild Soft Surgery VQC
    - 20% Pruned VQC
    across noise levels p in [0.0, 0.001, 0.005, 0.01, 0.02].
    
    Saves results to results/tables/noise_resilience_study.csv and generates
    results/figures/noise_resilience_curves.png.
    """
    records = []
    print("\n=======================================================")
    print("       NISQ Depolarizing Noise Resilience Study        ")
    print("=======================================================")

    clean_acc_dict = {}

    for name, model in models_dict.items():
        print(f"\nEvaluating Noise Resilience for: {name}")
        for p in noise_levels:
            res = evaluate_vqc_under_noise(
                model=model,
                X_test=X_test,
                y_test=y_test,
                noise_prob=p,
                model_name=name,
            )
            if p == 0.0:
                clean_acc_dict[name] = res["Accuracy"]

            base_acc = clean_acc_dict[name]
            deg = ((base_acc - res["Accuracy"]) / max(1e-4, base_acc)) * 100.0 if base_acc > 0 else 0.0
            ret = (res["Accuracy"] / max(1e-4, base_acc)) * 100.0 if base_acc > 0 else 0.0

            entry = {
                "Model": name,
                "Noise Level (p)": p,
                "Accuracy": res["Accuracy"],
                "Balanced Accuracy": res["Balanced Accuracy"],
                "Recall (Sensitivity)": res["Recall"],
                "Specificity": res["Specificity"],
                "F1-Score": res["F1-Score"],
                "ROC-AUC": res["ROC-AUC"],
                "Brier-Score": res["Brier-Score"],
                "ECE": res["ECE"],
                "Accuracy Retention (%)": round(ret, 2),
                "Accuracy Degradation (%)": round(deg, 2),
            }
            records.append(entry)
            print(f"  p={p:5.3f} | Acc: {res['Accuracy']:.4f} (Ret: {ret:5.1f}%) | Recall: {res['Recall']:.4f} | F1: {res['F1-Score']:.4f} | AUC: {res['ROC-AUC']:.4f}")

    df_noise = pd.DataFrame(records)
    table_dir = os.path.join(output_dir, "tables")
    fig_dir = os.path.join(output_dir, "figures")
    os.makedirs(table_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    csv_path = os.path.join(table_dir, "noise_resilience_study.csv")
    df_noise.to_csv(csv_path, index=False)
    print(f"\n[Saved] Noise resilience table saved to {csv_path}")

    plot_noise_resilience(df_noise, save_path=os.path.join(fig_dir, "noise_resilience_curves.png"))
    return df_noise


def plot_noise_resilience(
    df_noise: pd.DataFrame,
    save_path: Optional[str] = "results/figures/noise_resilience_curves.png",
) -> plt.Figure:
    """
    Generate publication-ready 3-panel plot of quantum performance under depolarizing noise:
    Panel 1: Accuracy vs Noise Strength (p)
    Panel 2: Recall (Sensitivity) vs Noise Strength (p)
    Panel 3: F1-Score vs Noise Strength (p)
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))

    palette = {
        "Baseline VQC": "#2b5c8f",
        "VQC Baseline": "#2b5c8f",
        "Mild Soft Surgery": "#1b9e77",
        "Soft Surgery (Mild)": "#1b9e77",
        "20% Pruned VQC": "#d95f02",
        "Compressed VQC (20% Pruned)": "#d95f02",
    }
    markers = {
        "Baseline VQC": "o",
        "VQC Baseline": "o",
        "Mild Soft Surgery": "s",
        "Soft Surgery (Mild)": "s",
        "20% Pruned VQC": "^",
        "Compressed VQC (20% Pruned)": "^",
    }

    models = df_noise["Model"].unique()

    for m in models:
        sub = df_noise[df_noise["Model"] == m].sort_values(by="Noise Level (p)")
        color = palette.get(m, "#7570b3")
        marker = markers.get(m, "D")

        # 1. Accuracy
        ax1.plot(
            sub["Noise Level (p)"],
            sub["Accuracy"],
            marker=marker,
            lw=2.4,
            ms=7,
            color=color,
            label=m,
        )

        # 2. Recall (Sensitivity)
        ax2.plot(
            sub["Noise Level (p)"],
            sub["Recall (Sensitivity)"],
            marker=marker,
            lw=2.4,
            ms=7,
            color=color,
            label=m,
        )

        # 3. F1-Score
        ax3.plot(
            sub["Noise Level (p)"],
            sub["F1-Score"],
            marker=marker,
            lw=2.4,
            ms=7,
            color=color,
            label=m,
        )

    # Panel 1 styling
    ax1.set_title("Classification Accuracy vs Noise Strength", fontsize=12, weight="bold")
    ax1.set_xlabel("Depolarizing Probability (p)", fontsize=11)
    ax1.set_ylabel("Test Accuracy", fontsize=11)
    ax1.set_ylim(0.40, 0.75)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower left", frameon=True)

    # Panel 2 styling
    ax2.set_title("Clinical Sensitivity (Recall) vs Noise Strength", fontsize=12, weight="bold")
    ax2.set_xlabel("Depolarizing Probability (p)", fontsize=11)
    ax2.set_ylabel("Sensitivity (Recall)", fontsize=11)
    ax2.set_ylim(0.40, 0.85)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower left", frameon=True)

    # Panel 3 styling
    ax3.set_title("F1-Score vs Noise Strength", fontsize=12, weight="bold")
    ax3.set_xlabel("Depolarizing Probability (p)", fontsize=11)
    ax3.set_ylabel("F1-Score", fontsize=11)
    ax3.set_ylim(0.40, 0.70)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="lower left", frameon=True)

    fig.suptitle("NISQ Depolarizing Noise Robustness Benchmark (p = 0.001 - 0.02)", fontsize=14, weight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def run_multi_dataset_noise_study(
    dataset_names: List[str] = ["pima", "breast_cancer", "heart_disease", "ionosphere"],
    noise_levels: List[float] = [0.0, 0.001, 0.005, 0.01, 0.02],
    max_test_samples: int = 100,
    random_state: int = 42,
    output_dir: str = "results",
) -> pd.DataFrame:
    """
    Evaluate depolarizing noise robustness across all benchmark datasets.
    Compares Baseline VQC vs Mild Soft Surgery (Ours) under increasing error rates p.
    """
    from src.data_preprocessing import prepare_dataset
    from src.circuit_compression import LayerWiseAdaptiveCircuitSurgery

    os.makedirs(os.path.join(output_dir, "tables"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "figures"), exist_ok=True)

    ds_labels = {
        "pima": "Pima Diabetes",
        "breast_cancer": "Wisconsin Breast Cancer",
        "heart_disease": "Heart Disease",
        "ionosphere": "Ionosphere Radar",
    }

    records = []
    print("\n=======================================================")
    print(" Multi-Dataset Depolarizing Noise Robustness Benchmark  ")
    print(f" Datasets: {dataset_names} | Noise levels: {noise_levels}")
    print("=======================================================")

    for ds in dataset_names:
        label = ds_labels.get(ds, ds.title())
        print(f"\nProcessing Noise Resilience for: {label} ({ds})...")
        data = prepare_dataset(dataset_name=ds, random_state=random_state)

        # Subsample test set if larger than max_test_samples for fast CPU simulation
        X_eval = data.X_test_4q[:max_test_samples]
        y_eval = data.y_test[:max_test_samples]

        # 1. Fit Baseline VQC
        vqc = VariationalQuantumClassifier(
            n_qubits=4,
            n_layers=2,
            ansatz_type="strongly_entangling",
            optimizer="COBYLA",
            max_iter=60,
            batch_size=64,
            random_state=random_state,
        )
        vqc.fit(data.X_train_4q, data.y_train)

        # 2. Fit Mild Soft Surgery
        surgeon = LayerWiseAdaptiveCircuitSurgery(random_state=random_state)
        surg_model, _ = surgeon.perform_surgery(
            base_model=vqc,
            X_train=data.X_train_4q,
            y_train=data.y_train,
            X_test=data.X_test_4q,
            y_test=data.y_test,
            strength="mild",
            finetune_iter=45,
            save_dir=None,
        )

        models = {
            "Baseline VQC (8 CNOTs)": vqc,
            "Mild Soft Surgery (6 CNOTs - Ours)": surg_model,
        }

        for model_name, mod in models.items():
            clean_acc = None
            for p in noise_levels:
                res = evaluate_vqc_under_noise(
                    model=mod,
                    X_test=X_eval,
                    y_test=y_eval,
                    noise_prob=p,
                    model_name=f"{label} - {model_name}",
                )
                if p == 0.0:
                    clean_acc = res["Accuracy"]
                retention = (res["Accuracy"] / max(1e-4, clean_acc)) * 100.0

                records.append({
                    "Dataset": label,
                    "Model": model_name,
                    "Noise Level (p)": p,
                    "Active CNOTs": mod.entangling_gate_count,
                    "Accuracy": res["Accuracy"],
                    "Balanced Accuracy": res["Balanced Accuracy"],
                    "F1-Score": res["F1-Score"],
                    "ROC-AUC": res["ROC-AUC"],
                    "Accuracy Retention (%)": round(retention, 2),
                })
                print(f"  [{label}] {model_name:35s} | p={p:5.3f} | Acc: {res['Accuracy']:.4f} (Ret: {retention:5.1f}%) | F1: {res['F1-Score']:.4f}")

    df_multi_noise = pd.DataFrame(records)
    csv_path = os.path.join(output_dir, "tables", "multi_dataset_noise_resilience.csv")
    df_multi_noise.to_csv(csv_path, index=False)
    print(f"\n[Saved] Multi-dataset noise resilience table saved to: {csv_path}")

    # Generate LaTeX Booktabs Table
    latex_path = os.path.join(output_dir, "tables", "multi_dataset_noise_resilience.tex")
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Depolarizing Noise Resilience Across Benchmark Datasets ($p \in [0.0, 0.02]$).}",
        r"\label{tab:multi_dataset_noise}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Model} & \textbf{CNOTs} & \textbf{$p=0.0$} & \textbf{$p=0.001$} & \textbf{$p=0.005$} & \textbf{$p=0.01$} & \textbf{$p=0.02$} \\",
        r"\midrule",
    ]
    for ds_label in df_multi_noise["Dataset"].unique():
        sub_ds = df_multi_noise[df_multi_noise["Dataset"] == ds_label]
        for m_name in sub_ds["Model"].unique():
            sub_m = sub_ds[sub_ds["Model"] == m_name].sort_values("Noise Level (p)")
            cnots = int(sub_m["Active CNOTs"].iloc[0])
            acc_strs = [f"{r['Accuracy']:.4f}" for _, r in sub_m.iterrows()]
            m_display = f"\\textbf{{{m_name}}}" if "Ours" in m_name else m_name
            tex_lines.append(f"{ds_label} & {m_display} & {cnots} & " + " & ".join(acc_strs) + r" \\")
        tex_lines.append(r"\midrule")
    if tex_lines[-1] == r"\midrule":
        tex_lines.pop()
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    with open(latex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines))
    print(f"[Saved] LaTeX multi-dataset noise table saved to: {latex_path}")

    # Plot Multi-Dataset Noise Curves
    fig_path = os.path.join(output_dir, "figures", "multi_dataset_noise_curves.png")
    plot_multi_dataset_noise_grid(df_multi_noise, save_path=fig_path)

    return df_multi_noise


def plot_multi_dataset_noise_grid(df: pd.DataFrame, save_path: str):
    """Plot 4-panel grid of noise curves across all datasets."""
    datasets = df["Dataset"].unique()
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4.5), sharey=True)
    if len(datasets) == 1:
        axes = [axes]

    palette = {
        "Baseline VQC (8 CNOTs)": "#2b5c8f",
        "Mild Soft Surgery (6 CNOTs - Ours)": "#1b9e77",
    }
    markers = {
        "Baseline VQC (8 CNOTs)": "o",
        "Mild Soft Surgery (6 CNOTs - Ours)": "s",
    }

    for idx, ds_name in enumerate(datasets):
        ax = axes[idx]
        sub = df[df["Dataset"] == ds_name]
        for m in sub["Model"].unique():
            m_sub = sub[sub["Model"] == m].sort_values("Noise Level (p)")
            ax.plot(
                m_sub["Noise Level (p)"],
                m_sub["Accuracy"],
                marker=markers.get(m, "o"),
                lw=2.2,
                ms=6,
                color=palette.get(m, "#7570b3"),
                label=m if idx == 0 else "",
            )
        ax.set_title(ds_name, fontsize=12, weight="bold")
        ax.set_xlabel("Depolarizing Prob. (p)", fontsize=10)
        if idx == 0:
            ax.set_ylabel("Classification Accuracy", fontsize=11)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.set_ylim(0.40, 0.95)

    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=2, frameon=True, fontsize=11)
    fig.suptitle("NISQ Depolarizing Noise Degradation across Tabular Domains", fontsize=13, weight="bold", y=1.12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Saved] Multi-dataset noise plot saved to: {save_path}")


if __name__ == "__main__":
    print("\n>>> Running Multi-Dataset Noise Robustness Study (N=100 test samples, canonical iters)...")
    run_multi_dataset_noise_study(
        dataset_names=["pima", "breast_cancer", "heart_disease", "ionosphere"],
        noise_levels=[0.0, 0.001, 0.005, 0.01, 0.02],
        max_test_samples=100,
        random_state=42,
        output_dir="results",
    )


