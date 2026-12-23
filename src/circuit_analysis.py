"""
Multi-Configuration Circuit Analysis Module.
Conducts systematic quantum architecture investigations across qubit counts and layer depths:
- 4 Qubits: Depths 1, 2, 3 (Primary)
- 6 Qubits: Depths 1, 2 (Secondary)
- Ansätze: Strongly Entangling Layers vs Basic Entangler Layers
Metrics tracked: Trainable parameters, circuit depth, gate counts, execution time, Test Accuracy, and F1.
Generates comparison tables and publication-ready comparative visualizations.
"""

import time
import os
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import pennylane as qml
from src.quantum_model import VariationalQuantumClassifier
from src.utils import compute_metrics, save_json


def analyze_circuit_specs(n_qubits: int, n_layers: int, ansatz_type: str) -> Dict[str, Any]:
    """
    Extract quantum circuit metrics (trainable parameters, gate counts, theoretical depth).
    """
    if ansatz_type == "strongly_entangling":
        # StronglyEntanglingLayers: each layer has 3 rotations (Rz, Ry, Rz via U3 / Rot) per qubit
        # plus n_qubits CNOT entanglers
        rotations_per_layer = n_qubits * 3
        cnot_per_layer = n_qubits
        param_count = n_layers * n_qubits * 3
        theoretical_depth = n_layers * 4  # 3 rotation steps + 1 entangling step
    else:  # basic_entangler
        # BasicEntanglerLayers: 1 rotation (Rx) per qubit + n_qubits CNOT entanglers
        rotations_per_layer = n_qubits
        cnot_per_layer = n_qubits
        param_count = n_layers * n_qubits
        theoretical_depth = n_layers * 2

    return {
        "n_qubits": n_qubits,
        "n_layers": n_layers,
        "ansatz_type": ansatz_type,
        "param_count": param_count,
        "rotations_total": rotations_per_layer * n_layers,
        "cnots_total": cnot_per_layer * n_layers,
        "circuit_depth": theoretical_depth,
    }


def run_circuit_grid_analysis(
    X_train_4q: np.ndarray,
    y_train: np.ndarray,
    X_test_4q: np.ndarray,
    y_test: np.ndarray,
    X_train_6q: Optional[np.ndarray] = None,
    X_test_6q: Optional[np.ndarray] = None,
    max_iter: int = 50,
    random_state: int = 42,
    output_dir: str = "results"
) -> pd.DataFrame:
    """
    Run empirical training and evaluation across the multi-depth and multi-qubit grid.
    
    Grid:
    - 4 qubits, depths [1, 2, 3], strongly_entangling
    - 4 qubits, depths [1, 2, 3], basic_entangler
    - 6 qubits, depths [1, 2], strongly_entangling (if 6q data provided)
    - 6 qubits, depths [1, 2], basic_entangler (if 6q data provided)
    """
    os.makedirs(os.path.join(output_dir, "tables"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "figures"), exist_ok=True)

    records: List[Dict[str, Any]] = []

    experiments = [
        # (qubits, depth, ansatz, X_tr, X_te)
        (4, 1, "strongly_entangling", X_train_4q, X_test_4q),
        (4, 2, "strongly_entangling", X_train_4q, X_test_4q),
        (4, 3, "strongly_entangling", X_train_4q, X_test_4q),
        (4, 1, "basic_entangler", X_train_4q, X_test_4q),
        (4, 2, "basic_entangler", X_train_4q, X_test_4q),
        (4, 3, "basic_entangler", X_train_4q, X_test_4q),
    ]

    if X_train_6q is not None and X_test_6q is not None:
        experiments.extend([
            (6, 1, "strongly_entangling", X_train_6q, X_test_6q),
            (6, 2, "strongly_entangling", X_train_6q, X_test_6q),
            (6, 1, "basic_entangler", X_train_6q, X_test_6q),
            (6, 2, "basic_entangler", X_train_6q, X_test_6q),
        ])

    print("\n=======================================================")
    print("      Running Multi-Configuration Circuit Analysis     ")
    print("=======================================================")

    for n_qubits, depth, ansatz, X_tr, X_te in experiments:
        tag = f"{n_qubits}q_L{depth}_{ansatz}"
        specs = analyze_circuit_specs(n_qubits, depth, ansatz)

        model = VariationalQuantumClassifier(
            n_qubits=n_qubits,
            n_layers=depth,
            ansatz_type=ansatz,
            optimizer="COBYLA",
            max_iter=max_iter,
            batch_size=64,
            random_state=random_state,
        )

        t0 = time.time()
        model.fit(X_tr, y_train)
        training_time = time.time() - t0

        probs = model.predict_proba(X_te)[:, 1]
        preds = model.predict(X_te)

        metrics = compute_metrics(y_test, preds, y_prob=probs, model_name=tag)

        entry = {
            "Configuration": tag,
            "Qubits": n_qubits,
            "Depth (Layers)": depth,
            "Ansatz": ansatz,
            "Parameters": specs["param_count"],
            "Circuit Depth": specs["circuit_depth"],
            "Total CNOTs": specs["cnots_total"],
            "Accuracy": metrics["Accuracy"],
            "Precision": metrics["Precision"],
            "Recall": metrics["Recall"],
            "F1-Score": metrics["F1-Score"],
            "ROC-AUC": metrics["ROC-AUC"],
            "Training Time (s)": round(training_time, 2),
        }
        records.append(entry)
        print(f"  {tag:30s} | Params: {specs['param_count']:2d} | Acc: {metrics['Accuracy']:.4f} | F1: {metrics['F1-Score']:.4f} | Time: {training_time:.2f}s")

    df_results = pd.DataFrame(records)

    # Save results table
    csv_path = os.path.join(output_dir, "tables", "circuit_analysis.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"\n[Saved] Circuit analysis metrics saved to {csv_path}")

    # Plot comprehensive comparisons
    plot_circuit_analysis(df_results, save_path=os.path.join(output_dir, "figures", "circuit_analysis_depth_study.png"))
    return df_results


def plot_circuit_analysis(df: pd.DataFrame, save_path: Optional[str] = None) -> plt.Figure:
    """Generate multi-panel comparison plots illustrating parameter scaling, depth, and performance."""
    df_4q = df[df["Qubits"] == 4].copy()

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: Accuracy vs Depth
    sns.lineplot(
        data=df_4q,
        x="Depth (Layers)",
        y="Accuracy",
        hue="Ansatz",
        marker="o",
        markersize=9,
        lw=2.5,
        palette=["#2b5c8f", "#d95f02"],
        ax=axes[0],
    )
    axes[0].set_title("Test Accuracy vs Circuit Depth (4 Qubits)", fontsize=12, weight="bold")
    axes[0].set_ylim(0.60, 0.85)
    axes[0].set_xticks([1, 2, 3])
    axes[0].grid(True, linestyle=":", alpha=0.6)

    # Panel 2: F1-Score vs Trainable Parameters
    sns.scatterplot(
        data=df,
        x="Parameters",
        y="F1-Score",
        hue="Ansatz",
        style="Qubits",
        s=120,
        palette=["#2b5c8f", "#d95f02"],
        ax=axes[1],
    )
    axes[1].set_title("F1-Score vs Parameter Count", fontsize=12, weight="bold")
    axes[1].grid(True, linestyle=":", alpha=0.6)

    # Panel 3: Training Time vs Depth
    sns.barplot(
        data=df_4q,
        x="Depth (Layers)",
        y="Training Time (s)",
        hue="Ansatz",
        palette=["#2b5c8f", "#d95f02"],
        ax=axes[2],
    )
    axes[2].set_title("Optimization Runtime vs Depth", fontsize=12, weight="bold")
    axes[2].grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig
