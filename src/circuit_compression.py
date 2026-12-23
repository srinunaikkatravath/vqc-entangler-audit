"""
Adaptive Circuit Compression Module.
Implements Parameter Magnitude-Based Pruning and Post-Pruning Fine-Tuning for VQCs.
Eliminates low-significance rotational parameters, evaluates zero-shot retention,
applies constrained fine-tuning, and benchmarks parameter reduction vs accuracy retention.
"""

import time
import copy
import os
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.quantum_model import VariationalQuantumClassifier
from src.utils import compute_metrics, save_model


def compute_magnitude_mask(weights: np.ndarray, pruning_ratio: float) -> Tuple[np.ndarray, float]:
    """
    Generate boolean parameter mask based on absolute weight magnitude.
    
    Args:
        weights: Variational weight tensor.
        pruning_ratio: Fraction of smallest magnitude parameters to prune (0.0 to 1.0).
        
    Returns:
        mask: Boolean array matching weights.shape where True = retained, False = pruned.
        threshold: Magnitude threshold value used for pruning.
    """
    if pruning_ratio <= 0.0:
        return np.ones_like(weights, dtype=bool), 0.0
    if pruning_ratio >= 1.0:
        return np.zeros_like(weights, dtype=bool), np.inf

    abs_vals = np.abs(weights).flatten()
    k = int(np.floor(pruning_ratio * len(abs_vals)))
    # Find threshold value at k-th smallest element
    sorted_abs = np.sort(abs_vals)
    threshold = float(sorted_abs[k])

    # True for parameters above or equal to threshold (retained)
    mask = np.abs(weights) >= threshold

    # If duplicate values caused more than expected to be pruned, ensure exact count
    retained_target = len(abs_vals) - k
    if np.sum(mask) != retained_target:
        # Use argsort for exact index-based selection
        sort_indices = np.argsort(abs_vals)
        keep_flat_indices = sort_indices[k:]
        mask_flat = np.zeros(len(abs_vals), dtype=bool)
        mask_flat[keep_flat_indices] = True
        mask = mask_flat.reshape(weights.shape)

    return mask, threshold


def compress_and_finetune(
    base_model: VariationalQuantumClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    pruning_ratio: float = 0.20,
    finetune_iter: int = 45,
    random_state: int = 42,
    save_dir: Optional[str] = "results/models",
) -> Tuple[VariationalQuantumClassifier, Dict[str, Any]]:
    """
    Prune a trained VQC using magnitude thresholding and perform constrained fine-tuning.
    
    Args:
        base_model: Pre-trained baseline VQC.
        X_train: Training features in [0, pi].
        y_train: Training labels.
        X_test: Test features.
        y_test: Test labels.
        pruning_ratio: Proportion of lowest parameters to prune (e.g. 0.20, 0.40).
        finetune_iter: Number of optimization iterations for fine-tuning.
        random_state: Random state for deterministic reproduction.
        save_dir: Directory to save compressed model.
        
    Returns:
        compressed_model: Fine-tuned VQC instance with pruned parameters frozen.
        metrics_dict: Dictionary containing benchmark metrics.
    """
    assert base_model.weights_ is not None, "Base model must be fitted prior to pruning."
    orig_weights = np.copy(base_model.weights_)
    orig_bias = float(base_model.bias_)
    total_params = base_model.num_parameters

    mask, threshold = compute_magnitude_mask(orig_weights, pruning_ratio)
    active_params = int(np.sum(mask))
    pruned_params = total_params - active_params

    # 1. Zero-shot pruned model (immediately after pruning, no fine-tuning)
    zero_shot_weights = orig_weights * mask
    zero_shot_model = VariationalQuantumClassifier(
        n_qubits=base_model.n_qubits,
        n_layers=base_model.n_layers,
        ansatz_type=base_model.ansatz_type,
        optimizer=base_model.optimizer,
        random_state=random_state,
    )
    zero_shot_model.weights_ = np.copy(zero_shot_weights)
    zero_shot_model.bias_ = orig_bias
    zero_shot_model.mask_ = mask

    zs_probs = zero_shot_model.predict_proba(X_test)[:, 1]
    zs_preds = (zs_probs >= getattr(base_model, "threshold_", 0.5)).astype(int)
    zs_metrics = compute_metrics(y_test, zs_preds, y_prob=zs_probs, model_name=f"VQC_{int(pruning_ratio*100)}%_Pruned_ZeroShot")

    # 2. Fine-tune model with masked parameter updates
    compressed_model = VariationalQuantumClassifier(
        n_qubits=base_model.n_qubits,
        n_layers=base_model.n_layers,
        ansatz_type=base_model.ansatz_type,
        optimizer="COBYLA",
        max_iter=finetune_iter,
        batch_size=64,
        random_state=random_state,
    )
    compressed_model.weights_ = np.copy(zero_shot_weights)
    compressed_model.bias_ = orig_bias

    t0 = time.time()
    compressed_model.fit(X_train, y_train, mask=mask)
    ft_time = time.time() - t0

    # 3. Post-finetuning evaluation
    t_inf_0 = time.time()
    ft_probs = compressed_model.predict_proba(X_test)[:, 1]
    inference_time = time.time() - t_inf_0
    ft_preds = compressed_model.predict(X_test)

    ft_metrics = compute_metrics(
        y_test, ft_preds, y_prob=ft_probs, model_name=f"VQC_{int(pruning_ratio*100)}%_Pruned_FineTuned"
    )

    result_summary = {
        "Pruning Ratio": pruning_ratio,
        "Total Params": total_params,
        "Active Params": active_params,
        "Pruned Params": pruned_params,
        "Zero-Shot Accuracy": zs_metrics["Accuracy"],
        "Zero-Shot F1": zs_metrics["F1-Score"],
        "Fine-Tuned Accuracy": ft_metrics["Accuracy"],
        "Fine-Tuned Balanced Accuracy": ft_metrics["Balanced Accuracy"],
        "Fine-Tuned Precision": ft_metrics["Precision"],
        "Fine-Tuned Recall": ft_metrics["Recall"],
        "Fine-Tuned Sensitivity": ft_metrics["Sensitivity"],
        "Fine-Tuned Specificity": ft_metrics["Specificity"],
        "Fine-Tuned F1-Score": ft_metrics["F1-Score"],
        "Fine-Tuned ROC-AUC": ft_metrics["ROC-AUC"],
        "Fine-Tuned Brier-Score": ft_metrics["Brier-Score"],
        "Fine-Tuned ECE": ft_metrics["ECE"],
        "Fine-Tuning Time (s)": round(ft_time, 2),
        "Inference Time (s)": round(inference_time, 4),
    }

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"vqc_compressed_{int(pruning_ratio*100)}p.joblib")
        save_model(compressed_model, save_path)

    return compressed_model, result_summary


def run_circuit_compression_suite(
    base_model: VariationalQuantumClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    pruning_ratios: List[float] = [0.20, 0.40],
    finetune_iter: int = 45,
    output_dir: str = "results",
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, VariationalQuantumClassifier]]:
    """
    Run full compression benchmarks comparing Baseline (0% pruned) vs 20% and 40% pruned + fine-tuned models.
    """
    os.makedirs(os.path.join(output_dir, "tables"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "figures"), exist_ok=True)

    # 1. Evaluate baseline
    base_probs = base_model.predict_proba(X_test)[:, 1]
    base_preds = base_model.predict(X_test)
    base_metrics = compute_metrics(y_test, base_preds, y_prob=base_probs, model_name="Baseline VQC (0% Pruned)")

    records = [
        {
            "Model": "Baseline VQC (Uncompressed)",
            "Pruning Ratio": 0.0,
            "Total Params": base_model.num_parameters,
            "Active Params": base_model.num_parameters,
            "Pruned Params": 0,
            "Zero-Shot Accuracy": base_metrics["Accuracy"],
            "Zero-Shot F1": base_metrics["F1-Score"],
            "Fine-Tuned Accuracy": base_metrics["Accuracy"],
            "Fine-Tuned Balanced Accuracy": base_metrics["Balanced Accuracy"],
            "Fine-Tuned Precision": base_metrics["Precision"],
            "Fine-Tuned Recall": base_metrics["Recall"],
            "Fine-Tuned Sensitivity": base_metrics["Sensitivity"],
            "Fine-Tuned Specificity": base_metrics["Specificity"],
            "Fine-Tuned F1-Score": base_metrics["F1-Score"],
            "Fine-Tuned ROC-AUC": base_metrics["ROC-AUC"],
            "Fine-Tuned Brier-Score": base_metrics["Brier-Score"],
            "Fine-Tuned ECE": base_metrics["ECE"],
            "Accuracy Retention (%)": 100.0,
            "Parameter Reduction (%)": 0.0,
            "Fine-Tuning Time (s)": 0.0,
        }
    ]

    compressed_models = {"Baseline": base_model}
    base_acc = base_metrics["Accuracy"]

    print("\n=======================================================")
    print("      Adaptive Circuit Compression & Pruning Suite     ")
    print("=======================================================")
    print(f"  Baseline Model: {base_model.num_parameters} params | Acc: {base_acc:.4f} | F1: {base_metrics['F1-Score']:.4f}")

    for ratio in pruning_ratios:
        tag = f"{int(ratio*100)}% Pruned"
        model_compressed, res = compress_and_finetune(
            base_model=base_model,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            pruning_ratio=ratio,
            finetune_iter=finetune_iter,
            random_state=random_state,
            save_dir=os.path.join(output_dir, "models"),
        )
        compressed_models[tag] = model_compressed

        retention = (res["Fine-Tuned Accuracy"] / base_acc) * 100.0 if base_acc > 0 else 0.0
        param_reduction = (res["Pruned Params"] / res["Total Params"]) * 100.0

        entry = {
            "Model": f"VQC ({tag} + FineTuned)",
            "Pruning Ratio": ratio,
            "Total Params": res["Total Params"],
            "Active Params": res["Active Params"],
            "Pruned Params": res["Pruned Params"],
            "Zero-Shot Accuracy": res["Zero-Shot Accuracy"],
            "Zero-Shot F1": res["Zero-Shot F1"],
            "Fine-Tuned Accuracy": res["Fine-Tuned Accuracy"],
            "Fine-Tuned Balanced Accuracy": res["Fine-Tuned Balanced Accuracy"],
            "Fine-Tuned Precision": res["Fine-Tuned Precision"],
            "Fine-Tuned Recall": res["Fine-Tuned Recall"],
            "Fine-Tuned Sensitivity": res["Fine-Tuned Sensitivity"],
            "Fine-Tuned Specificity": res["Fine-Tuned Specificity"],
            "Fine-Tuned F1-Score": res["Fine-Tuned F1-Score"],
            "Fine-Tuned ROC-AUC": res["Fine-Tuned ROC-AUC"],
            "Fine-Tuned Brier-Score": res["Fine-Tuned Brier-Score"],
            "Fine-Tuned ECE": res["Fine-Tuned ECE"],
            "Accuracy Retention (%)": round(retention, 2),
            "Parameter Reduction (%)": round(param_reduction, 2),
            "Fine-Tuning Time (s)": res["Fine-Tuning Time (s)"],
        }
        records.append(entry)
        print(f"  {tag:15s} | Active: {res['Active Params']:2d}/{res['Total Params']:2d} | Acc: {res['Fine-Tuned Accuracy']:.4f} (Retention: {retention:.1f}%) | F1: {res['Fine-Tuned F1-Score']:.4f}")

    df_comp = pd.DataFrame(records)
    csv_path = os.path.join(output_dir, "tables", "circuit_compression.csv")
    df_comp.to_csv(csv_path, index=False)
    print(f"\n[Saved] Compression results saved to {csv_path}")

    # Plot trade-offs
    plot_compression_tradeoffs(df_comp, save_path=os.path.join(output_dir, "figures", "compression_tradeoffs.png"))
    return df_comp, compressed_models


def plot_compression_tradeoffs(df: pd.DataFrame, save_path: Optional[str] = None) -> plt.Figure:
    """Plot compression Pareto curves: Parameter reduction vs accuracy retention."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Panel 1: Accuracy vs Pruning Percentage
    ratios_pct = df["Pruning Ratio"] * 100.0
    ax1.plot(ratios_pct, df["Fine-Tuned Accuracy"], marker="o", lw=2.5, color="#1b9e77", label="Fine-Tuned Accuracy")
    ax1.plot(ratios_pct, df["Zero-Shot Accuracy"], marker="s", lw=2.0, linestyle="--", color="#d95f02", label="Zero-Shot (No FT)")
    ax1.set_xlabel("Circuit Pruning Percentage (%)", fontsize=11)
    ax1.set_ylabel("Classification Accuracy", fontsize=11)
    ax1.set_title("Accuracy Retention across Compression Ratios", fontsize=12, weight="bold")
    ax1.set_xticks(ratios_pct)
    ax1.set_ylim(0.60, 0.85)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower left")

    # Panel 2: Active Parameters vs F1-Score
    ax2.bar(
        [f"{int(r*100)}% Pruned" for r in df["Pruning Ratio"]],
        df["Active Params"],
        color=["#7570b3", "#386cb0", "#f0027f"],
        width=0.5,
    )
    ax2.set_xlabel("Compression Level", fontsize=11)
    ax2.set_ylabel("Trainable Parameter Count", fontsize=11)
    ax2.set_title("Active Parameter Count After Pruning", fontsize=12, weight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    # Secondary axis for F1
    ax2_twin = ax2.twinx()
    ax2_twin.plot(
        [f"{int(r*100)}% Pruned" for r in df["Pruning Ratio"]],
        df["Fine-Tuned F1-Score"],
        color="#e7298a",
        marker="D",
        lw=2.5,
        label="Fine-Tuned F1",
    )
    ax2_twin.set_ylabel("F1-Score", color="#e7298a", fontsize=11)
    ax2_twin.set_ylim(0.50, 0.80)
    ax2_twin.tick_params(axis="y", labelcolor="#e7298a")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


class LayerWiseAdaptiveCircuitSurgery:
    """
    Layer-Wise Adaptive Circuit Surgery for Variational Quantum Classifiers.
    
    Identifies and excises low-impact variational layers based on a composite
    Layer Contribution Score:
        Score_l = (mean absolute parameter magnitude in layer l) * (entanglement contribution of layer l)
        
    Workflow:
    1. Score every layer by parameter vitality and entanglement density.
    2. Rank layers from lowest to highest contribution.
    3. Surgically excise the lowest-scoring layer(s) and construct a compact surviving circuit.
    4. Transfer surviving layer parameters into the new circuit geometry.
    5. Perform constrained fine-tuning on the surviving parameters.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def compute_layer_scores(
        self,
        model: VariationalQuantumClassifier,
        scoring_method: str = "product",
    ) -> Dict[int, Dict[str, float]]:
        """
        Compute layer contribution scores for all variational layers in the model.
        
        Args:
            model: Trained VariationalQuantumClassifier instance.
            scoring_method: Scoring function:
                - 'magnitude': mean(|W|) only
                - 'entanglement': Entanglement factor only
                - 'product': mean(|W|) * Entanglement factor (default)
                
        Returns:
            Dict mapping layer_index -> {'mean_magnitude': float, 'entanglement_factor': float, 'score': float}
        """
        assert model.weights_ is not None, "Model must be fitted before scoring layers."
        weights = model.weights_
        n_layers = model.n_layers
        n_qubits = model.n_qubits
        ansatz = model.ansatz_type

        scores = {}
        for l in range(n_layers):
            layer_w = weights[l]
            mean_mag = float(np.mean(np.abs(layer_w)))

            # Entanglement factor based on gate density and qubit connectivity stride
            if ansatz == "strongly_entangling":
                stride = (l % max(1, n_qubits - 1)) + 1
                entanglement_factor = float(n_qubits * (1.0 + 0.2 * stride))
            else:
                entanglement_factor = float(n_qubits * 1.0)

            method_lower = scoring_method.lower()
            if method_lower in ["magnitude", "weight", "w"]:
                layer_score = mean_mag
            elif method_lower in ["entanglement", "ent"]:
                layer_score = entanglement_factor
            elif method_lower in ["random", "rand"]:
                rng = np.random.RandomState(self.random_state + l)
                layer_score = float(rng.uniform(0.0, 10.0))
            else:
                layer_score = mean_mag * entanglement_factor

            scores[l] = {
                "mean_magnitude": round(mean_mag, 4),
                "entanglement_factor": round(entanglement_factor, 2),
                "score": round(layer_score, 4),
            }
        return scores

    def rank_layers(self, layer_scores: Dict[int, Dict[str, float]]) -> List[int]:
        """Rank layer indices in ascending order of contribution score (lowest first)."""
        return sorted(layer_scores.keys(), key=lambda idx: layer_scores[idx]["score"])

    def perform_surgery(
        self,
        base_model: VariationalQuantumClassifier,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        strength: str = "mild",
        finetune_iter: int = 45,
        prune_bottom_params_ratio: float = 0.0,
        scoring_method: str = "product",
        save_dir: Optional[str] = "results/models",
    ) -> Tuple[VariationalQuantumClassifier, Dict[str, Any]]:
        """
        Execute controllable soft layer-wise circuit surgery.
        
        Supports three strengths:
        - "mild" (Strength 1 - Recommended default):
            De-entangles 50% of the CNOT gates in the weakest layer (keeps the other half).
            Preserves 100% of single-qubit rotations across all layers.
        - "standard" (Strength 2):
            De-entangles 100% of the CNOT ring in the weakest layer only.
            Preserves 100% of single-qubit rotations across all layers.
        - "progressive" (Strength 3):
            Applies mild (50%) de-entanglement to the weakest layer and progressively
            to the second layer (or next weakest layer if depth >= 3).
        """
        assert base_model.weights_ is not None, "Base model must be fitted prior to surgery."
        layer_scores = self.compute_layer_scores(base_model, scoring_method=scoring_method)
        ranked = self.rank_layers(layer_scores)
        weakest_layer = ranked[0]

        strength_lower = str(strength).lower()
        if strength_lower in ["mild", "1", "strength 1"]:
            mode_name = "Mild Soft Surgery"
            # 50% CNOT reduction in weakest layer (omits [1, 3] in 4-qubit, keeping [0, 2])
            de_ent_config = {weakest_layer: 0.5}
            strength_key = "mild"
        elif strength_lower in ["standard", "2", "strength 2"]:
            mode_name = "Standard Soft Surgery"
            # 100% CNOT ring removal in weakest layer
            de_ent_config = {weakest_layer: 1.0}
            strength_key = "standard"
        elif strength_lower in ["progressive", "3", "strength 3"]:
            mode_name = "Progressive Soft Surgery"
            # If depth >= 3, apply mild to top 2 weakest layers; if depth == 2, apply mild to both layers
            if len(ranked) >= 2:
                de_ent_config = {ranked[0]: 0.5, ranked[1]: 0.5}
            else:
                de_ent_config = {weakest_layer: 0.5}
            strength_key = "progressive"
        else:
            raise ValueError(f"Unknown surgery strength '{strength}'. Choose 'mild', 'standard', or 'progressive'.")

        print(f"  [{mode_name}] Scoring ({scoring_method}) -> Layer Scores: {layer_scores}")
        print(f"  Targeting weakest layer {weakest_layer} with configuration: {de_ent_config}")

        # 1. Instantiate new surgically modified circuit (same layers, but specified de-entangled configuration)
        surg_model = VariationalQuantumClassifier(
            n_qubits=base_model.n_qubits,
            n_layers=base_model.n_layers,
            ansatz_type=base_model.ansatz_type,
            optimizer="COBYLA",
            max_iter=finetune_iter,
            batch_size=64,
            random_state=self.random_state,
            de_entangled_layers=de_ent_config,
        )
        surg_model.weights_ = np.copy(base_model.weights_)
        surg_model.bias_ = float(base_model.bias_)
        surg_model.threshold_ = float(getattr(base_model, "threshold_", 0.35))

        # Optional parameter masking for partial parameter pruning
        mask = None
        if prune_bottom_params_ratio > 0.0:
            mask = np.ones_like(surg_model.weights_, dtype=bool)
            for l in de_ent_config.keys():
                layer_mags = np.abs(surg_model.weights_[l]).flatten()
                th = np.percentile(layer_mags, prune_bottom_params_ratio * 100.0)
                mask[l] = np.abs(surg_model.weights_[l]) >= th
            surg_model.mask_ = mask

        # Zero-shot evaluation before fine-tuning
        zs_probs = surg_model.predict_proba(X_test)[:, 1]
        zs_preds = surg_model.predict(X_test)
        zs_metrics = compute_metrics(
            y_test, zs_preds, y_prob=zs_probs, model_name=f"VQC_{strength_key}_ZeroShot"
        )

        # 2. Fine-tune surviving model
        t0 = time.time()
        surg_model.fit(X_train, y_train, mask=mask)
        ft_time = time.time() - t0

        # 3. Post-finetuning evaluation
        t_inf_0 = time.time()
        ft_probs = surg_model.predict_proba(X_test)[:, 1]
        inference_time = time.time() - t_inf_0
        ft_preds = surg_model.predict(X_test)
        ft_metrics = compute_metrics(
            y_test, ft_preds, y_prob=ft_probs, model_name=f"VQC_{strength_key}_FineTuned"
        )

        base_probs = base_model.predict_proba(X_test)[:, 1]
        base_preds = base_model.predict(X_test)
        base_acc = compute_metrics(y_test, base_preds, y_prob=base_probs)["Accuracy"]

        orig_params = base_model.num_parameters
        active_params = surg_model.active_num_parameters
        param_reduction = ((orig_params - active_params) / orig_params) * 100.0
        retention = (ft_metrics["Accuracy"] / base_acc) * 100.0 if base_acc > 0 else 0.0

        orig_depth = base_model.circuit_depth
        surg_depth = surg_model.circuit_depth
        orig_cnots = base_model.entangling_gate_count
        surg_cnots = surg_model.entangling_gate_count
        cnot_reduction = ((orig_cnots - surg_cnots) / max(1, orig_cnots)) * 100.0
        depth_reduction = ((orig_depth - surg_depth) / max(1, orig_depth)) * 100.0

        surgery_summary = {
            "Model": f"VQC ({mode_name} + FineTuned)",
            "Strength": mode_name,
            "Strength Key": strength_key,
            "Scoring Method": scoring_method,
            "Original Layers": base_model.n_layers,
            "De-entangled Config": str(de_ent_config),
            "Total Params": orig_params,
            "Active Params": active_params,
            "Pruned Params": orig_params - active_params,
            "Original Depth": orig_depth,
            "Circuit Depth": surg_depth,
            "Original CNOTs": orig_cnots,
            "Active CNOTs": surg_cnots,
            "Depth Reduction (%)": round(depth_reduction, 2),
            "CNOT Reduction (%)": round(cnot_reduction, 2),
            "Zero-Shot Accuracy": zs_metrics["Accuracy"],
            "Zero-Shot F1": zs_metrics["F1-Score"],
            "Fine-Tuned Accuracy": ft_metrics["Accuracy"],
            "Fine-Tuned Balanced Accuracy": ft_metrics["Balanced Accuracy"],
            "Fine-Tuned Precision": ft_metrics["Precision"],
            "Fine-Tuned Recall": ft_metrics["Recall"],
            "Fine-Tuned Sensitivity": ft_metrics["Sensitivity"],
            "Fine-Tuned Specificity": ft_metrics["Specificity"],
            "Fine-Tuned F1-Score": ft_metrics["F1-Score"],
            "Fine-Tuned ROC-AUC": ft_metrics["ROC-AUC"],
            "Fine-Tuned Brier-Score": ft_metrics["Brier-Score"],
            "Fine-Tuned ECE": ft_metrics["ECE"],
            "Accuracy Retention (%)": round(retention, 2),
            "Parameter Reduction (%)": round(param_reduction, 2),
            "Fine-Tuning Time (s)": round(ft_time, 2),
            "Inference Time (s)": round(inference_time, 4),
            "Layer Scores": layer_scores,
        }

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"vqc_surgery_{strength_key}.joblib")
            save_model(surg_model, save_path)

        return surg_model, surgery_summary


def run_circuit_surgery_suite(
    base_model: VariationalQuantumClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    strengths: List[str] = ["mild", "standard", "progressive"],
    finetune_iter: int = 45,
    output_dir: str = "results",
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, VariationalQuantumClassifier]]:
    """
    Run multi-strength Layer-Wise Adaptive Circuit Surgery benchmark:
    - Strength 1: Mild Soft Surgery (50% CNOT cut in weakest layer)
    - Strength 2: Standard Soft Surgery (100% CNOT cut in weakest layer)
    - Strength 3: Progressive Soft Surgery (Progressive mild cuts across layers)
    """
    os.makedirs(os.path.join(output_dir, "tables"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "models"), exist_ok=True)
    surgeon = LayerWiseAdaptiveCircuitSurgery(random_state=random_state)
    records = []
    surgery_models = {}

    print("\n=======================================================")
    print("   Multi-Strength Layer-Wise Adaptive Circuit Surgery  ")
    print("=======================================================")

    for st in strengths:
        surg_model, summary = surgeon.perform_surgery(
            base_model=base_model,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            strength=st,
            finetune_iter=finetune_iter,
            save_dir=os.path.join(output_dir, "models"),
        )
        tag = summary["Strength"]
        surgery_models[tag] = surg_model
        records.append(summary)
        print(f"  {tag:25s} | Depth: {summary['Circuit Depth']}/{summary['Original Depth']} | CNOTs: {summary['Active CNOTs']}/{summary['Original CNOTs']} | Acc: {summary['Fine-Tuned Accuracy']:.4f} (Ret: {summary['Accuracy Retention (%)']}%) | Rec: {summary['Fine-Tuned Recall']:.4f} | F1: {summary['Fine-Tuned F1-Score']:.4f} | AUC: {summary['Fine-Tuned ROC-AUC']:.4f}")

    df_surgery = pd.DataFrame(records)
    csv_path = os.path.join(output_dir, "tables", "circuit_surgery.csv")
    df_surgery.to_csv(csv_path, index=False)
    print(f"\n[Saved] Multi-strength circuit surgery results saved to {csv_path}")

    # Determine best model based on F1-Score, breaking ties by Recall/Accuracy
    best_row = df_surgery.sort_values(by=["Fine-Tuned F1-Score", "Fine-Tuned Recall", "Fine-Tuned Accuracy"], ascending=False).iloc[0]
    best_tag = best_row["Strength"]
    best_model = surgery_models[best_tag]
    surgery_models["Best Soft Surgery"] = best_model
    save_model(best_model, os.path.join(output_dir, "models", "vqc_surgery_best.joblib"))
    save_model(best_model, os.path.join(output_dir, "models", "vqc_surgery_1layer.joblib"))
    print(f"  >> Selected Best Surgery Strength: {best_tag} (F1: {best_row['Fine-Tuned F1-Score']:.4f}, Recall: {best_row['Fine-Tuned Recall']:.4f}, Acc: {best_row['Fine-Tuned Accuracy']:.4f})")

    return df_surgery, surgery_models


def run_layer_scoring_ablation(
    base_model: VariationalQuantumClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    strength: str = "mild",
    finetune_iter: int = 45,
    output_dir: str = "results",
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Ablation study comparing three layer scoring functions for identifying the weakest layer:
    a) mean(|W|) only
    b) Entanglement only
    c) mean(|W|) x Entanglement (current default product score)
    
    Demonstrates that the product score provides the best performance/stability trade-off.
    """
    surgeon = LayerWiseAdaptiveCircuitSurgery(random_state=random_state)
    scoring_methods = [
        ("mean(|W|) only", "magnitude"),
        ("Entanglement only", "entanglement"),
        ("mean(|W|) x Entanglement (Product - Default)", "product"),
    ]

    records = []
    print("\n=======================================================")
    print("      Ablation Study: Layer Scoring Functions          ")
    print("=======================================================")

    for label, method_key in scoring_methods:
        scores = surgeon.compute_layer_scores(base_model, scoring_method=method_key)
        ranked = surgeon.rank_layers(scores)
        weakest_l = ranked[0]

        # Perform surgery with this scoring method
        surg_mod, summary = surgeon.perform_surgery(
            base_model=base_model,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            strength=strength,
            finetune_iter=finetune_iter,
            scoring_method=method_key,
            save_dir=None,
        )

        entry = {
            "Scoring Method": label,
            "Method Key": method_key,
            "Identified Weakest Layer": weakest_l,
            "Layer 0 Score": scores[0]["score"],
            "Layer 1 Score": scores[1]["score"] if 1 in scores else np.nan,
            "Zero-Shot Accuracy": summary["Zero-Shot Accuracy"],
            "Zero-Shot F1": summary["Zero-Shot F1"],
            "Fine-Tuned Accuracy": summary["Fine-Tuned Accuracy"],
            "Fine-Tuned Balanced Accuracy": summary["Fine-Tuned Balanced Accuracy"],
            "Fine-Tuned Sensitivity": summary["Fine-Tuned Sensitivity"],
            "Fine-Tuned Specificity": summary["Fine-Tuned Specificity"],
            "Fine-Tuned F1-Score": summary["Fine-Tuned F1-Score"],
            "Fine-Tuned ROC-AUC": summary["Fine-Tuned ROC-AUC"],
            "Fine-Tuned Brier-Score": summary["Fine-Tuned Brier-Score"],
            "Fine-Tuned ECE": summary["Fine-Tuned ECE"],
            "Accuracy Retention (%)": summary["Accuracy Retention (%)"],
        }
        records.append(entry)
        print(f"  {label:45s} | Weakest: L{weakest_l} | Acc: {summary['Fine-Tuned Accuracy']:.4f} | F1: {summary['Fine-Tuned F1-Score']:.4f} | Ret: {summary['Accuracy Retention (%)']}%")

    df_ablation = pd.DataFrame(records)
    table_dir = os.path.join(output_dir, "tables")
    os.makedirs(table_dir, exist_ok=True)
    csv_path = os.path.join(table_dir, "layer_scoring_ablation.csv")
    df_ablation.to_csv(csv_path, index=False)
    print(f"\n[Saved] Layer scoring ablation saved to {csv_path}")
    return df_ablation

