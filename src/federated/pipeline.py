"""
Federated Benchmark Pipeline Orchestrator.
Coordinates end-to-end evaluation across all four clinical datasets, simulating
K=5 hospital silos under Dirichlet non-IID partitions (alpha in {0.1, 0.5, 1.0})
and clinical label noise (eta in {0%, 5%, 10%, 20%}).
Compares:
1. Standard FedAvg VQC (Baseline, 8 CNOTs)
2. Fed-Magnitude Pruning 20% (8 CNOTs)
3. SA-FedAvg Standard Soft Surgery (4 CNOTs)
4. SA-FedAvg Mild Soft Surgery (Ours, 6 CNOTs)
"""

import os
import json
import time
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.seed import set_all_seeds
from src.data_preprocessing import prepare_dataset, DATASET_CATALOG
from src.federated.circuit import FederatedVQC
from src.federated.non_iid import (
    partition_dirichlet,
    inject_label_noise,
    compute_demographic_parity_gap,
)
from src.federated.client import HospitalClient
from src.federated.server import FederatedServer
from src.federated.calibration import CalibratedVQC
from src.federated.dual_surrogate import FederatedDualSurrogate


def run_federated_training_loop(
    client_datasets: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    sensitive_attr_test: Optional[np.ndarray] = None,
    rounds: int = 6,
    local_epochs: int = 50,
    finetune_epochs: int = 25,
    surgery_mode: Optional[str] = None,
    round_surgery: Optional[int] = None,
    magnitude_pruning_ratio: float = 0.0,
    lambda_reg: float = 1e-4,
    w_pos_bounds: Tuple[float, float] = (1.0, 1.8),
    cobyla_rhobeg: float = 0.2,
    cobyla_tol: float = 1e-3,
    cobyla_min_iter: int = 30,
    n_qubits: int = 4,
    n_layers: int = 2,
    kappa: float = 1.0,
    consensus_threshold: float = 0.5,
    random_state: int = 42,
) -> Tuple[FederatedServer, Dict[str, Any]]:
    """
    Execute multi-round federated learning with K hospital clients.
    """
    set_all_seeds(random_state)
    K = len(client_datasets)
    server = FederatedServer(
        X_test=X_test,
        y_test=y_test,
        sensitive_attr_test=sensitive_attr_test,
        surgery_threshold=consensus_threshold,
        n_qubits=n_qubits,
        n_layers=n_layers,
        kappa=kappa,
        random_state=random_state,
    )

    # Initialize K clients
    clients = [
        HospitalClient(
            client_id=k,
            X_train=client_datasets[k][0],
            y_train=client_datasets[k][1],
            sensitive_attr=client_datasets[k][2] if len(client_datasets[k]) > 2 else None,
            pos_weight_bounds=w_pos_bounds,
            lambda_reg=lambda_reg,
            cobyla_rhobeg=cobyla_rhobeg,
            cobyla_tol=cobyla_tol,
            cobyla_min_iter=cobyla_min_iter,
            n_qubits=n_qubits,
            n_layers=n_layers,
            kappa=kappa,
            random_state=random_state,
        )
        for k in range(K)
    ]

    # Pre-configure magnitude pruning if requested
    if magnitude_pruning_ratio > 0.0:
        w_flat = np.abs(server.global_vqc.weights).flatten()
        k_cut = int(np.floor(magnitude_pruning_ratio * len(w_flat)))
        th = float(np.sort(w_flat)[k_cut])
        param_mask = (np.abs(server.global_vqc.weights) >= th)
        server.global_param_mask = param_mask
        server.global_vqc.param_mask = param_mask

    # Default surgery round: final round (rounds - 1) if not explicitly set
    target_surgery_round = (rounds - 1) if round_surgery is None else min(round_surgery, rounds - 1)

    # Communication rounds
    for r in range(rounds):
        payloads = []
        current_surgery = surgery_mode if (r == target_surgery_round) else None

        for k in range(K):
            # Synchronize client with current global model
            clients[k].synchronize(
                global_weights=server.global_vqc.weights,
                global_bias=server.global_vqc.bias,
                global_cnot_mask=server.global_vqc.cnot_mask,
                param_mask=server.global_param_mask,
            )
            # Execute local training and optional local surgery with fine-tuning
            payload = clients[k].train_local(
                max_iter=local_epochs,
                surgery_mode=current_surgery,
                finetune_epochs=finetune_epochs,
            )
            payloads.append(payload)

        # Server executes SA-FedAvg aggregation
        agg_info = server.aggregate(payloads)

    # Calibrate decision threshold on validation set
    server.calibrate_threshold(X_val, y_val)

    # Final evaluation on holdout test set
    metrics = server.evaluate()
    metrics["active_cnots"] = server.global_vqc.active_cnot_count
    return server, metrics


def run_federated_benchmark(
    dataset_name: str = "pima",
    alpha: float = 0.5,
    noise_rate: float = 0.05,
    K: int = 5,
    rounds: int = 6,
    local_epochs: int = 50,
    finetune_epochs: int = 25,
    round_surgery: Optional[int] = None,
    lambda_reg: float = 1e-4,
    w_pos_bounds: Tuple[float, float] = (1.0, 1.8),
    cobyla_rhobeg: float = 0.2,
    cobyla_tol: float = 1e-3,
    cobyla_min_iter: int = 30,
    n_qubits: int = 4,
    n_layers: int = 2,
    kappa: float = 1.0,
    consensus_threshold: float = 0.5,
    federated_preprocessing: bool = False,
    random_state: int = 42,
    output_dir: str = "results/federated",
    config: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Run the complete 4-model federated benchmark on a selected dataset.
    
    Models compared:
    0. Trivial All-Positive Predictor (Baseline floor)
    1. Standard FedAvg VQC (Baseline)
    2. Fed-Magnitude Pruning 20%
    3. SA-FedAvg Standard Soft Surgery
    4. SA-FedAvg Mild Soft Surgery (Ours)
    """
    if config is not None:
        # Override with config dictionary if provided
        dataset_name = config.get("data", {}).get("dataset_name", dataset_name)
        alpha = config.get("data", {}).get("alpha", alpha)
        noise_rate = config.get("data", {}).get("noise_rate", noise_rate)
        federated_preprocessing = config.get("data", {}).get(
            "federated_preprocessing", federated_preprocessing
        )
        K = config.get("federated", {}).get("num_clients", K)
        rounds = config.get("federated", {}).get("rounds", rounds)
        local_epochs = config.get("federated", {}).get("local_epochs", local_epochs)
        finetune_epochs = config.get("federated", {}).get("finetune_epochs", finetune_epochs)
        round_surgery = config.get("federated", {}).get("round_surgery", round_surgery)
        consensus_threshold = config.get("federated", {}).get("consensus_threshold", consensus_threshold)
        lambda_reg = config.get("training", {}).get("lambda_reg", lambda_reg)
        w_pos_bounds = (
            config.get("training", {}).get("w_pos_min", w_pos_bounds[0]),
            config.get("training", {}).get("w_pos_max", w_pos_bounds[1]),
        )
        cobyla_rhobeg = config.get("optimizer", {}).get("rhobeg", cobyla_rhobeg)
        cobyla_tol = config.get("optimizer", {}).get("tol", cobyla_tol)
        cobyla_min_iter = config.get("optimizer", {}).get("min_iter", cobyla_min_iter)
        n_qubits = config.get("model", {}).get("n_qubits", n_qubits)
        n_layers = config.get("model", {}).get("n_layers", n_layers)
        kappa = config.get("model", {}).get("kappa", kappa)

    set_all_seeds(random_state)
    os.makedirs(output_dir, exist_ok=True)
    display_name = DATASET_CATALOG.get(dataset_name, {}).get("display_name", dataset_name.title())
    print(f"\n{'='*75}")
    print(f"Executing Federated Benchmark: {display_name}")
    print(f"Hospital Silos (K): {K} | Dirichlet alpha: {alpha} | Label Noise: {noise_rate*100:.1f}%")
    print(f"Preprocessing: {'Federated (Decentralized)' if federated_preprocessing else 'Centralized (Standard)'}")
    print(f"{'='*75}")

    # 1. Load dataset with zero test leakage
    if not federated_preprocessing:
        prep = prepare_dataset(dataset_name=dataset_name, random_state=random_state)
        X_train_full = prep.X_train_4q
        y_train_full = prep.y_train
        X_test = prep.X_test_4q
        y_test = prep.y_test
        raw_test_full = getattr(prep, "X_test_full", None)
    else:
        from src.data_preprocessing import load_raw_data, FederatedPreprocessor
        from sklearn.impute import SimpleImputer
        from sklearn.model_selection import train_test_split

        df, feature_cols, target_col, zero_cols = load_raw_data(dataset_name=dataset_name)
        df_clean = df.copy()
        for col in zero_cols:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].replace(0, np.nan)
        X_raw = df_clean[feature_cols].values
        y_raw = df_clean[target_col].values.astype(int)

        X_tr_raw, X_te_raw, y_train_full, y_test = train_test_split(
            X_raw, y_raw, test_size=0.20, random_state=random_state, stratify=y_raw
        )
        imputer = SimpleImputer(strategy="median")
        X_tr_imp = imputer.fit_transform(X_tr_raw)
        X_te_imp = imputer.transform(X_te_raw)

        # Temporary partition to fit federated statistics
        n_val_raw = max(15, int(0.20 * len(y_train_full)))
        X_train_part = X_tr_imp[:-n_val_raw]
        y_train_part = y_train_full[:-n_val_raw]

        temp_partitions = partition_dirichlet(
            X=X_train_part,
            y=y_train_part,
            K=K,
            alpha=alpha,
            random_state=random_state,
        )
        client_raw_data = [p[0] for p in temp_partitions]

        fed_prep = FederatedPreprocessor(n_components=n_qubits)
        fed_prep.fit_from_clients(client_raw_data)

        X_train_full = fed_prep.transform(X_tr_imp)
        X_test = fed_prep.transform(X_te_imp)
        raw_test_full = X_te_imp

    # Split local train into train and validation (80/20) for threshold/calibration
    n_val = max(15, int(0.20 * len(y_train_full)))
    X_train = X_train_full[:-n_val]
    y_train = y_train_full[:-n_val]
    X_val = X_train_full[-n_val:]
    y_val = y_train_full[-n_val:]

    # Extract demographic attribute for fairness evaluation
    if raw_test_full is not None and len(raw_test_full) > 0 and raw_test_full.shape[1] > 0:
        sensitive_test = (raw_test_full[:, 0] >= np.median(raw_test_full[:, 0])).astype(int)
    else:
        sensitive_test = (X_test[:, 0] >= np.median(X_test[:, 0])).astype(int)

    # 2. Partition training data across K clients via Dirichlet distribution
    client_partitions = partition_dirichlet(
        X=X_train,
        y=y_train,
        K=K,
        alpha=alpha,
        min_samples_per_class=config.get("data", {}).get("min_samples_per_class", 3) if config else 3,
        random_state=random_state,
    )

    # 3. Inject clinical label noise into client training splits
    noisy_client_datasets = []
    for k, (X_k, y_k, sens_k) in enumerate(client_partitions):
        y_k_noisy = inject_label_noise(
            y=y_k,
            noise_rate=noise_rate,
            random_state=random_state + k,
        )
        noisy_client_datasets.append((X_k, y_k_noisy, sens_k))

    common_kwargs = {
        "client_datasets": noisy_client_datasets,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "sensitive_attr_test": sensitive_test,
        "rounds": rounds,
        "local_epochs": local_epochs,
        "finetune_epochs": finetune_epochs,
        "round_surgery": round_surgery,
        "lambda_reg": lambda_reg,
        "w_pos_bounds": w_pos_bounds,
        "cobyla_rhobeg": cobyla_rhobeg,
        "cobyla_tol": cobyla_tol,
        "cobyla_min_iter": cobyla_min_iter,
        "n_qubits": n_qubits,
        "n_layers": n_layers,
        "kappa": kappa,
        "consensus_threshold": consensus_threshold,
        "random_state": random_state,
    }

    # Execute 4 models
    results_list = []

    # Model 1: Standard FedAvg VQC (Baseline, 8 CNOTs)
    print("\n[1/4] Training Standard FedAvg VQC Baseline (8 CNOTs)...")
    server_base, m_base = run_federated_training_loop(
        surgery_mode=None,
        magnitude_pruning_ratio=0.0,
        **common_kwargs,
    )
    m_base["Model"] = "Standard FedAvg VQC (Baseline)"
    m_base["CNOTs"] = 8
    m_base["Recall_Retention_%"] = 100.0
    results_list.append(m_base)
    baseline_recall = max(1e-5, m_base["recall"])

    # Model 2: Fed-Magnitude Pruning (20%, 8 CNOTs)
    print("\n[2/4] Training Fed-Magnitude Pruned VQC (20% Pruned, 8 CNOTs)...")
    server_pruned, m_pruned = run_federated_training_loop(
        surgery_mode=None,
        magnitude_pruning_ratio=0.20,
        **common_kwargs,
    )
    m_pruned["Model"] = "Fed-Magnitude Pruning (20%)"
    m_pruned["CNOTs"] = 8
    m_pruned["Recall_Retention_%"] = round((m_pruned["recall"] / baseline_recall) * 100.0, 2)
    results_list.append(m_pruned)

    # Model 3: SA-FedAvg Standard Surgery (4 CNOTs)
    print("\n[3/4] Training SA-FedAvg Standard Soft Surgery (4 CNOTs)...")
    server_std, m_std = run_federated_training_loop(
        surgery_mode="standard",
        magnitude_pruning_ratio=0.0,
        **common_kwargs,
    )
    m_std["Model"] = "SA-FedAvg Standard Surgery"
    m_std["CNOTs"] = 4
    m_std["Recall_Retention_%"] = round((m_std["recall"] / baseline_recall) * 100.0, 2)
    results_list.append(m_std)

    # Model 4: SA-FedAvg Mild Soft Surgery (Ours, 6 CNOTs)
    print("\n[4/4] Training SA-FedAvg Mild Soft Surgery (Ours, 6 CNOTs)...")
    server_mild, m_mild = run_federated_training_loop(
        surgery_mode="mild",
        magnitude_pruning_ratio=0.0,
        **common_kwargs,
    )
    m_mild["Model"] = "SA-FedAvg Mild Soft Surgery (Ours)"
    m_mild["CNOTs"] = 6
    m_mild["Recall_Retention_%"] = round((m_mild["recall"] / baseline_recall) * 100.0, 2)
    results_list.append(m_mild)

    # Dual-Surrogate TreeSHAP Explainability & Risk Calibration
    print("\nComputing Dual-Surrogate TreeSHAP and Isotonic Reliability...")
    dual_surr = FederatedDualSurrogate(
        feature_names=[f"PC{i+1}" for i in range(4)],
        random_state=random_state,
    )
    dual_surr.fit_surrogates(
        baseline_vqc=server_base.global_vqc,
        surgery_vqc=server_mild.global_vqc,
        X_val=X_val,
    )

    models_map = [
        ("Standard FedAvg VQC (Baseline)", server_base),
        ("Fed-Magnitude Pruning (20%)", server_pruned),
        ("SA-FedAvg Standard Surgery", server_std),
        ("SA-FedAvg Mild Soft Surgery (Ours)", server_mild),
    ]

    for model_name, srv in models_map:
        calib = CalibratedVQC(vqc_model=srv.global_vqc)
        calib.fit_calibrator(X_val, y_val)
        calib_metrics = calib.evaluate_calibration(X_test, y_test)

        # TreeSHAP drift relative to baseline
        drift = dual_surr.compute_drift(
            candidate_vqc=srv.global_vqc,
            X_sample=X_test[:min(50, len(X_test))],
        )

        for res in results_list:
            if res["Model"] == model_name:
                res["TreeSHAP_rho"] = round(drift["spearman_rho"], 4)
                res["Brier_Uncalib"] = round(calib_metrics["brier_score_uncalibrated"], 4)
                res["Brier_Calib"] = round(calib_metrics["brier_score_calibrated"], 4)

    # Model 0: Trivial All-Positive Predictor (Clinical floor baseline)
    prev = float(np.mean(y_test))
    acc_triv = prev
    prec_triv = prev
    rec_triv = 1.0000
    f1_triv = float(2.0 * prev / (prev + 1.0)) if (prev + 1.0) > 0 else 0.0
    ece_triv = float(np.abs(1.0 - prev))
    brier_triv = float(np.mean((1.0 - y_test) ** 2))
    trivial_row = {
        "Model": "Trivial All-Positive Predictor",
        "CNOTs": 0,
        "accuracy": round(acc_triv, 4),
        "precision": round(prec_triv, 4),
        "recall": 1.0000,
        "specificity": 0.0000,
        "Recall_Retention_%": round((1.0 / baseline_recall) * 100.0, 2) if baseline_recall > 0 else 100.0,
        "f1": round(f1_triv, 4),
        "mcc": 0.0000,
        "roc_auc": 0.5000,
        "auprc": round(prev, 4),
        "sens_at_90_spec": 0.0000,
        "TreeSHAP_rho": 0.0000,
        "ece": round(ece_triv, 4),
        "Brier_Uncalib": round(brier_triv, 4),
        "Brier_Calib": round(brier_triv, 4),
        "demographic_parity_gap": 0.0000,
    }
    results_list.insert(0, trivial_row)

    df_results = pd.DataFrame(results_list)
    cols = [
        "Model",
        "CNOTs",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "Recall_Retention_%",
        "f1",
        "mcc",
        "roc_auc",
        "auprc",
        "sens_at_90_spec",
        "TreeSHAP_rho",
        "ece",
        "Brier_Uncalib",
        "Brier_Calib",
        "demographic_parity_gap",
    ]
    df_results = df_results[[c for c in cols if c in df_results.columns]]

    # Save to CSV
    csv_path = os.path.join(output_dir, f"federated_{dataset_name}_a{alpha}_n{int(noise_rate*100)}.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"\n[Artifact Saved] Results exported to: {csv_path}")

    return df_results
