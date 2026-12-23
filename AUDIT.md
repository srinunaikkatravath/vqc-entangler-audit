# SA-FedAvg Codebase Architectural & Reproducibility Audit (AUDIT.md)

**Audit Date:** November 2026  
**Auditor:** Senior Research Engineer  
**Target Architecture:** Surgery-Aware Federated Averaging (SA-FedAvg) with Layer-Wise Soft Circuit Surgery for Variational Quantum Classifiers (VQC)

---

## 1. Executive Summary & Repository Purpose

The project investigates **Surgery-Aware Federated Averaging (SA-FedAvg)** for 4-qubit, 2-layer Variational Quantum Classifiers (VQCs) simulated using PennyLane, optimized via Scipy COBYLA, explained through an XGBoost + TreeSHAP dual-surrogate, and calibrated with non-parametric Isotonic Regression. The target clinical scenario is cross-silo collaborative learning across $K=5$ hospital nodes under Dirichlet non-IID class distributions ($\alpha=0.5$) and 5% symmetric clinical label noise on four benchmark datasets (Pima Indians Diabetes, Breast Cancer Wisconsin, Cleveland Heart Disease, Chronic Kidney Disease).

The central hypothesis is that localized **Mild Soft Circuit Surgery** (physically excising 25% of noisy two-qubit CNOT entanglers from $8 \to 6$) acts as an inductive regularizer against client drift and preserves clinical screening sensitivity (recall) while reducing physical gate error susceptibility on NISQ processors.

This audit maps every file, component, execution path, mathematical formula, and hard-coded hyperparameter in the repository to establish a baseline for rigorous reproducibility.

---

## 2. Complete File Map

```
Project-VQC/
├── AUDIT.md                                    # This architectural audit report
├── main.py                                     # Master CLI entrypoint for running federated experiments
├── run_federated.py                            # Secondary CLI runner for single/sweep experiments
├── run_pipeline.py                             # Legacy centralized pipeline runner
├── requirements.txt                            # Current dependency specifications
├── config.json                                 # Legacy JSON configuration
├── configs/                                    # [To be populated in Phase 0] Config hierarchy
│   └── default.yaml                            # Centralized hyperparameter specification
├── data/                                       # Raw UCI clinical benchmark CSVs
│   ├── diabetes.csv                            # Pima Indians Diabetes (768 rows, 8 features)
│   ├── breast_cancer.csv                       # Wisconsin Breast Cancer (569 rows, 30 features)
│   ├── heart_disease.csv                       # Cleveland Heart Disease (303 rows, 13 features)
│   ├── kidney_disease.csv                      # Chronic Kidney Disease (400 rows, 24 features)
│   └── ionosphere.csv                          # Auxiliary benchmark dataset (351 rows)
├── figures/                                    # Generated publication charts and diagrams
│   ├── federated_recall_and_cnot_comparison.png
│   ├── federated_diagnostic_accuracy_auc.png
│   ├── federated_treeshap_explanation_drift.png
│   └── federated_isotonic_calibration_brier.png
├── results/                                    # Experimental outputs and benchmark artifacts
│   ├── federated/                              # Federated benchmark CSVs (single and multi-seed)
│   │   ├── master_federated_benchmark_a0.5_n5.csv
│   │   ├── pima_multiseed_summary.csv
│   │   ├── pima_multiseed_raw.csv
│   │   ├── federated_pima_a0.5_n5.csv
│   │   ├── federated_breast_cancer_a0.5_n5.csv
│   │   ├── federated_heart_disease_a0.5_n5.csv
│   │   └── federated_kidney_disease_a0.5_n5.csv
│   └── tables/                                 # Legacy centralized tables
├── scripts/                                    # Utility, verification, and plotting scripts
│   ├── run_pima_multiseed.py                   # 3-seed runner for Pima Diabetes
│   ├── verify_federated.py                     # Assertion suite checking result table integrity
│   ├── plot_federated_results.py               # Generates 4-panel federated publication figures
│   └── redesign_figures.py                     # Legacy plotting script
├── src/                                        # Core Source Code
│   ├── data_preprocessing.py                   # Data ingestion, imputation, scaling, PCA reduction
│   ├── classical_models.py                     # Baseline classical estimators (Logistic, SVM, RF, XGB)
│   ├── utils.py                                # Evaluation metrics (Brier, ECE, formatting helpers)
│   └── federated/                              # Federated QML Engine (Primary Research Contribution)
│       ├── __init__.py                         # Package exports
│       ├── circuit.py                          # 4-qubit VQC ansatz, QNode, CNOT masks, vitality scoring
│       ├── client.py                           # HospitalClient: weighted loss, COBYLA, local surgery
│       ├── server.py                           # FederatedServer: SA-FedAvg consensus, mask-aware avg
│       ├── non_iid.py                          # Dirichlet partitioning & symmetric label noise
│       ├── calibration.py                      # Isotonic risk calibration & Brier evaluation
│       ├── dual_surrogate.py                   # XGBoost TreeSHAP surrogate & Spearman rank drift
│       └── pipeline.py                         # Multi-round federated training loop coordinator
├── Federated_IEEE_Paper.md                     # Full manuscript in Markdown format
├── Federated_IEEE_Paper.tex                    # IEEEtran conference/journal LaTeX source
└── Overleaf_Project_VQC.zip                    # Bundled Overleaf archive containing LaTeX + figures
```

---

## 3. Detailed Component Audit

### A. Entry Points
1. **`main.py`:**
   - Arguments: `--dataset` (choices: `pima`, `breast_cancer`, `heart_disease`, `kidney_disease`), `--alpha` (float, default: 0.5), `--noise` (float, default: 0.05), `--benchmark` (flag: runs all 4 datasets), `--plot` (flag: calls `plot_federated_results.py`).
   - Delegates directly to `run_federated_benchmark()` in `src/federated/pipeline.py`.
2. **`run_federated.py`:**
   - Alternative CLI interface with `--sweep` flag to trigger all datasets.
3. **`scripts/run_pima_multiseed.py`:**
   - Executes multi-seed evaluation on Pima Diabetes over seeds `[42, 123, 999]`, computing mean and standard deviation.

---

### B. Data Loading & Preprocessing (`src/data_preprocessing.py`)
- **Pipeline Implementation:** `prepare_dataset(dataset_name, random_state)`
- **Data Ingestion:** Reads local CSV files from `data/`.
- **Zero Imputation:** For Pima Diabetes, biological zero values in `["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]` are replaced with `np.nan` and imputed via `SimpleImputer(strategy="median")`.
- **Split:** Stratified 80:20 train-test split via `train_test_split(..., stratify=y, test_size=0.2, random_state=random_state)`.
- **Scaling:** `StandardScaler()` fit on training features, followed by `MinMaxScaler(feature_range=(0, np.pi))` to map inputs to $[0, \pi]$.
- **Dimensionality Reduction:** `PCA(n_components=4, random_state=random_state)` fit on training data to compress high-dimensional datasets (e.g., 30 features for Breast Cancer, 24 for Kidney Disease) down to 4 quantum wires.
- **Architectural Observation:** Preprocessing is currently executed on the pooled global training partition prior to client distribution. While test data remains uncorrupted, true federated preprocessing requires clients to compute local sufficient statistics without central pooling.

---

### C. Partitioning & Label Noise Injection (`src/federated/non_iid.py`)
- **Dirichlet Non-IID Partitioning:** `partition_dirichlet(X, y, K=5, alpha=0.5, min_samples_per_class=3, random_state=42)`
  - Generates class-conditional distributions per client via `np.random.dirichlet([alpha] * K)` for each class $c \in \{0, 1\}$.
  - Enforces `min_samples_per_class` to prevent degenerate clients containing zero positive or negative cases.
- **Clinical Label Noise Injection:** `inject_label_noise(y, noise_rate=0.05, random_state=42)`
  - Flips label ($y \leftarrow 1 - y$) with probability $\eta = 0.05$ independently per client training set.
  - Crucially, holdout validation and test sets remain strictly uncorrupted.
- **Demographic Parity Tracking:** `compute_demographic_parity_gap(preds, sensitive_attr)` measures $|\mathbb{E}[\hat{y}=1 | A=0] - \mathbb{E}[\hat{y}=1 | A=1]|$ to audit fairness across client age/demographic groups.

---

### D. Quantum Circuit Definition (`src/federated/circuit.py`)
- **Ansatz Architecture:** 4 qubits ($Q=4$), 2 layers ($L=2$).
- **State Preparation:** `qml.AngleEmbedding(features, wires=range(4), rotation="Y")`.
- **Layer Structure:**
  - Single-qubit arbitrary Euler rotations `qml.Rot(phi, theta, omega, wires=i)` on each qubit $i \in \{0, 1, 2, 3\}$.
    - Parameters: $2 \times 4 \times 3 = 24$ rotation angles $\boldsymbol{\theta} \in \mathbb{R}^{2 \times 4 \times 3}$.
  - Entangling fabric: Circular CNOT topology with 8 pre-defined directed edges:
    - Layer 0: $(0,1), (1,2), (2,3), (3,0)$ (edges 0, 1, 2, 3)
    - Layer 1: $(0,2), (1,3), (2,0), (3,1)$ (edges 4, 5, 6, 7)
- **Topological Surgery Mask:** Binary vector $\mathbf{M} \in \{0, 1\}^8$. CNOT gate $i$ is executed if and only if $M_i = 1$. When $M_i = 0$, the CNOT is completely bypassed in the PennyLane QNode tape.
- **Measurement:** Expectation value of Pauli-Z on wire 0:
  $$\langle Z_0 \rangle \in [-1, 1]$$
- **Probability Output:**
  $$\hat{p}(\mathbf{x}) = \sigma(\langle Z_0 \rangle + \text{bias})$$
  where $\sigma(z) = \frac{1}{1 + e^{-z}}$ is a numerically clipped sigmoid function.

---

### E. Loss Function & Optimizer (`src/federated/client.py`)
- **Loss Function:** Square-Root Class-Weighted Binary Cross-Entropy with $L_2$ regularization:
  $$\mathcal{L}(\boldsymbol{\theta}, b) = -\frac{1}{N_k} \sum_{i=1}^{N_k} \left[ w_{\text{pos}} y_i \log(\hat{p}_i) + (1 - y_i) \log(1 - \hat{p}_i) \right] + \lambda_{\text{reg}} \|\boldsymbol{\theta}\|_2^2$$
  - Hard-coded positive weight cap:
    $$w_{\text{pos}} = \min\left(1.8, \sqrt{\frac{N_{\text{neg}}}{N_{\text{pos}}}}\right)$$
  - Hard-coded regularization: $\lambda_{\text{reg}} = 10^{-4}$.
- **Optimizer:** Scipy derivative-free `minimize(method="COBYLA")`
  - Options: `maxiter = max(30, max_iter)`, `rhobeg = 0.2`, `tol = 1e-3`.

---

### F. Layer-Wise Soft Circuit Surgery (`src/federated/circuit.py`, `src/federated/client.py`)
- **Composite Layer Vitality Score:**
  $$S_l = \text{mean}(|\boldsymbol{\theta}_l|) \times \mathcal{E}_l$$
  where $\mathcal{E}_l = N_{\text{active\_CNOT}}^{(l)} \times (1.0 + 0.2 \times \text{stride}_l)$.
- **Surgery Candidate Selection:**
  $$l^* = \arg\min_{l \in \{0, 1\}} S_l$$
- **Surgery Types:**
  - **Mild Soft Surgery (Proposed):** Excises alternating CNOTs in weakest layer (edges 1 and 3 of that layer), leaving edges 0 and 2 active. Reduces total physical CNOT count from $8 \to 6$ (-25.0%).
  - **Standard Soft Surgery (Ablation):** Excises all 4 CNOTs in weakest layer. Reduces total physical CNOT count from $8 \to 4$ (-50.0%).
- **Post-Surgery Fine-Tuning:** Client executes $E_{\text{ft}} = 25$ iterations of COBYLA to adapt remaining rotation angles to the trimmed entangling topology.

---

### G. Server Aggregation (`src/federated/server.py`)
- **Topological Consensus (Tier 1):**
  $$v_i = \sum_{k=1}^K \frac{N_k}{N_{\text{total}}} M_i^{(k)}$$
  $$M_{\text{global}, i} = \mathbb{I}(v_i \ge \gamma)$$
  where $\gamma = 0.5$ (majority voting threshold).
- **Mask-Aware Parameter Averaging (Tier 2):**
  $$\boldsymbol{\theta}_{\text{global}} = \sum_{k=1}^K \frac{N_k}{N_{\text{total}}} \boldsymbol{\theta}_k, \quad b_{\text{global}} = \sum_{k=1}^K \frac{N_k}{N_{\text{total}}} b_k$$
- **Threshold Calibration:** Validation-based search over $\tau \in [0.30, 0.70]$ maximizing:
  $$\text{Score} = 0.6 \times \text{BalancedAccuracy} + 0.4 \times \text{F1}$$
  subject to $\text{Recall} \ge 0.50$ and $\text{Specificity} \ge 0.30$.

---

### H. Explainability & Calibration (`src/federated/dual_surrogate.py`, `src/federated/calibration.py`)
- **Dual-Surrogate TreeSHAP:**
  - Fits an `XGBRegressor` on VQC predictions $\hat{p}(\mathbf{x})$ over the validation split.
  - Computes TreeSHAP feature attributions $\boldsymbol{\phi} \in \mathbb{R}^4$.
  - Measures Spearman rank correlation $\rho = \text{spearmanr}(\mathbf{r}_{\text{base}}, \mathbf{r}_{\text{surg}})$ between feature importance rankings before and after surgery.
- **Isotonic Risk Calibration:**
  - Fits scikit-learn `IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)` on validation split probabilities.
  - Computes uncalibrated and calibrated Brier score losses on test set.

---

### I. Evaluation Metrics & Reporting
- Metrics computed in `server.evaluate()` and `pipeline.py`:
  - `accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `active_cnots`, `demographic_parity_gap`, `Recall_Retention_%`, `TreeSHAP_rho`, `Brier_Uncalib`, `Brier_Calib`.
- Missing in current codebase (required for Q1 journal rigor):
  - Matthews Correlation Coefficient (MCC)
  - Area Under the Precision-Recall Curve (AUPRC)
  - Diagnostic Specificity (True Negative Rate)
  - Sensitivity at 90% Specificity
  - Expected Calibration Error (ECE)
  - Trivial all-positive predictor baseline row

---

## 4. Hard-Coded Hyperparameters Inventory

The following table catalogs all hard-coded parameters identified in the codebase that must be decoupled into YAML configurations:

| Parameter | Current Hard-Coded Value | Source Location | Target Config Field |
| :--- | :---: | :--- | :--- |
| `n_qubits` | `4` | `client.py:65`, `circuit.py:48`, `server.py:46` | `model.n_qubits` |
| `n_layers` | `2` | `client.py:66`, `circuit.py:49`, `server.py:47` | `model.n_layers` |
| `ansatz` | Rot + CNOT circular | `circuit.py:75` | `model.ansatz_type` |
| `kappa` (sigmoid scale) | `1.0` (implicit) | `circuit.py:32` | `model.kappa` |
| `lambda_reg` | `1e-4` | `client.py:113` | `training.lambda_reg` |
| `w_pos_min`, `w_pos_max` | `[1.0, 1.8]` | `client.py:61` | `training.w_pos_bounds` |
| `rounds` ($R$) | `6` | `pipeline.py:45`, `pipeline.py:84` | `federated.rounds` |
| `local_epochs` ($E$) | `50` | `pipeline.py:46`, `pipeline.py:85` | `federated.local_epochs` |
| `finetune_epochs` ($E_{\text{ft}}$) | `25` | `pipeline.py:47`, `pipeline.py:86` | `federated.finetune_epochs` |
| `round_surgery` | `1` (implicit: executed on round 1) | `pipeline.py:160` | `federated.round_surgery` |
| `gamma` (consensus threshold) | `0.5` | `server.py:38`, `server.py:70` | `federated.consensus_threshold` |
| `alpha` (Dirichlet) | `0.5` | `pipeline.py:82`, `main.py:45` | `data.alpha` |
| `noise_rate` ($\eta$) | `0.05` | `pipeline.py:83`, `main.py:48` | `data.noise_rate` |
| `K` (hospital silos) | `5` | `pipeline.py:84`, `main.py:51` | `federated.num_clients` |
| `min_samples_per_class` | `3` | `non_iid.py:22` | `data.min_samples_per_class` |
| `cobyla_rhobeg` | `0.2` | `client.py:121` | `optimizer.rhobeg` |
| `cobyla_tol` | `1e-3` | `client.py:121` | `optimizer.tol` |
| `cobyla_min_iter` | `30` | `client.py:116` | `optimizer.min_iter` |
| `seeds` | `[42, 123, 999]` | `run_pima_multiseed.py:20` | `reproducibility.seeds` |

---

## 5. Identified Technical Debt & Roadmap to Q1 Standard

1. **Feature Scaling vs. Angle Embedding Discrepancy:**
   - In `src/data_preprocessing.py`, features are scaled to $[0, \pi]$ via `MinMaxScaler(feature_range=(0, np.pi))`.
   - In `src/federated/circuit.py`, `qml.AngleEmbedding(features, wires=..., rotation="Y")` applies $R_y(x)$.
   - However, the manuscript text cited $R_y(2 \arcsin(\sqrt{x}))$, which strictly requires $x \in [0, 1]$.
   - *Resolution Plan (Phase 1):* Harmonize code and documentation to use direct angle scaling $x \in [0, \pi]$ with $R_y(x)$, or $x \in [0, 1]$ with $R_y(2 \arcsin(\sqrt{x}))$. Direct angle scaling $x \in [0, \pi]$ with $R_y(x)$ is standard in near-term VQC literature.
2. **Centralized Preprocessing in a Federated Study:**
   - Currently, `prepare_dataset()` standardizes and applies PCA to the combined training set before Dirichlet partitioning.
   - *Resolution Plan (Phase 1):* Implement federated preprocessing via aggregated client sufficient statistics (local sample counts, means, and covariance matrices).
3. **Ansatz Naming Inaccuracy:**
   - Code comments mention "StronglyEntanglingLayers", but the circuit implements single-qubit Euler rotations followed by circular CNOTs, which is a Hardware-Efficient Real Amplitude / Euler Ansatz.
   - *Resolution Plan (Phase 1):* Rename to `HardwareEfficientAnsatz` and update docstrings.
4. **Configuration Decoupling:**
   - *Resolution Plan (Phase 0):* Implement `configs/default.yaml`, `src/config_loader.py`, and `set_all_seeds()`.
