"""
Chapter 4: PROPOSED METHODOLOGY
Covers Overall Architecture (with Fig 4.1), Workflow, Detailed Module Descriptions,
Formal Algorithms (4.1, 4.2, 4.3), Complete Mathematical Formulations,
and System Assumptions and Constraints.
"""

from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from build_full_thesis import (
    add_p, add_heading_1, add_heading_2, add_heading_3, 
    add_heading_4, add_fig, add_algorithm_box
)

def build_chapter_4(doc):
    add_heading_1(doc, "CHAPTER 4\nPROPOSED METHODOLOGY", space_before=24, space_after=18)

    # 4.1 Overall Architecture
    add_heading_2(doc, "4.1 Overall Architecture")

    add_p(doc,
        "The proposed methodology introduces a unified, resource-conscious hybrid quantum-classical diagnostic system specifically engineered to overcome the physical noise limitations and interpretability barriers of NISQ processors. Rather than treating the quantum circuit as an unconstrained black-box, the proposed framework establishes an end-to-end pipeline that integrates strict zero-leakage biomedical preprocessing, parameterized quantum state evolution, topological circuit surgery, dual-surrogate explainability distillation, and non-parametric clinical risk calibration.",
        space_before=4, space_after=6
    )

    add_p(doc,
        "The comprehensive structural architecture of the framework is illustrated in Figure 4.1. The architecture is partitioned into four interconnected functional tiers:",
        space_before=4, space_after=6
    )

    add_p(doc,
        "Clinical Data Preprocessing & Quantum State Preparation Tier: Ingests raw clinical patient vectors, executes median imputation of biological zeros strictly within training bounds, normalizes features, and projects covariates via Principal Component Analysis (PCA) onto bounded rotation angles in [0, π] to prevent modular state wrapping.",
        bold_prefix="Tier 1 — ", space_before=2, space_after=4
    )

    add_p(doc,
        "Variational Quantum Circuit & Hybrid Optimization Tier: Encodes bounded angles via tensor-product Pauli-Y rotations across a 4-qubit quantum register. Multi-layer Strongly Entangling Layers execute parameterized single-qubit Euler rotations and cyclic two-qubit CNOT entangling operations. Expectation values ⟨Z₀⟩ are measured and optimized via classical gradient-free (COBYLA) or gradient-based (Adam) optimization loops.",
        bold_prefix="Tier 2 — ", space_before=2, space_after=4
    )

    add_p(doc,
        "Layer-Wise Adaptive Circuit Surgery (LACS) Tier: Computes an analytical composite Layer Contribution Score combining parameter magnitude and entanglement density. Executes Mild Soft Surgery by de-entangling 50% of CNOT gates in the weakest variational layer while preserving all 24 single-qubit rotational parameters, followed by constrained parameter fine-tuning.",
        bold_prefix="Tier 3 — ", space_before=2, space_after=4
    )

    add_p(doc,
        "Dual-Surrogate Explainability & Clinical Calibration Tier: Trains dual gradient-boosted decision trees to distill the decision surfaces of both uncompressed and surgically compressed quantum models. Evaluates global and local TreeSHAP feature attributions and computes the Explanation Drift Score (Spearman ρ, Kendall τ). Simultaneously, non-parametric Isotonic Regression calibrates expectation scores into reliable clinical event probabilities.",
        bold_prefix="Tier 4 — ", space_before=2, space_after=10
    )

    # Embed Fig 4.1 System Architecture Diagram
    add_fig(doc, "results/figures/system_architecture_diagram.png", "4.1", 
            "Overall Architecture of the Proposed Resource-Aware Hybrid Quantum-Classical Framework, illustrating clinical data encoding, parameterized quantum circuit ansatz, Layer-Wise Adaptive Circuit Surgery (LACS), Dual-Surrogate TreeSHAP explainability, and Isotonic Risk Calibration.",
            width_in=6.0)

    # 4.2 Workflow
    add_heading_2(doc, "4.2 Workflow")

    add_p(doc,
        "The end-to-end clinical workflow proceeds through seven sequential operational phases, guaranteeing complete isolation of training and testing data while systematically compressing and validating the quantum model:",
        space_before=4, space_after=6
    )

    add_p(doc,
        "Phase 1: Stratified Clinical Partitioning — The raw clinical cohort D = {(xᵢ, yᵢ)} is partitioned using stratified random sampling into an 80% training set D_train (N=614) and a 20% independent test set D_test (N=154), preserving the physiological positive/negative disease ratio.",
        space_before=2, space_after=4
    )

    add_p(doc,
        "Phase 2: Strict Zero-Leakage Preprocessing — Biological zero measurements in D_train across vital covariates (Glucose, BloodPressure, SkinThickness, Insulin, BMI) are identified and replaced with the column medians of D_train. The identical median values and standard scaling parameters derived exclusively from D_train are then applied to D_test.",
        space_before=2, space_after=4
    )

    add_p(doc,
        "Phase 3: Quantum Angle Encoding — Principal Component Analysis fitted on D_train extracts the leading 4 orthogonal components capturing 75.8% of clinical variance. Features are scaled into [0, π] and mapped onto 4 qubits via tensor-product Ry(x̃ⱼ) rotations.",
        space_before=2, space_after=4
    )

    add_p(doc,
        "Phase 4: Baseline VQC Training — A 2-layer Strongly Entangling circuit is initialized with 24 rotational parameters and optimized using COBYLA on D_train for 60 iterations to minimize mean squared error loss, establishing the baseline quantum model.",
        space_before=2, space_after=4
    )

    add_p(doc,
        "Phase 5: Layer-Wise Adaptive Circuit Surgery — The trained variational layers are scored using the composite metric Score_l = mean(|W_l|) × Entanglement_l. Layer 1 is diagnosed as the weakest layer (Score = 12.96 vs. 15.56 for Layer 0). Mild Soft Surgery de-entangles 50% of the CNOT ring in Layer 1 (reducing CNOTs from 8 to 6). Constrained fine-tuning runs for 45 iterations.",
        space_before=2, space_after=4
    )

    add_p(doc,
        "Phase 6: Dual-Surrogate TreeSHAP Explainability Auditing — Surrogate Model A is distilled on predictions from Baseline VQC, while Surrogate Model B is distilled on predictions from the Soft Surgery VQC. TreeSHAP calculates feature attributions for both models. The Explanation Drift Score (Spearman ρ and Kendall τ) is evaluated to guarantee zero attribution rank inversion.",
        space_before=2, space_after=4
    )

    add_p(doc,
        "Phase 7: Clinical Probability Calibration & Risk Stratification — An internal validation partition (20% of D_train) is used to fit a monotonically increasing Isotonic Regression step function. Predictions on D_test are calibrated into true mathematical probabilities (0% to 100%), minimizing Brier score and clinical misclassification risk.",
        space_before=2, space_after=12
    )

    # 4.3 Module Description
    add_heading_2(doc, "4.3 Module Description")

    # 4.3.1
    add_heading_3(doc, "4.3.1 Clinical Data Preprocessing and Leakage Prevention Module")
    add_p(doc,
        "This module enforces clinical data hygiene and prevents methodological data leakage. In biomedical machine learning, fitting scalers or imputers across the entire dataset prior to splitting leaks target and distribution information from the test set into the training pipeline, artificially inflating performance metrics. This module encapsulates all transformations within a strict Scikit-learn Pipeline object. Median imputation replaces missing values, followed by Z-score standardization: z = (x - μ_train) / σ_train. PCA dimensionality reduction compresses the 8 clinical features into 4 orthogonal eigenvectors, which are then mapped to the quantum rotation interval [0, π] via min-max scaling.",
        space_before=3, space_after=8
    )

    # 4.3.2
    add_heading_3(doc, "4.3.2 Quantum Angle Encoding and State Preparation Module")
    add_p(doc,
        "Quantum feature encoding prepares classical data as valid quantum states. Given a transformed clinical vector x̃ ∈ [0, π]⁴, the 4-qubit register is initialized in the zero ground state |0⟩^{\u2297 4}. The module applies tensor-product single-qubit Pauli-Y rotations: |ψ₀(x̃)⟩ = \u2a02_{j=0}³ Ry(x̃ⱼ)|0⟩. Bounding rotations within [0, π] ensures that all quantum statevectors remain within the upper hemisphere of the Bloch sphere, avoiding 2π periodicity ambiguities where distinct physiological states could produce identical quantum state overlaps.",
        space_before=3, space_after=8
    )

    # 4.3.3
    add_heading_3(doc, "4.3.3 Parameterized Variational Quantum Circuit (VQC) Module")
    add_p(doc,
        "The core variational quantum classification engine is implemented using PennyLane's StronglyEntanglingLayers ansatz across L = 2 layers on n = 4 qubits. Each layer l contains 12 trainable parameters arranged in a 4 × 3 tensor W_l, applying arbitrary single-qubit Euler rotations Rot(α, β, γ) = Rz(γ)Ry(β)Rz(α) to each individual qubit. Following the rotational sub-layer, entangling operations are applied via a closed cyclic ring of Controlled-NOT (CNOT) gates with range parameter r = 1: CNOT(0→1), CNOT(1→2), CNOT(2→3), and CNOT(3→0). Across the 2 layers, the baseline circuit incorporates 24 variational parameters and 8 CNOT entangling gates, generating complex multi-qubit entanglement to capture non-linear physiological interactions across clinical covariates.",
        space_before=3, space_after=6
    )

    add_p(doc,
        "The complete parameterized unitary transformation acting on the 4-qubit Hilbert space is expressed as: U(W) = ∏_{l=1}^L [ U_{ent}^{(l)} (⨂_{j=0}^{n-1} Rot(α_{l,j}, β_{l,j}, γ_{l,j})) ]. The output scalar expectation value is extracted by measuring the Pauli-Z observable on the first qubit: ⟨Z₀⟩ = ⟨ψ(x̃, W)| (Z ⊗ I ⊗ I ⊗ I) |ψ(x̃, W)⟩. Measuring a single local observable rather than an extensive global operator preserves gradient variance and prevents barren plateau phenomena on near-term NISQ hardware.",
        space_before=3, space_after=8
    )

    add_fig(doc, "results/figures/vqc_circuit_topology.png", "4.2",
            "Parameterized Variational Quantum Classifier (VQC) Circuit Architecture with 4-Qubit Strongly Entangling Ansatz and Pauli-Y Angle Encoding. Displaying qubit register initialization |0000⟩, single-qubit rotations Ry(x̃ⱼ), multi-layer Euler rotations Rot(α, β, γ), CNOT entangling rings, and Pauli-Z measurement on Qubit 0.",
            width_in=5.8)

    # 4.3.4
    add_heading_3(doc, "4.3.4 Layer-Wise Adaptive Circuit Surgery (LACS) Module")
    add_p(doc,
        "The LACS module performs targeted topological compression of the variational ansatz. It computes an analytical vitality score for each variational layer by combining mean weight magnitude and entanglement density: Score_l = mean(|W_l|) × Entanglement_l. Rather than performing coarse layer deletion—which triggers catastrophic diagnostic sensitivity collapse—the module executes Mild Soft Surgery by de-entangling 50% of the CNOT gates in the weakest layer (excising CNOT(1→2) and CNOT(3→0) while retaining CNOT(0→1) and CNOT(2→3)). Crucially, all 24 rotational parameters are preserved. A subsequent constrained fine-tuning phase re-optimizes the remaining parameters over 45 iterations.",
        space_before=3, space_after=8
    )

    # 4.3.5
    add_heading_3(doc, "4.3.5 Dual-Surrogate TreeSHAP Explainability Module")
    add_p(doc,
        "To circumvent the exponential computational overhead of evaluating Shapley values directly on quantum circuits via parameter-shift rules, this module implements a dual-surrogate distillation framework. Two independent XGBoost gradient-boosted tree ensembles are trained: Surrogate A distills the decision boundary of the baseline uncompressed VQC, while Surrogate B distills the decision boundary of the surgically compressed VQC. High fidelity is verified (R² >= 0.84, classification agreement = 100.0%). TreeSHAP computes exact feature attributions in polynomial time. The module computes the Explanation Drift Score (Spearman rank correlation ρ and Kendall tau τ) between the attribution vectors of Surrogates A and B to guarantee that surgical compression does not distort clinical feature rankings.",
        space_before=3, space_after=8
    )

    # 4.3.6
    add_heading_3(doc, "4.3.6 Clinical Risk Calibration Module")
    add_p(doc,
        "Raw quantum expectation values ⟨Z₀⟩ ∈ [-1, +1] do not represent calibrated clinical probabilities. This module implements non-parametric Isotonic Regression to map raw expectation values to true posterior probabilities P(Y=1|X) ∈ [0, 1]. To eliminate data leakage, an internal 20% validation split is held out from the training set exclusively to fit the monotonic step function m̂ = argmin_{m} \u2211 (yᵢ - m(⟨Z₀⟩ᵢ))². The calibrated mapping is subsequently evaluated on the untouched test set, measuring improvements in Brier score and Expected Calibration Error (ECE).",
        space_before=3, space_after=12
    )

    # 4.4 Algorithms
    add_heading_2(doc, "4.4 Algorithms")

    # Algorithm 4.1
    alg1_lines = [
        "Algorithm 4.1: Composite Layer Scoring and Multi-Strength Soft Circuit Surgery",
        "─────────────────────────────────────────────────────────────────────────────",
        "Input:  Trained VQC weights W in R^{L x n x 3}, Entangling topology E, Strength S",
        "Output: Surgically modified circuit C_surg, Active CNOT count, Fine-tuned weights W*",
        "1:  Initialize layer vitality scores vector: V = zeros(L)",
        "2:  for l = 0 to L - 1 do",
        "3:      mag_score = mean(|W[l, :, :]|)",
        "4:      ent_density = count_active_cnots(E[l]) / n_qubits",
        "5:      V[l] = mag_score * ent_density",
        "6:  end for",
        "7:  l_target = argmin(V)   // Identify weakest variational layer",
        "8:  if S == 'mild' then",
        "9:      // Excising alternating disjoint CNOT pairs (50% reduction in l_target)",
        "10:     E_surg[l_target] = { (q, (q+1)%n) for q in {0, 2} }",
        "11:     Preserve all single-qubit rotational parameters: W_surg = W",
        "12: else if S == 'standard' then",
        "13:     E_surg[l_target] = empty_set  // Complete CNOT ring excision in l_target",
        "14: else if S == 'progressive' then",
        "15:     E_surg[l_target] = empty_set; W_surg[l_target, :, :] = 0  // Complete layer removal",
        "16: end if",
        "17: Re-initialize optimizer (COBYLA) with reduced topology E_surg and warm-start W_surg",
        "18: Execute constrained fine-tuning for N_fine = 45 iterations on D_train",
        "19: return C_surg, count_cnots(E_surg), W*"
    ]
    add_algorithm_box(doc, "4.1", "Composite Layer Scoring and Multi-Strength Soft Circuit Surgery", alg1_lines)

    # Algorithm 4.2
    alg2_lines = [
        "Algorithm 4.2: Dual-Surrogate Distillation and Explanation Drift Audit",
        "─────────────────────────────────────────────────────────────────────────────",
        "Input:  Baseline VQC M_base, Surgically Compressed VQC M_surg, Test Cohort X_test",
        "Output: Drift Score rho, Kendall tau, Global SHAP vectors Phi_A, Phi_B",
        "1:  Generate continuous expectation outputs on training cohort:",
        "2:      y_hat_base = M_base.predict_expectation(X_train)",
        "3:      y_hat_surg = M_surg.predict_expectation(X_train)",
        "4:  Train Surrogate A (XGBoost Regressor) on (X_train, y_hat_base)",
        "5:  Train Surrogate B (XGBoost Regressor) on (X_train, y_hat_surg)",
        "6:  Verify distillation fidelity on X_test: R^2_A >= 0.80 and R^2_B >= 0.80",
        "7:  Compute local Shapley values via TreeSHAP:",
        "8:      phi_A(x_i) = TreeSHAP(Surrogate_A, x_i) for all x_i in X_test",
        "9:      phi_B(x_i) = TreeSHAP(Surrogate_B, x_i) for all x_i in X_test",
        "10: Calculate global mean absolute feature importances:",
        "11:     Phi_A[j] = (1/N) * sum_{i=1}^N |phi_A(x_i)[j]| for each feature j",
        "12:     Phi_B[j] = (1/N) * sum_{i=1}^N |phi_B(x_i)[j]| for each feature j",
        "13: Compute Explanation Drift Metrics:",
        "14:     rho = SpearmanRankCorrelation(rank(Phi_A), rank(Phi_B))",
        "15:     tau = KendallTauDistance(rank(Phi_A), rank(Phi_B))",
        "16: if rho == 1.0 and tau == 1.0 then",
        "17:     Audit Status: APPROVED (Zero Clinical Explanation Drift)",
        "18: end if",
        "19: return rho, tau, Phi_A, Phi_B"
    ]
    add_algorithm_box(doc, "4.2", "Dual-Surrogate Distillation and Explanation Drift Audit", alg2_lines)

    # Algorithm 4.3
    alg3_lines = [
        "Algorithm 4.3: Zero-Leakage Isotonic Clinical Risk Calibration",
        "─────────────────────────────────────────────────────────────────────────────",
        "Input:  Training set D_train = {(x_i, y_i)}_{i=1}^N, Test set X_test, Trained VQC M",
        "Output: Calibrated Risk Probabilities P_cal in [0, 1] on X_test, Brier Score",
        "1:  Partition D_train into Sub-Train (80%) and Calibration-Validation (20%)",
        "2:  Fit VQC model M strictly on Sub-Train partition",
        "3:  Generate uncalibrated continuous expectation values on Validation split:",
        "4:      z_val = M.predict_expectation(X_val) in [-1, +1]",
        "5:  Transform to naive probability range [0, 1]: p_raw = (z_val + 1) / 2",
        "6:  Solve non-parametric Isotonic Regression optimization via Pool Adjacent Violators (PAVA):",
        "7:      m* = argmin_m sum_{i=1}^{N_val} (y_val[i] - m(p_raw[i]))^2  s.t. m is non-decreasing",
        "8:  Apply calibrated mapping m* to test cohort expectation values:",
        "9:      z_test = M.predict_expectation(X_test)",
        "10:     P_cal = m*((z_test + 1) / 2)",
        "11: Compute Test Brier Score: BS = (1/N_test) * sum_{i=1}^{N_test} (P_cal[i] - y_test[i])^2",
        "12: return P_cal, BS"
    ]
    add_algorithm_box(doc, "4.3", "Zero-Leakage Isotonic Clinical Risk Calibration", alg3_lines)

    # 4.5 Mathematical Formulation
    add_heading_2(doc, "4.5 Mathematical Formulation")

    # 4.5.1
    add_heading_3(doc, "4.5.1 Quantum State Preparation and Pauli-Y Angle Encoding")
    add_p(doc,
        "Let x = (x₁, x₂, ..., x_d)ᵀ ∈ ℝ^d represent a patient's preprocessed clinical covariate vector. Following Principal Component Analysis, the feature vector is projected to dimension d = 4 and scaled to the closed interval [0, π]:",
        space_before=3, space_after=4
    )
    add_p(doc,
        "x̃ⱼ = π · (xⱼ - min(xⱼ)) / (max(xⱼ) - min(xⱼ)) ∈ [0, π],  ∀ j ∈ {0, 1, 2, 3}",
        bold_prefix="Eq. (4.1): ", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=2, space_after=4
    )
    add_p(doc,
        "The 4-qubit register is initialized from the pure ground state |0⟩^{\u2297 4}. The state preparation unitary U_Φ(x̃) applies tensor-product Pauli-Y rotation operators:",
        space_before=2, space_after=4
    )
    add_p(doc,
        "|ψ₀(x̃)⟩ = U_Φ(x̃)|0⟩^{\u2297 4} = \u2a02_{j=0}³ Ry(x̃ⱼ)|0⟩ = \u2a02_{j=0}³ [ cos(x̃ⱼ / 2)|0⟩ + sin(x̃ⱼ / 2)|1⟩ ]",
        bold_prefix="Eq. (4.2): ", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=2, space_after=6
    )

    # 4.5.2
    add_heading_3(doc, "4.5.2 Unitary Evolution under Strongly Entangling Layers")
    add_p(doc,
        "The variational ansatz consists of L = 2 parameterized layers. Each layer l ∈ {0, 1} applies a unitary transformation U_l(W_l) composed of single-qubit Euler rotations followed by a cyclic entangling ring:",
        space_before=3, space_after=4
    )
    add_p(doc,
        "U_l(W_l) = U_ent^(l) · [ \u2a02_{j=0}³ Rot(W_{l,j,0}, W_{l,j,1}, W_{l,j,2}) ]",
        bold_prefix="Eq. (4.3): ", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=2, space_after=4
    )
    add_p(doc,
        "where the general single-qubit rotation Rot(α, β, γ) is decomposed in terms of Pauli-Z and Pauli-Y rotations as:",
        space_before=2, space_after=4
    )
    add_p(doc,
        "Rot(α, β, γ) = Rz(γ) Ry(β) Rz(α) = exp(-i γ Z / 2) exp(-i β Y / 2) exp(-i α Z / 2)",
        bold_prefix="Eq. (4.4): ", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=2, space_after=4
    )
    add_p(doc,
        "The cyclic entangling operator U_ent^(l) implements two-qubit Controlled-NOT gates arranged in a closed ring topology:",
        space_before=2, space_after=4
    )
    add_p(doc,
        "U_ent^(l) = \u220f_{j=0}³ CNOT_{j, (j+1) mod 4}",
        bold_prefix="Eq. (4.5): ", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=2, space_after=6
    )

    # 4.5.3
    add_heading_3(doc, "4.5.3 Expectation Value Measurement and Clinical Classification")
    add_p(doc,
        "The evolved quantum state |ψ(x̃, W)⟩ is given by the sequential application of the feature encoding and variational layers:",
        space_before=3, space_after=4
    )
    add_p(doc,
        "|ψ(x̃, W)⟩ = U₁(W₁) U₀(W₀) |ψ₀(x̃)⟩",
        bold_prefix="Eq. (4.6): ", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=2, space_after=4
    )
    add_p(doc,
        "Classification is performed by measuring the macroscopic expectation value of the Pauli-Z operator on the readout qubit (qubit 0):",
        space_before=2, space_after=4
    )
    add_p(doc,
        "⟨Z₀⟩(x̃, W) = ⟨ψ(x̃, W)| (Z₀ \u2297 I₁ \u2297 I₂ \u2297 I₃) |ψ(x̃, W)⟩ ∈ [-1, +1]",
        bold_prefix="Eq. (4.7): ", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=2, space_after=4
    )
    add_p(doc,
        "The binary classification decision rule with clinical decision threshold τ = 0 is defined as:",
        space_before=2, space_after=4
    )
    add_p(doc,
        "ŷ = 1  if ⟨Z₀⟩(x̃, W) >= 0;    ŷ = 0  if ⟨Z₀⟩(x̃, W) < 0",
        bold_prefix="Eq. (4.8): ", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=2, space_after=6
    )

    # 4.5.4
    add_heading_3(doc, "4.5.4 Layer Contribution Scoring (Magnitude × Entanglement Density)")
    add_p(doc,
        "To analytically assess the vitality of each variational layer l, we formulate a composite metric that jointly considers the parameter weight magnitude and the active entanglement connectivity:",
        space_before=3, space_after=4
    )
    add_p(doc,
        "Score_l = [ (1 / (3·n)) \u2211_{j=0}^{n-1} \u2211_{k=0}² |W_{l,j,k}| ] × [ |E_l| / n ]",
        bold_prefix="Eq. (4.9): ", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=2, space_after=4
    )
    add_p(doc,
        "where |E_l| denotes the number of active two-qubit CNOT entangling gates in layer l. The layer with the minimum score is targeted for surgical compression: l* = argmin_l (Score_l).",
        space_before=2, space_after=6
    )

    # 4.5.5
    add_heading_3(doc, "4.5.5 Mild Soft Surgery Operator and CNOT Ring Excision")
    add_p(doc,
        "Under Mild Soft Surgery, the full cyclic entangling operator U_ent^(l*) in the weakest layer is modified by excising alternating CNOT operations:",
        space_before=3, space_after=4
    )
    add_p(doc,
        "U_ent,mild^(l*) = CNOT_{0,1} · CNOT_{2,3}",
        bold_prefix="Eq. (4.10): ", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=2, space_after=4
    )
    add_p(doc,
        "This modification cuts 50% of the CNOT gates in layer l* (reducing total circuit CNOTs from 8 to 6, a 25% overall reduction), while strictly preserving all single-qubit rotational operations Rot(W_{l*,j,k}), maintaining full parameter expressibility.",
        space_before=2, space_after=6
    )

    # 4.5.6
    add_heading_3(doc, "4.5.6 Dual-Surrogate Fidelity, Agreement, and Explanation Drift")
    add_p(doc,
        "Let f_A(x) and f_B(x) denote the regression predictions of Surrogate A (distilling Baseline VQC) and Surrogate B (distilling Soft Surgery VQC). Distillation fidelity is quantified via the coefficient of determination R² and classification agreement:",
        space_before=3, space_after=4
    )
    add_p(doc,
        "R² = 1 - [ \u2211_{i=1}^N (⟨Z₀⟩ᵢ - f(xᵢ))² / \u2211_{i=1}^N (⟨Z₀⟩ᵢ - ⟨Z̄₀⟩)² ]",
        bold_prefix="Eq. (4.11): ", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=2, space_after=4
    )
    add_p(doc,
        "Let Φ_A, Φ_B ∈ ℝ^d represent the global mean absolute TreeSHAP attribution vectors for Surrogates A and B. The Explanation Drift Score is quantified using the Spearman rank correlation coefficient ρ:",
        space_before=2, space_after=4
    )
    add_p(doc,
        "ρ(Φ_A, Φ_B) = 1 - [ 6 \u2211_{j=1}^d (rank(Φ_{A,j}) - rank(Φ_{B,j}))² / (d (d² - 1)) ]",
        bold_prefix="Eq. (4.12): ", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=2, space_after=4
    )
    add_p(doc,
        "and Kendall's rank correlation coefficient τ:",
        space_before=2, space_after=4
    )
    add_p(doc,
        "τ(Φ_A, Φ_B) = (C - D) / [ (1/2) d (d - 1) ]",
        bold_prefix="Eq. (4.13): ", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=2, space_after=6
    )
    add_p(doc,
        "where C and D represent the number of concordant and discordant feature rank pairs respectively. A score of ρ = 1.000 and τ = 1.000 mathematically proves zero explanation drift.",
        space_before=2, space_after=6
    )

    # 4.5.7
    add_heading_3(doc, "4.5.7 Isotonic Regression Optimization Problem and Brier Score")
    add_p(doc,
        "Given raw uncalibrated probabilities p_i = (⟨Z₀⟩ᵢ + 1) / 2 and true binary diagnostic labels y_i ∈ {0, 1} on a held-out validation set of size N_val, Isotonic Regression solves the constrained quadratic program:",
        space_before=3, space_after=4
    )
    add_p(doc,
        "min_{m₁ <= m₂ <= ... <= m_{N_val}} \u2211_{i=1}^{N_val} (y_{(i)} - m_i)²,  subject to m_i <= m_{i+1}",
        bold_prefix="Eq. (4.14): ", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=2, space_after=4
    )
    add_p(doc,
        "solved efficiently via the Pool Adjacent Violators Algorithm (PAVA). The calibrated probabilistic predictions P_cal(y=1|x) are evaluated on the test set via the Brier Score:",
        space_before=2, space_after=4
    )
    add_p(doc,
        "Brier Score = (1 / N_test) \u2211_{i=1}^{N_test} (P_cal(y=1|xᵢ) - yᵢ)² ∈ [0, 1]",
        bold_prefix="Eq. (4.15): ", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=2, space_after=12
    )

    # 4.6 Assumptions and Constraints
    add_heading_2(doc, "4.6 Assumptions and Constraints")

    add_p(doc,
        "The mathematical formulation and implementation of the proposed framework operate under the following explicit assumptions and constraints:",
        space_before=4, space_after=6
    )

    add_p(doc,
        "Qubit Connectivity Topology: The baseline ansatz assumes a nearest-neighbor circular ring topology CNOT_{j, (j+1) mod n}. On physical quantum hardware with restricted linear or heavy-hex topologies, transpilation routing via SWAP gates may introduce additional gate overhead.",
        bold_prefix="1. ", space_before=2, space_after=4
    )

    add_p(doc,
        "Depolarizing Noise Channel Assumption: Physical noise modeling assumes single-qubit and two-qubit depolarizing error channels with error probabilities p in [0.001, 0.02], which represents the dominant error modality in superconducting transmons but abstracts away non-Markovian drift and thermal relaxation effects.",
        bold_prefix="2. ", space_before=2, space_after=4
    )

    add_p(doc,
        "Surrogate Distillation Capacity: Dual-surrogate explainability assumes that gradient-boosted trees possess sufficient expressive capacity to approximate the quantum decision surface (empirically confirmed by R² >= 0.84 and 100% classification agreement).",
        bold_prefix="3. ", space_before=2, space_after=4
    )

    add_p(doc,
        "Clinical Probability Monotonicity: Isotonic calibration assumes that higher raw quantum expectation values ⟨Z₀⟩ monotonically correspond to higher true physiological probabilities of disease.",
        bold_prefix="4. ", space_before=2, space_after=12
    )

    doc.add_page_break()

print("Chapter 4 module loaded successfully.")
