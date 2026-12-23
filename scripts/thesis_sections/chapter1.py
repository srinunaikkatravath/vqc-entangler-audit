"""
Chapter 1: INTRODUCTION
Covers Background, Problem Statement, Motivation, Aim and Objectives,
Scope of the Project, Research Contributions, and Report Organization.
"""

from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from build_full_thesis import add_p, add_heading_1, add_heading_2, add_heading_3

def build_chapter_1(doc):
    add_heading_1(doc, "CHAPTER 1\nINTRODUCTION", space_before=24, space_after=18)

    # 1.1 Background
    add_heading_2(doc, "1.1 Background")
    
    add_p(doc,
        "Metabolic health disorders, most prominently Type 2 Diabetes Mellitus (T2DM), represent one of the most critical public health crises of the twenty-first century. According to the International Diabetes Federation (IDF), more than 537 million adults between the ages of 20 and 79 currently live with diabetes worldwide, and epidemiological projections indicate that this figure will escalate to 783 million by 2045. Diabetes is characterized by chronic systemic hyperglycemia resulting from defects in insulin secretion, peripheral insulin action, or both. The pathophysiology involves progressive dysfunction of pancreatic beta cells in combination with peripheral insulin resistance in skeletal muscle, liver, and adipose tissue.",
        space_before=4, space_after=6
    )

    add_p(doc,
        "If left unmanaged or detected late in its disease trajectory, chronic hyperglycemia inflicts severe, irreversible damage across multiple physiological organ systems. Microvascular complications include diabetic retinopathy (a leading cause of preventable adult blindness), diabetic nephropathy (progressing to end-stage renal disease requiring hemodialysis or renal transplantation), and peripheral diabetic neuropathy (resulting in sensory loss, lower-extremity ulcerations, and non-traumatic amputations). Concurrently, macrovascular complications encompass coronary artery disease, acute myocardial infarction, peripheral arterial occlusive disease, and ischemic stroke. These debilitating sequelae impose immense socioeconomic burdens on public healthcare infrastructures and drastically diminish patient life expectancy and quality of life.",
        space_before=4, space_after=6
    )

    add_p(doc,
        "Consequently, early diagnostic risk stratification is of paramount clinical importance. Timely identification of asymptomatic or early-stage individuals through non-invasive physiological indicators allows healthcare providers to initiate targeted lifestyle interventions, nutritional counseling, and prophylactic pharmacotherapy, significantly halting or reversing disease progression. Over recent decades, computerized diagnostic decision support systems leveraging classical Machine Learning (ML) techniques—such as Logistic Regression, Support Vector Machines (SVM), Random Forests, and Gradient Boosted Decision Trees (XGBoost)—have demonstrated considerable utility in predicting diabetic onset from clinical cohorts.",
        space_before=4, space_after=6
    )

    add_p(doc,
        "Despite their predictive power, classical machine learning models often encounter intrinsic mathematical ceilings when attempting to unravel highly non-linear, multi-body feature dependencies embedded within complex biomedical datasets. High-dimensional clinical spaces often feature subtle, synergistic correlations between metabolic covariates (such as fasting plasma glucose levels, insulin resistance indices, triceps skinfold thickness, and maternal gestational history) that are difficult to separate using classical hyperplane boundaries or polynomial kernel functions without severe risk of empirical overfitting.",
        space_before=4, space_after=6
    )

    add_p(doc,
        "In this technological landscape, Quantum Machine Learning (QML) has surfaced as a revolutionary computational paradigm that bridges the principles of quantum mechanics with modern pattern recognition theory. In particular, Variational Quantum Classifiers (VQCs)—implemented via Parameterized Quantum Circuits (PQCs)—have attracted substantial scientific interest. By exploiting fundamental quantum phenomena such as quantum superposition, Hilbert space state expansion, and multi-qubit entanglement, VQCs can map classical clinical vectors into exponentially large, non-linear Hilbert feature spaces. This non-linear transformation allows the quantum circuit to construct optimal separating quantum hyperplanes, unlocking the potential to uncover intricate physiological interactions that remain obscured within classical diagnostic frameworks.",
        space_before=4, space_after=12
    )

    # 1.2 Problem Statement
    add_heading_2(doc, "1.2 Problem Statement")

    add_p(doc,
        "Although Variational Quantum Classifiers offer profound theoretical advantages, translating parameterized quantum algorithms from abstract mathematical formalisms into viable, trustworthy clinical diagnostic workflows faces four fundamental, interconnected physical and algorithmic bottlenecks on contemporary quantum computing hardware:",
        space_before=4, space_after=6
    )

    add_p(doc,
        "Physical NISQ Coherence Limits and Two-Qubit Gate Dominance: Contemporary physical quantum processors operate within the Noisy Intermediate-Scale Quantum (NISQ) era. On physical transmon and ion-trap quantum hardware, two-qubit entangling gates—specifically Controlled-NOT (CNOT) operations—exhibit physical error rates that are one to two orders of magnitude higher (10⁻² to 10⁻³) than single-qubit rotational operations (10⁻³ to 10⁻⁴). Furthermore, dense cyclic entangling topologies drastically expand circuit depth, rapidly exceeding the microsecond coherence lifetimes (T₁, T₂) of physical qubits. This deep circuit execution induces barren plateau phenomena where cost function gradients vanish exponentially with circuit depth, arresting parameter convergence and rendering deep quantum models clinically inoperable.",
        bold_prefix="1. ", space_before=4, space_after=6
    )

    add_p(doc,
        "Catastrophic Diagnostic Sensitivity Collapse under Heuristic Circuit Pruning: To mitigate circuit depth and gate error accumulation, existing literature predominantly relies on unstructured magnitude-based weight pruning or coarse layer excision. While unstructured pruning eliminates rotational weights, it leaves noisy two-qubit CNOT entangling gates entirely intact, failing to alleviate the primary source of physical hardware noise. Conversely, naive excision of complete variational layers destroys essential multi-qubit entanglement structures, triggering a catastrophic collapse in clinical sensitivity (recall drops to ~0.35). In medical diagnostics, a collapse in recall is medically unacceptable because it generates catastrophic false negative rates, causing high-risk diabetic patients to be discharged without clinical intervention.",
        bold_prefix="2. ", space_before=4, space_after=6
    )

    add_p(doc,
        "The Opaque Quantum Black-Box and Intractability of Quantum Explainability: Clinical healthcare deployment requires high accountability, transparency, and clinical trust. Regulators and medical practitioners cannot deploy black-box diagnostic models without verifiable explanations of feature importance. However, calculating game-theoretic Shapley values directly on quantum circuits requires thousands of parameter-shift gradient evaluations, introducing exponential computational latency that is physically and economically intractable for clinical screening. Furthermore, existing circuit compression techniques operate blindly without evaluating whether structural pruning distorts feature attribution profiles.",
        bold_prefix="3. ", space_before=4, space_after=6
    )

    add_p(doc,
        "Uncalibrated Quantum Expectation Values and Severe Clinical Miscalibration: Variational quantum circuits perform measurement by projecting output states onto Pauli observables, yielding continuous expectation values <Z₀> bounded in [-1, +1]. When converted to probabilities via naive affine scaling or sigmoid activations, these raw outputs exhibit severe clinical miscalibration. Uncalibrated risk scores do not reflect true statistical event probabilities, which misguides clinical triage thresholds and distorts physician risk assessment.",
        bold_prefix="4. ", space_before=4, space_after=12
    )

    # 1.3 Motivation
    add_heading_2(doc, "1.3 Motivation")

    add_p(doc,
        "The overarching motivation of this project work is driven by the urgent clinical imperative to construct a robust, hardware-conscious, and fully interpretable hybrid quantum-classical diagnostic system capable of real-world deployment on noisy quantum architectures. Bridging the gap between theoretical quantum advantage and pragmatic healthcare engineering requires an integrated paradigm shift:",
        space_before=4, space_after=6
    )

    add_p(doc,
        "First, hardware constraints necessitate moving beyond brute-force parameter pruning toward selective, topological entangling gate reduction. Since two-qubit CNOT gates represent the dominant source of depolarizing noise, decoherence, and crosstalk in superconducting quantum processors, developing an analytical circuit surgery methodology that safely excises entangling gates while preserving essential rotational parameters is crucial to running quantum classifiers within NISQ coherence budgets.",
        space_before=4, space_after=6
    )

    add_p(doc,
        "Second, patient safety mandates that circuit compression must not compromise clinical sensitivity. In clinical screening, missing a positive diabetic patient carries severe medical repercussions, including accelerated organ failure and premature mortality. Developing a controllable, multi-strength surgical framework that maintains 100% recall retention relative to the uncompressed baseline is an essential prerequisite for ethical medical AI deployment.",
        space_before=4, space_after=6
    )

    add_p(doc,
        "Third, clinical adoption requires mathematically verifiable explainability and rigorous probability calibration. Clinicians must understand precisely which physiological covariates drive high-risk predictions. By developing a dual-surrogate distillation framework, we can achieve millisecond-speed TreeSHAP explanations and mathematically audit post-surgery explanation fidelity. Coupling this with non-parametric isotonic probability calibration guarantees that the predicted risk values represent true mathematical probabilities, providing physicians with trustworthy, actionable risk stratification.",
        space_before=4, space_after=12
    )

    # 1.4 Aim and Objectives
    add_heading_2(doc, "1.4 Aim and Objectives")

    add_p(doc,
        "The primary aim of this research is to design, implement, and empirically validate an integrated, resource-aware hybrid quantum-classical variational classification framework featuring layer-wise adaptive circuit surgery, dual-surrogate explainability auditing, and clinical risk calibration for disease risk stratification under realistic NISQ constraints.",
        space_before=4, space_after=8
    )

    add_p(doc,
        "To accomplish this comprehensive aim, the specific research objectives are formulated as follows:",
        space_before=4, space_after=6
    )

    add_p(doc,
        "Formulate a Strict Zero-Leakage Clinical Data Pipeline: Design and construct an end-to-end biomedical preprocessing workflow that handles physiological missing data (biological zero artifacts) using median imputation fitted exclusively on training splits, standardizes covariates, and projects clinical features via Principal Component Analysis (PCA) onto bounded angle rotation intervals [0, π] for optimal quantum state preparation.",
        bold_prefix="1. ", space_before=2, space_after=4
    )

    add_p(doc,
        "Architect a Variational Quantum Classifier (VQC): Implement a parameterized quantum classifier in PennyLane utilizing Strongly Entangling Layers ansatz topologies across 4-qubit registers, and benchmark gradient-free (COBYLA) versus gradient-based (Adam) optimization schemes.",
        bold_prefix="2. ", space_before=2, space_after=4
    )

    add_p(doc,
        "Develop Layer-Wise Adaptive Circuit Surgery (LACS): Formulate an analytical layer vitality scoring function combining parameter magnitude and entanglement density (Score_l = mean(|W_l|) × Entanglement_l) to identify low-utility variational layers, and implement a multi-strength soft surgery engine that excises two-qubit CNOT gates while preserving single-qubit rotational expressive capacity.",
        bold_prefix="3. ", space_before=2, space_after=4
    )

    add_p(doc,
        "Construct a Dual-Surrogate TreeSHAP Explainability Framework: Develop a gradient-free tree distillation framework training dual gradient-boosted surrogates (Surrogate A on baseline VQC, Surrogate B on surgically compressed VQC) to compute global and local SHAP explanations and track feature attribution drift via rank correlation metrics (Spearman rho and Kendall tau).",
        bold_prefix="4. ", space_before=2, space_after=4
    )

    add_p(doc,
        "Implement Zero-Leakage Clinical Risk Probability Calibration: Formulate a non-parametric Isotonic Regression calibration engine fitted strictly on a held-out validation partition to transform raw quantum expectation values into calibrated, statistically valid clinical risk probabilities.",
        bold_prefix="5. ", space_before=2, space_after=4
    )

    add_p(doc,
        "Perform Empirical Physical Noise and Statistical Validation: Simulate realistic mixed-state depolarizing noise across error rates p in [0.001, 0.02], conduct multi-seed statistical significance testing across 10 random initializations, and cross-validate the methodology across four distinct biomedical and physical benchmark datasets.",
        bold_prefix="6. ", space_before=2, space_after=12
    )

    # 1.5 Scope of the Project
    add_heading_2(doc, "1.5 Scope of the Project")

    add_p(doc,
        "The scope of this project encompasses the design, mathematical formulation, software implementation, and empirical validation of hybrid quantum-classical algorithms tailored for clinical risk stratification. The primary clinical benchmark utilized is the Pima Indians Diabetes Database (N=768) obtained from the National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK), with secondary cross-domain validations conducted on the Wisconsin Breast Cancer, Statlog Heart Disease, and Ionosphere Radar datasets.",
        space_before=4, space_after=6
    )

    add_p(doc,
        "The computational architecture centers on statevector simulation and mixed-state depolarizing noise modeling utilizing PennyLane and Qiskit backends on high-performance multi-core computing nodes. The investigation rigorously explores circuit depths from 1 to 3, register sizes of 4 and 6 qubits, parameter pruning ratios of 20% and 40%, and multiple surgical de-entanglement strengths (Mild, Standard, Progressive). To maintain strict academic integrity, physical execution on cloud-hosted transmon quantum hardware (e.g., IBM Quantum QPUs) is scoped as a future translation phase; hardware execution interfaces and QASM transpilation scripts are provided for seamless future deployment.",
        space_before=4, space_after=12
    )

    # 1.6 Research Contributions
    add_heading_2(doc, "1.6 Research Contributions")

    add_p(doc,
        "This project report delivers six key scientific and technical contributions to the domains of Quantum Machine Learning, biomedical engineering, and Explainable AI:",
        space_before=4, space_after=6
    )

    add_p(doc,
        "Soft Layer-Wise Adaptive Circuit Surgery (LACS): Unlike existing heuristic pruning methods that either excise entire variational layers or prune single-qubit parameters without reducing noisy CNOT gates, our proposed Mild Soft Surgery safely cuts 50% of the CNOT gates in the weakest variational layer while retaining all 24 rotational parameters. This achieves 100% accuracy retention (0.6558) and 100% clinical recall retention (0.6852) on Pima Diabetes with a 25% reduction in total two-qubit CNOT overhead.",
        bold_prefix="Contribution 1: ", space_before=3, space_after=6
    )

    add_p(doc,
        "Composite Layer Scoring Function and Systematic Ablation: We formulate a novel composite vitality scoring function (Score_l = mean(|W_l|) × Entanglement_l) and demonstrate across 10 random seeds that incorporating entanglement density reduces layer selection variance by 1.60x compared to conventional magnitude-only pruning, preventing structural misclassification of variational layer utility.",
        bold_prefix="Contribution 2: ", space_before=3, space_after=6
    )

    add_p(doc,
        "Dual-Surrogate TreeSHAP Explainability and Explanation Drift Score: We establish a gradient-free dual-surrogate framework that distills quantum decision surfaces into gradient-boosted trees with high fidelity (R² >= 0.84, Agreement = 100.0%). We define the Explanation Drift Score, proving that surgical CNOT de-entanglement incurs zero clinical feature attribution rank distortion (Spearman rho = 1.0000, Kendall tau = 1.0000).",
        bold_prefix="Contribution 3: ", space_before=3, space_after=6
    )

    add_p(doc,
        "Zero-Leakage Clinical Risk Probability Calibration: We integrate non-parametric Isotonic Regression fitted strictly on a held-out validation partition, demonstrating a reduction in the test Brier score from 0.2234 to 0.2120 and aligning continuous expectation values with true physiological event frequencies.",
        bold_prefix="Contribution 4: ", space_before=3, space_after=6
    )

    add_p(doc,
        "Empirical Depolarizing Noise Resilience: Through extensive mixed-state noise modeling across error probabilities p in [0.001, 0.02], we demonstrate that eliminating 25% of two-qubit CNOT error injection points enhances hardware noise resilience, yielding superior accuracy retention under physical noise regimes.",
        bold_prefix="Contribution 5: ", space_before=3, space_after=6
    )

    add_p(doc,
        "Multi-Seed Statistical Rigor and Cross-Domain Validation: We conduct a 10-seed statistical evaluation (N=10) reporting Mean ± Standard Deviation and 95% Confidence Intervals across 8 diagnostic metrics. Paired statistical hypothesis tests confirm that Mild Soft Surgery maintains statistical parity (p >= 0.05) with the uncompressed baseline while delivering guaranteed 25% CNOT hardware savings across diverse medical datasets.",
        bold_prefix="Contribution 6: ", space_before=3, space_after=12
    )

    # 1.7 Report Organization
    add_heading_2(doc, "1.7 Report Organization")

    add_p(doc,
        "The remainder of this project report is systematically organized into seven comprehensive chapters as follows:",
        space_before=4, space_after=6
    )

    add_p(doc,
        "Chapter 2: Literature Survey presents a thorough review of contemporary scholarship across classical machine learning in diabetes screening, variational quantum circuits in healthcare, quantum circuit compression and pruning techniques, explainable AI and surrogate distillation, and clinical probability calibration. It includes an extensive comparative study table, identifies prominent research gaps, and highlights the rationale for the proposed framework.",
        space_before=3, space_after=4
    )

    add_p(doc,
        "Chapter 3: System Requirements outlines the hardware architecture, software packages, scientific libraries, and system environment setup required for the research. It provides in-depth physiological and statistical characterizations of the Pima Indians Diabetes cohort and the supplementary cross-domain benchmarks.",
        space_before=3, space_after=4
    )

    add_p(doc,
        "Chapter 4: Proposed Methodology presents the comprehensive theoretical and architectural formulation of the hybrid quantum-classical framework. It details the end-to-end clinical workflow, describes each functional module, specifies formal algorithmic pseudocode, provides complete mathematical formulations across state preparation, ansatz evolution, circuit surgery, surrogate explainability, and isotonic calibration, and details system assumptions and constraints.",
        space_before=3, space_after=4
    )

    add_p(doc,
        "Chapter 5: Implementation elaborates on the practical implementation details of the pipeline. It covers zero-leakage data preprocessing, PennyLane QNode circuit implementations, the circuit surgery engine, dual-surrogate distillation, automated pipeline scripts, and sample outputs including loss convergence curves, confusion matrices, ROC curves, and patient-level TreeSHAP waterfall explanations.",
        space_before=3, space_after=4
    )

    add_p(doc,
        "Chapter 6: Results and Discussion provides an exhaustive presentation and critical analysis of experimental findings across classical baselines, quantum architectural grids, circuit compression and surgery, layer scoring ablation, dual-surrogate explainability drift, clinical calibration, depolarizing noise resilience, multi-dataset benchmarks, and 10-seed paired statistical significance tests.",
        space_before=3, space_after=4
    )

    add_p(doc,
        "Chapter 7: Conclusion and Future Work summarizes the research contributions, outlines the technical and hardware limitations of the current study, and delineates exciting avenues for future enhancements including physical transmon QPU execution and multi-modal clinical scaling.",
        space_before=3, space_after=12
    )

    doc.add_page_break()

print("Chapter 1 module loaded successfully.")
