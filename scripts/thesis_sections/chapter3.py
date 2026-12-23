"""
Chapter 3: SYSTEM REQUIREMENTS
Covers Hardware Requirements, Software Requirements, Dataset / Data Collection
(Pima Diabetes, Breast Cancer, Heart Disease, Ionosphere), Tools & Frameworks,
and System Environment Setup.
"""

from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from build_full_thesis import add_p, add_heading_1, add_heading_2, add_heading_3, add_tbl

def build_chapter_3(doc):
    add_heading_1(doc, "CHAPTER 3\nSYSTEM REQUIREMENTS", space_before=24, space_after=18)

    # 3.1 Hardware Requirements
    add_heading_2(doc, "3.1 Hardware Requirements")

    add_p(doc,
        "The computational experimentation, quantum circuit statevector simulation, physical depolarizing noise modeling, and dual-surrogate model training were conducted on a high-performance scientific computing workstation. Simulating quantum circuits classically requires tracking full statevectors of dimension 2ⁿ, where n is the number of simulated qubits. For n = 4 and n = 6 qubits, statevector dimensions are 16 and 64 complex amplitudes respectively; however, simulating mixed-state depolarizing noise on PennyLane's default.mixed backend requires tracking density matrices of dimension 2ⁿ × 2ⁿ (256 to 4,096 complex elements), necessitating adequate memory bandwidth and multi-core CPU parallelism.",
        space_before=4, space_after=6
    )

    add_p(doc,
        "The physical hardware specifications utilized throughout the experimental evaluations are formally detailed in Table 3.1.",
        space_before=4, space_after=6
    )

    hw_headers = ["HARDWARE COMPONENT", "TECHNICAL SPECIFICATIONS", "OPERATIONAL ROLE IN FRAMEWORK"]
    hw_rows = [
        [
            "Central Processing Unit (CPU)",
            "Intel Core i7 / AMD Ryzen 7 (8 Cores, 16 Threads, up to 4.8 GHz)",
            "Parallel multi-seed execution, classical model training, and density matrix state evolution."
        ],
        [
            "System Memory (RAM)",
            "16 GB to 32 GB DDR4/DDR5 (3200+ MHz)",
            "In-memory storage of clinical feature matrices, statevector buffers, and TreeSHAP calculation trees."
        ],
        [
            "Graphical Processing Unit (GPU)",
            "NVIDIA GeForce RTX Series (6GB+ VRAM, CUDA Cores)",
            "Acceleration of classical neural baselines (MLP) and parallel density matrix batch evaluations."
        ],
        [
            "Primary Storage",
            "512 GB NVMe M.2 Solid State Drive (Read: 3500 MB/s)",
            "High-throughput caching of dataset splits, serialized quantum circuit weights, and figure artifacts."
        ],
        [
            "Hardware Interface / Target",
            "IBM Quantum Transmon Backend Emulator / Cloud API",
            "Transpilation target for OpenQASM 2.0/3.0 circuits and hardware topology coupling maps."
        ]
    ]

    add_tbl(doc, hw_headers, hw_rows, col_widths=[1.8, 2.2, 2.7], tbl_label="3.1", caption_text="Hardware Specifications of Experimental Workstation")

    # 3.2 Software Requirements
    add_heading_2(doc, "3.2 Software Requirements")

    add_p(doc,
        "The software architecture is engineered within a modern, modular Python scientific computing ecosystem. To ensure absolute experimental reproducibility, deterministic random number generation is strictly enforced across NumPy, Python standard library, Scikit-learn, and PennyLane quantum simulators.",
        space_before=4, space_after=6
    )

    add_p(doc,
        "Table 3.2 summarizes the comprehensive software environment, language versions, and scientific frameworks deployed in this project work.",
        space_before=4, space_after=6
    )

    sw_headers = ["SOFTWARE / PACKAGE", "VERSION", "FUNCTIONAL ROLE IN ARCHITECTURE"]
    sw_rows = [
        ["Operating System", "Microsoft Windows 11 (64-bit) / Ubuntu 22.04 LTS", "Host execution environment with POSIX shell and PowerShell support."],
        ["Programming Language", "Python 3.10.x / 3.11.x (64-bit)", "Core language for end-to-end pipeline implementation and numerical algorithms."],
        ["Quantum ML Framework", "PennyLane (v0.35.0+)", "Differentiable quantum circuit construction, ansatz topologies, and simulator backends."],
        ["Quantum Backend Interface", "PennyLane-Qiskit / Qiskit (v1.0+)", "Noise modeling, transpilation, and OpenQASM circuit representation."],
        ["Classical ML Suite", "Scikit-Learn (v1.3.0+)", "Data scaling, PCA, classical baselines (LR, SVM, RF, MLP), and Isotonic Calibration."],
        ["Ensemble Boosted Trees", "XGBoost (v2.0.0+)", "High-performance gradient boosting for classical baseline and surrogate distillation."],
        ["Explainable AI Engine", "SHAP (v0.44.0+)", "TreeSHAP game-theoretic feature attribution and local waterfall visualization."],
        ["Numerical Computing", "NumPy (v1.24.0+) & Pandas (v2.0.0+)", "Multi-dimensional array processing, zero-artifact imputation, and tabular analytics."],
        ["Scientific Visualization", "Matplotlib (v3.8.0+) & Seaborn (v0.13.0+)", "High-resolution (300 DPI) publication figure generation and calibration reliability diagrams."]
    ]

    add_tbl(doc, sw_headers, sw_rows, col_widths=[1.8, 1.4, 3.5], tbl_label="3.2", caption_text="Software Environment and Framework Specifications")

    # 3.3 Dataset / Data Collection
    add_heading_2(doc, "3.3 Dataset / Data Collection")

    # 3.3.1
    add_heading_3(doc, "3.3.1 Primary Cohort: Pima Indians Diabetes Database")

    add_p(doc,
        "The primary clinical benchmark evaluated in this research is the Pima Indians Diabetes Database, curated by the National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK) and made publicly accessible via the University of California, Irvine (UCI) Machine Learning Repository. The cohort comprises clinical and physiological diagnostic measurements collected from N = 768 female patients of Pima Indian heritage aged 21 years and older residing near Phoenix, Arizona.",
        space_before=3, space_after=6
    )

    add_p(doc,
        "The Pima population exhibits a genetically and epidemiologically documented susceptibility to Type 2 diabetes mellitus, making this dataset the preeminent global benchmark for evaluating clinical diabetes risk prediction models. In this cohort, 268 patients (34.90%) are diagnosed with Type 2 diabetes according to World Health Organization (WHO) criteria (Outcome = 1), while 500 patients (65.10%) are non-diabetic controls (Outcome = 0), establishing a moderately imbalanced binary clinical classification task.",
        space_before=3, space_after=6
    )

    add_p(doc,
        "Each patient record includes eight continuous and discrete physiological covariates, as described in Table 3.3 alongside their physiological units, observed numerical ranges, and mean values.",
        space_before=3, space_after=6
    )

    # 3.3.2
    add_heading_3(doc, "3.3.2 Biological Zero Artifacts and Clinical Implications")

    add_p(doc,
        "A critical data quality pathology prevalent in clinical informatics—and particularly prominent in the Pima dataset—is the presence of biologically non-viable zero values recorded for physiological measurements. While a value of zero is medically valid for reproductive history (Pregnancies = 0), a physiological measurement of zero is incompatible with human biological life for five specific vital covariates:",
        space_before=3, space_after=6
    )

    add_p(doc,
        "Fasting Plasma Glucose (0 mg/dL): Represents fatal aglycemia; 5 records (0.65%) contain zeros.\n"
        "Diastolic Blood Pressure (0 mm Hg): Represents complete vascular circulatory collapse; 35 records (4.56%) contain zeros.\n"
        "Triceps Skinfold Thickness (0 mm): Biologically impossible absence of cutaneous adipose tissue; 227 records (29.56%) contain zeros.\n"
        "2-Hour Serum Insulin (0 μU/mL): Extremely rare in living non-Type-1 patients; 374 records (48.70%) contain zeros.\n"
        "Body Mass Index (0.0 kg/m²): Physical impossibility; 11 records (1.43%) contain zeros.",
        bold_prefix="• ", space_before=2, space_after=6
    )

    add_p(doc,
        "Treating these biological zero artifacts as genuine numerical values introduces profound algorithmic bias, skewing covariance matrices and distorting decision boundaries. In this project report, all such entries are converted to formal missing values (NaN) and imputed using strict zero-leakage training-set median values.",
        space_before=3, space_after=8
    )

    pima_headers = ["COVARIATE NAME", "CLINICAL DESCRIPTION", "UNITS", "DATA RANGE", "ZERO ARTIFACTS (%)"]
    pima_rows = [
        ["Pregnancies", "Number of times pregnant", "Count", "0 – 17", "0.0% (Valid)"],
        ["Glucose", "2-hour oral glucose tolerance test plasma glucose", "mg/dL", "44 – 199", "5 (0.65%)"],
        ["BloodPressure", "Diastolic blood pressure", "mm Hg", "24 – 122", "35 (4.56%)"],
        ["SkinThickness", "Triceps skin fold thickness", "mm", "7 – 99", "227 (29.56%)"],
        ["Insulin", "2-Hour serum insulin", "μU/mL", "14 – 846", "374 (48.70%)"],
        ["BMI", "Body Mass Index (weight in kg / (height in m)²)", "kg/m²", "18.2 – 67.1", "11 (1.43%)"],
        ["DiabetesPedigreeFunction", "Diabetes pedigree function (genetic risk score)", "Score", "0.078 – 2.42", "0.0% (Valid)"],
        ["Age", "Patient age in completed years", "Years", "21 – 81", "0.0% (Valid)"]
    ]

    add_tbl(doc, pima_headers, pima_rows, col_widths=[1.5, 2.3, 0.9, 1.1, 1.1], tbl_label="3.3", caption_text="Clinical Cohort Covariates and Physiological Statistics (Pima Diabetes Database)")

    # 3.3.3
    add_heading_3(doc, "3.3.3 Supplementary Benchmark Cohorts")

    add_p(doc,
        "To rigorously confirm that the proposed Layer-Wise Adaptive Circuit Surgery and Dual-Surrogate Explainability frameworks generalize beyond a single endocrinological dataset, three additional diverse benchmark datasets were incorporated into the experimental validation protocol:",
        space_before=3, space_after=6
    )

    add_p(doc,
        "Wisconsin Breast Cancer Diagnostic Dataset (UCI): Comprises N = 569 fine-needle aspirate biopsies of breast masses (212 malignant, 357 benign) characterized by 30 continuous nuclear morphological features. Evaluates oncology classification under severe class separability.",
        bold_prefix="1. ", space_before=2, space_after=4
    )

    add_p(doc,
        "Statlog Heart Disease Dataset (UCI): Comprises N = 270 clinical cardiac patients (120 with heart disease, 150 absence) described by 13 physiological attributes including resting blood pressure, serum cholesterol, electrocardiographic results, and maximum heart rate.",
        bold_prefix="2. ", space_before=2, space_after=4
    )

    add_p(doc,
        "Ionosphere Radar Dataset (UCI): A high-frequency phased-array radar dataset consisting of N = 351 radar signals (225 'good' demonstrating ionospheric structure, 126 'bad' passing through without reflection) described by 34 continuous electromagnetic features. Serves as a rigorous non-medical, physical benchmark to evaluate topological circuit compression in non-biological domains.",
        bold_prefix="3. ", space_before=2, space_after=8
    )

    ds_headers = ["DATASET KEY", "BENCHMARK NAME", "DOMAIN", "SAMPLES (N)", "FEATURES", "CLASS DISTRIBUTION"]
    ds_rows = [
        ["pima", "Pima Indians Diabetes (NIDDK)", "Endocrinology", "768", "8", "500 Neg (65.1%) / 268 Pos (34.9%)"],
        ["breast_cancer", "Wisconsin Breast Cancer (UCI)", "Oncology", "569", "30", "357 Benign (62.7%) / 212 Malignant (37.3%)"],
        ["heart_disease", "Statlog Heart Disease (UCI)", "Cardiology", "270", "13", "150 Absence (55.6%) / 120 Presence (44.4%)"],
        ["ionosphere", "Ionosphere Radar (UCI)", "Physical / Radar", "351", "34", "225 Good (64.1%) / 126 Bad (35.9%)"]
    ]

    add_tbl(doc, ds_headers, ds_rows, col_widths=[1.2, 1.8, 1.2, 0.8, 0.7, 1.8], tbl_label="3.4", caption_text="Summary of Benchmark Datasets Utilized in Cross-Domain Validation")

    # 3.4 Tools, Libraries, and Frameworks
    add_heading_2(doc, "3.4 Tools, Libraries, and Frameworks")

    add_p(doc,
        "The algorithmic modules of the proposed framework were implemented utilizing a purpose-built software stack combining leading scientific computing libraries:",
        space_before=4, space_after=6
    )

    add_p(doc,
        "PennyLane (Xanadu Quantum Technologies): PennyLane serves as the primary quantum computational framework. It provides automatic differentiation of quantum circuits via the parameter-shift rule and supports hybrid quantum-classical optimization loops. We deployed the default.qubit statevector simulator for noiseless algorithmic evaluations and default.mixed for density matrix depolarizing noise modeling.",
        bold_prefix="• ", space_before=2, space_after=4
    )

    add_p(doc,
        "Scikit-Learn: Utilized for data partitioning (StratifiedKFold, train_test_split), feature scaling (StandardScaler, MinMaxScaler), linear dimensionality reduction (PCA), classical baseline modeling (Logistic Regression, Support Vector Classifiers, Random Forests, Multi-Layer Perceptrons), and non-parametric Isotonic Regression probability calibration.",
        bold_prefix="• ", space_before=2, space_after=4
    )

    add_p(doc,
        "XGBoost (eXtreme Gradient Boosting): Deployed as both the strongest classical tabular classification baseline and the core distillation engine for the Dual-Surrogate TreeSHAP explainability module.",
        bold_prefix="• ", space_before=2, space_after=4
    )

    add_p(doc,
        "SHAP (SHapley Additive exPlanations): Utilized to calculate exact tree-based Shapley values for surrogate models A and B, generating global summary beeswarm distributions, mean absolute feature importance rankings, and local patient waterfall attribution plots.",
        bold_prefix="• ", space_before=2, space_after=12
    )

    # 3.5 System Environment Setup
    add_heading_2(doc, "3.5 System Environment Setup")

    add_p(doc,
        "To establish a fully reproducible experimental pipeline, the computational environment was instantiated inside an isolated Python virtual environment (.venv). All package versions were strictly frozen in requirements.txt.",
        space_before=4, space_after=6
    )

    add_p(doc,
        "System configuration parameters are centrally orchestrated through a declarative configuration file (config.json), which governs dataset selection, quantum register dimensions (n_qubits = 4), ansatz layer depth (n_layers = 2), optimizer selection (COBYLA vs. Adam), maximum optimization iterations (max_iter = 60), fine-tuning budgets (finetune_iter = 45), pruning ratios ([0.2, 0.4]), surgery strengths (mild, standard, progressive), noise error rates ([0.0, 0.001, 0.005, 0.01, 0.02]), and experimental random seeds ([42, 10, 101, 777, 999, 123, 256, 512, 888, 1234]).",
        space_before=4, space_after=6
    )

    add_p(doc,
        "Executing the master automated pipeline script (run_pipeline.py) orchestrates the entire sequence from raw data ingestion to LaTeX and CSV report generation, ensuring complete scientific transparency and end-to-end verifiability.",
        space_before=4, space_after=12
    )

    doc.add_page_break()

print("Chapter 3 module loaded successfully.")
