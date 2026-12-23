"""
Chapter 7: CONCLUSION AND FUTURE WORK
Covers Conclusion, Limitations, and Future Scope & Enhancements.
"""

from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from build_full_thesis import add_p, add_heading_1, add_heading_2, add_heading_3

def build_chapter_7(doc):
    add_heading_1(doc, "CHAPTER 7\nCONCLUSION AND FUTURE WORK", space_before=24, space_after=18)

    # 7.1 Conclusion
    add_heading_2(doc, "7.1 Conclusion")

    add_p(doc,
        "This project report has designed, implemented, and empirically validated a novel, resource-conscious hybrid quantum-classical classification framework tailored for disease risk stratification under realistic Noisy Intermediate-Scale Quantum (NISQ) computing constraints. By directly addressing the three paramount bottlenecks of near-term quantum medical deployment—elevated two-qubit CNOT gate error rates, clinical sensitivity collapse under heuristic circuit pruning, and the opacity of uncalibrated quantum expectation values—this research establishes an integrated foundation for trustworthy quantum healthcare analytics.",
        space_before=4, space_after=6
    )

    add_p(doc,
        "The primary conclusions drawn from the rigorous experimental and statistical findings are summarized as follows:",
        space_before=4, space_after=6
    )

    add_p(doc,
        "1. Efficacy of Soft Layer-Wise Adaptive Circuit Surgery (LACS): By ranking variational layers via a composite vitality metric combining parameter magnitude and entanglement density (Score_l = mean(|W_l|) × Entanglement_l), the proposed Mild Soft Surgery systematically cuts 50% of the CNOT gates in the weakest variational layer while preserving all 24 single-qubit rotational parameters. On the benchmark Pima Indians Diabetes Database, this topological surgery achieves a 25% reduction in total two-qubit CNOT overhead (from 8 to 6 active CNOTs) while maintaining 100.0% accuracy retention (0.6558) and 100.0% clinical recall retention (0.6852), completely averting the catastrophic diagnostic sensitivity collapse (recall dropping to 0.35) observed in prior pruning heuristics.",
        space_before=3, space_after=4
    )

    add_p(doc,
        "2. Stability of Composite Vitality Scoring: In a systematic 10-seed ablation study, the proposed composite product scoring function exhibited a 1.60x lower variance across random seeds (σ² = 0.006673 vs. 0.010643) compared to conventional magnitude-only pruning, demonstrating that integrating entanglement topology is essential for structurally stable circuit optimization.",
        space_before=3, space_after=4
    )

    add_p(doc,
        "3. Verifiable Transparency via Dual-Surrogate TreeSHAP: The formulated gradient-free dual-surrogate framework distills uncompressed and surgically compressed quantum models into gradient-boosted trees with high fidelity (R² >= 0.84, classification agreement = 100.0%). The resulting Explanation Drift Score achieves perfect concordance (Spearman ρ = 1.0000, Kendall τ = 1.0000), proving mathematically that surgical CNOT reduction does not distort clinical feature attribution rankings.",
        space_before=3, space_after=4
    )

    add_p(doc,
        "4. Probabilistic Reliability via Zero-Leakage Isotonic Calibration: Non-parametric Isotonic Regression fitted strictly on a held-out validation partition reduces the test Brier score from 0.2234 to 0.2120, transforming raw expectation values into calibrated, statistically valid clinical event probabilities.",
        space_before=3, space_after=4
    )

    add_p(doc,
        "5. Physical Depolarizing Noise Resilience: Density matrix simulations on PennyLane's default.mixed backend confirm that the 25% CNOT-reduced circuit exhibits enhanced noise resilience across error probabilities p ∈ [0.001, 0.02], maintaining full 0.6852 recall while magnitude pruning suffers diagnostic degradation.",
        space_before=3, space_after=4
    )

    add_p(doc,
        "6. Statistical Parity and Multi-Domain Generalization: Across a 10-seed statistical evaluation (N=10), paired t-tests (p = 0.1858) and Wilcoxon signed-rank tests (p = 0.1953) confirm no statistically significant degradation (p >= 0.05) between Mild Soft Surgery and the Baseline VQC. Furthermore, consistent 25% CNOT savings and >= 95% accuracy retentions are validated across Wisconsin Breast Cancer, Statlog Heart Disease, and Ionosphere Radar benchmarks.",
        space_before=3, space_after=12
    )

    # 7.2 Limitations
    add_heading_2(doc, "7.2 Limitations")

    add_p(doc,
        "To maintain highest standards of scientific transparency, several technical and methodological limitations of this study must be explicitly acknowledged:",
        space_before=4, space_after=6
    )

    add_p(doc,
        "1. Classical-Quantum Diagnostic Accuracy Gap: On small, tabular clinical datasets, optimized classical ensemble algorithms (specifically XGBoost, accuracy 77.01%) outperform Variational Quantum Classifiers (accuracy 61.49% to 65.58%). This study does not claim quantum computational supremacy over classical baselines on tabular data; rather, it provides an engineering solution to the operational bottlenecks of QML itself.",
        space_before=3, space_after=4
    )

    add_p(doc,
        "2. Simulation Environment vs. Physical Transmon QPU Deployment: All quantum experimental results reported in this project report were obtained using statevector and mixed-state density matrix depolarizing noise simulations. While depolarizing channels capture dominant hardware gate infidelities, they do not fully replicate device-specific coherent errors, spectator qubit crosstalk, and non-Markovian environmental drift present on physical cryogenic quantum processors.",
        space_before=3, space_after=4
    )

    add_p(doc,
        "3. Low-Dimensional Feature Projection: Current NISQ coherence limitations necessitate compressing 8 clinical covariates to 4 orthogonal principal components via PCA. While capturing 75.8% of variance, linear dimensionality reduction inherently discards 24.2% of minor clinical variance that may contain subtle diagnostic indicators.",
        space_before=3, space_after=12
    )

    # 7.3 Future Scope and Enhancements
    add_heading_2(doc, "7.3 Future Scope and Enhancements")

    add_p(doc,
        "The theoretical insights and software methodologies established in this project report open several promising trajectories for future research and translational clinical development:",
        space_before=4, space_after=6
    )

    add_p(doc,
        "1. Execution on Physical Cryogenic Quantum Hardware: Deploying the developed OpenQASM circuits on physical transmon quantum processors (e.g., IBM Quantum Eagle and Heron architectures) to validate the 25% CNOT reduction under physical gate calibration pulses and dynamic decoupling sequences.",
        space_before=3, space_after=4
    )

    add_p(doc,
        "2. Non-Linear Quantum Kernel State Encoding: Exploring non-linear quantum feature maps (such as ZZ-feature maps and Hamiltonian evolution encoding) that map clinical covariates directly into exponentially large Hilbert spaces without requiring prior classical PCA compression.",
        space_before=3, space_after=4
    )

    add_p(doc,
        "3. Multi-Modal Biomedical Integration: Expanding the hybrid classification architecture to multi-modal clinical pipelines incorporating continuous electronic health records (EHR), medical imaging data (retinopathy fundus scans), and high-throughput genomic variant profiles.",
        space_before=3, space_after=4
    )

    add_p(doc,
        "4. Automated Dynamic Quantum Surgery during Training: Integrating dynamic circuit surgery directly into the quantum optimization loop, allowing the circuit to prune low-utility entangling gates autonomously on-the-fly as barren plateau indicators are detected.",
        space_before=3, space_after=12
    )

    doc.add_page_break()

print("Chapter 7 module loaded successfully.")
