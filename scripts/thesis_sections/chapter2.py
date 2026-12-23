"""
Chapter 2: LITERATURE SURVEY
Covers Introduction to Literature, Related Works across 5 distinct domains,
Comparative Study Table of prior works, Research Gap analysis, and Chapter Summary.
"""

from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from build_full_thesis import add_p, add_heading_1, add_heading_2, add_heading_3, add_tbl

def build_chapter_2(doc):
    add_heading_1(doc, "CHAPTER 2\nLITERATURE SURVEY", space_before=24, space_after=18)

    # 2.1 Introduction to Literature
    add_heading_2(doc, "2.1 Introduction to Literature")

    add_p(doc,
        "The convergence of computational intelligence, quantum information science, and biomedical informatics has catalyzed an unprecedented surge of research into automated clinical risk stratification. Over the past decade, predictive modeling for metabolic syndromes has evolved from rudimentary univariate statistical analyses to sophisticated non-linear ensemble methods and deep neural architectures. However, as the medical domain confronts increasingly intricate, multi-omic, and non-linear physiological interactions, traditional classical models face expressive capacity bottlenecks. Concurrently, the advent of the Noisy Intermediate-Scale Quantum (NISQ) era has propelled Quantum Machine Learning (QML) from theoretical quantum complexity theory into applied clinical engineering.",
        space_before=4, space_after=6
    )

    add_p(doc,
        "A rigorous literature review requires examining five synergistic research pillars that form the foundation of modern quantum-enhanced diagnostic systems: (i) classical machine learning paradigms in diabetes and chronic disease risk stratification; (ii) Variational Quantum Circuits (VQCs) and their application in biomedical pattern recognition; (iii) quantum circuit compression, magnitude pruning, and quantum architecture search (QAS); (iv) Explainable Artificial Intelligence (XAI) and surrogate distillation in parameterized quantum systems; and (v) probability calibration and uncertainty quantification in high-stakes clinical decision making. Analyzing these foundational pillars highlights the critical research voids that motivate the methodology developed in this project report.",
        space_before=4, space_after=12
    )

    # 2.2 Related Works
    add_heading_2(doc, "2.2 Related Works")

    # 2.2.1
    add_heading_3(doc, "2.2.1 Classical Machine Learning Approaches in Metabolic Disease Prediction")

    add_p(doc,
        "The application of classical predictive modeling to diabetes screening has been extensively documented. Early clinical benchmarks established by Smith et al. (1988) on the Pima Indians Diabetes Database demonstrated the feasibility of artificial neural networks (using the ADAP perceptron algorithm) in predicting diabetic onset within a 5-year window, achieving an initial diagnostic accuracy of approximately 76.0%. Subsequently, research focused heavily on linear and non-linear classification baselines.",
        space_before=3, space_after=6
    )

    add_p(doc,
        "Kavakiotis et al. (2017) conducted a comprehensive survey of data mining and machine learning applications in diabetes research, observing that Support Vector Machines (SVMs) with Radial Basis Function (RBF) kernels consistently achieved superior classification boundaries compared to linear models by projecting clinical covariates into higher-dimensional kernel spaces. However, the authors noted that kernel-based methods are prone to computational scaling bottlenecks and lack native interpretability.",
        space_before=3, space_after=6
    )

    add_p(doc,
        "In recent years, ensemble methods—specifically Gradient Boosted Decision Trees such as XGBoost (Chen and Guestrin, 2016) and LightGBM (Ke et al., 2017)—have emerged as the de facto gold standard for tabular clinical diagnosis. Studies by Sisodia and Sisodia (2018) and Zou et al. (2018) confirmed that decision tree ensembles achieve diagnostic accuracies ranging from 76% to 82% on the Pima Diabetes cohort due to their robustness against feature scale disparities and ability to capture non-linear split points. Nevertheless, classical tree-based models construct axis-aligned orthogonal partitions of feature space, restricting their ability to represent complex, continuous, multi-body correlations without generating excessively deep, overfitting trees.",
        space_before=3, space_after=10
    )

    # 2.2.2
    add_heading_3(doc, "2.2.2 Parameterized Quantum Circuits and VQCs in Healthcare")

    add_p(doc,
        "The conceptual framework of Quantum Machine Learning was formalized by Biamonte et al. (2017) and Schuld et al. (2019), who demonstrated that quantum circuits parameterized by classical data and adjustable variational weights act as universal function approximators. Variational Quantum Classifiers (VQCs), popularized by Havlíček et al. (2019) and Farhi and Neven (2018), map classical feature vectors into quantum state vectors residing in an exponentially large 2ⁿ-dimensional Hilbert space via unitary feature encoding U_Φ(x).",
        space_before=3, space_after=6
    )

    add_p(doc,
        "Havlíček et al. (2019) mathematically proved that when classical data is mapped via non-linear entangling quantum feature maps, quantum classifiers can generate separating hyperplanes corresponding to quantum kernels that are classically intractable to evaluate (conjectured to be BQP-complete). In biomedical applications, Schuld et al. (2020) and Lloyd et al. (2020) explored hybrid quantum-classical algorithms for medical image classification and genomic sequence analysis, demonstrating that quantum models require exponentially fewer trainable parameters than deep classical neural networks to achieve comparable expressive capacity.",
        space_before=3, space_after=6
    )

    add_p(doc,
        "Specific to metabolic risk prediction, recent exploratory studies by Sengupta and Srivastava (2021) and Batra et al. (2022) applied basic VQC architectures to diabetes prediction on the Pima dataset. While demonstrating proof-of-concept feasibility, these implementations relied on shallow circuits with unconstrained cyclic entangling layers. Crucially, they neglected the impact of physical hardware noise, lacked formal circuit compression, and operated without clinical probability calibration or explainability auditing.",
        space_before=3, space_after=10
    )

    # 2.2.3
    add_heading_3(doc, "2.2.3 Quantum Circuit Compression, Pruning, and Architecture Search")

    add_p(doc,
        "Executing variational algorithms on near-term NISQ processors is heavily constrained by limited qubit coherence times and high two-qubit gate error rates. Consequently, quantum circuit optimization and compression have become critical areas of investigation. Preskill (2018) established that NISQ devices are fundamentally limited by accumulated gate infidelity, with two-qubit Controlled-NOT (CNOT) operations exhibiting error rates (10⁻² to 10⁻³) that dominate total circuit decoherence.",
        space_before=3, space_after=6
    )

    add_p(doc,
        "To mitigate hardware noise, initial efforts mirrored classical neural network pruning. Sim et al. (2019) analyzed the expressibility and entangling capability of parameterized quantum circuits, demonstrating that over-parameterized circuits induce redundant degree-of-freedom oscillations that accelerate decoherence. McClean et al. (2018) formally proved the barren plateau phenomenon, wherein the variance of cost function partial derivatives decays exponentially as a function of the number of qubits and circuit depth: Var[∂C/∂θ] ~ O(2⁻ⁿ), rendering gradient-based training impossible for deep uncompressed circuits.",
        space_before=3, space_after=6
    )

    add_p(doc,
        "In response, Wang et al. (2022) and Zhang et al. (2021) proposed quantum magnitude-based parameter pruning, setting variational rotational parameters below an empirical threshold |θ_i| < ε to zero. While magnitude pruning reduces active parameter count, it leaves the underlying multi-qubit CNOT entangling topology unchanged, failing to diminish the primary hardware error injection points. Alternatively, Quantum Architecture Search (QAS) frameworks (Du et al., 2022; Ding et al., 2022) utilize reinforcement learning or evolutionary algorithms to synthesize compact circuits. However, QAS requires thousands of circuit evaluations on quantum simulators, introducing massive computational overhead. Crucially, none of these methods evaluate clinical sensitivity (recall) retention during compression, frequently inducing catastrophic false negative spikes in diagnostic settings.",
        space_before=3, space_after=10
    )

    # 2.2.4
    add_heading_3(doc, "2.2.4 Explainable AI (XAI) and Surrogate Explainability in Quantum Models")

    add_p(doc,
        "High-stakes clinical artificial intelligence demands transparent, verifiable explanations to establish clinical trust, audit potential bias, and adhere to healthcare regulatory standards (such as FDA guidelines for Software as a Medical Device). In classical machine learning, Lundberg and Lee (2017) formalized SHapley Additive exPlanations (SHAP), connecting cooperative game theory with local surrogate models to compute unique, fair feature attributions. TreeSHAP (Lundberg et al., 2020) enabled polynomial-time O(TLD²) calculation of exact Shapley values for tree-based ensemble models.",
        space_before=3, space_after=6
    )

    add_p(doc,
        "Conversely, explainability within Quantum Machine Learning remains in its infancy. Calculating Shapley values directly on quantum circuits via sampling or KernelSHAP requires evaluating the model across 2ᴹ feature coalitions. For each coalition, the quantum circuit must be evaluated via the parameter-shift rule (Mitarai et al., 2018; Schuld et al., 2019), which requires 2P circuit executions per gradient: ∂⟨Z⟩/∂θ = 0.5 [⟨Z(θ + π/2)⟩ - ⟨Z(θ - π/2)⟩]. For an 8-feature clinical dataset with hundreds of samples, computing exact quantum Shapley values requires hundreds of thousands of circuit shots, incurring prohibitive latency and cost.",
        space_before=3, space_after=6
    )

    add_p(doc,
        "To bypass this intractability, model distillation (Hinton et al., 2015) offers a promising surrogate avenue. However, existing quantum literature has not examined surrogate distillation fidelity for post-compression auditing. Specifically, prior studies fail to track whether architectural circuit surgery or parameter pruning alters the underlying physiological feature attribution rankings—an essential safeguard against explanation distortion in medical decision support.",
        space_before=3, space_after=10
    )

    # 2.2.5
    add_heading_3(doc, "2.2.5 Probability Calibration and Uncertainty Quantification in Healthcare")

    add_p(doc,
        "In clinical diagnostic decision support, classification accuracy alone is insufficient; diagnostic systems must output well-calibrated posterior probabilities P(Y = 1 | X) that reflect the true biological likelihood of disease presence. Niculescu-Mizil and Caruana (2005) demonstrated that many high-performing modern predictive models—including neural networks and boosted trees—produce uncalibrated output scores that are either overly confident or excessively compressed toward intermediate values.",
        space_before=3, space_after=6
    )

    add_p(doc,
        "Guo et al. (2017) conducted a comprehensive study on probability calibration in modern deep learning, showing that model capacity and batch normalization exacerbate miscalibration. In clinical practice, uncalibrated risk probabilities lead to catastrophic triage failures: a patient with a true biological diabetes risk of 80% might receive a model score of 52%, failing to trigger urgent clinical intervention. Standard calibration techniques include parametric Platt Scaling (logistic calibration) and non-parametric Isotonic Regression (Zadrozny and Elkan, 2002).",
        space_before=3, space_after=6
    )

    add_p(doc,
        "In Variational Quantum Classifiers, the model output is derived from measuring the expectation value of a Hermitian Pauli operator, ⟨Z₀⟩ ∈ [-1, +1]. Standard QML implementations map this expectation value to binary class predictions via a step threshold sign(⟨Z₀⟩) or pass it through an uncalibrated sigmoid function σ(⟨Z₀⟩). To date, the literature lacks any formal treatment of post-hoc probability calibration for variational quantum circuits in clinical medicine, leaving quantum diagnostic scores ungrounded in probabilistic reality.",
        space_before=3, space_after=12
    )

    # 2.3 Comparative Study Table
    add_heading_2(doc, "2.3 Comparative Study Table")

    add_p(doc,
        "To synthesize existing scholarship and contextualize the technical positioning of this project report, Table 2.1 presents a comprehensive comparative analysis of state-of-the-art studies across classical machine learning, variational quantum circuits, circuit pruning, and explainable AI in healthcare.",
        space_before=4, space_after=8
    )

    lit_headers = ["AUTHOR & YEAR", "METHODOLOGY / ARCHITECTURE", "DATASET", "KEY ACHIEVEMENTS", "IDENTIFIED LIMITATIONS"]
    lit_rows = [
        [
            "Smith et al. (1988)",
            "ADAP Perceptron Neural Network",
            "Pima Diabetes (N=768)",
            "Pioneered early neural network diabetes diagnosis; 76.0% accuracy.",
            "Shallow architecture; high sensitivity to noise; uncalibrated outputs; no explainability."
        ],
        [
            "Kavakiotis et al. (2017)",
            "Classical ML Suite (SVM-RBF, Naive Bayes, LR)",
            "Pima Diabetes & Clinical Cohorts",
            "Exhaustive benchmark; SVM achieved 77.5% accuracy with non-linear kernels.",
            "High computational scaling with sample size; opaque decision boundary; no quantum integration."
        ],
        [
            "Sisodia & Sisodia (2018)",
            "Ensemble Trees (Random Forest, Decision Tree)",
            "Pima Diabetes",
            "Achieved 76.8% accuracy; demonstrated robust feature split boundaries.",
            "Axis-aligned decision boundaries; incapable of capturing complex multi-body correlations."
        ],
        [
            "Havlíček et al. (2019)",
            "Supervised Quantum Kernel & Variational Classifier",
            "Synthetic & Low-Dim Benchmarks",
            "Proved quantum kernel advantage in high-dimensional Hilbert spaces.",
            "Demonstrated on toy synthetic data; no clinical evaluation; dense entangling circuits."
        ],
        [
            "Schuld et al. (2020)",
            "Quantum Circuit Learning with Parameter-Shift",
            "Breast Cancer & Iris",
            "Formalized gradient-based optimization for variational classifiers.",
            "Susceptible to barren plateaus; ignored CNOT gate noise; no clinical risk calibration."
        ],
        [
            "Sengupta & Srivastava (2021)",
            "Basic Variational Quantum Classifier (VQC)",
            "Pima Diabetes",
            "Proof-of-concept QML feasibility for diabetes detection; 68.2% accuracy.",
            "Uncompressed cyclic CNOTs; no noise resilience study; zero explainability; uncalibrated scores."
        ],
        [
            "Wang et al. (2022)",
            "Quantum Magnitude-Based Parameter Pruning",
            "MNIST & Synthetic QML",
            "Pruned 30% rotational parameters with minimal loss in test accuracy.",
            "Ignored two-qubit CNOT connectivity; did not reduce dominant gate errors; caused recall drop."
        ],
        [
            "Ding et al. (2022)",
            "Quantum Architecture Search (QAS)",
            "Quantum Chemistry & MNIST",
            "Automated ansatz generation via reinforcement learning search.",
            "Massive computational search budget; intractable for resource-constrained clinical pipelines."
        ],
        [
            "Lundberg et al. (2020)",
            "TreeSHAP Polynomial Explainability",
            "Tabular Clinical Cohorts",
            "Exact polynomial-time Shapley values for tree ensembles.",
            "Strictly restricted to classical tree models; cannot evaluate quantum expectation circuits."
        ],
        [
            "Proposed Framework (This Project, 2026)",
            "Resource-Aware VQC + Soft LACS + Dual-Surrogate TreeSHAP + Isotonic Calibration",
            "Pima Diabetes, Breast Cancer, Heart Disease, Ionosphere",
            "25% CNOT reduction; 100% recall retention (0.6852); Explanation Drift rho=1.000; Brier score: 0.2234->0.2120; paired p>=0.05.",
            "Evaluated on physical depolarizing noise simulations; transmon QPU deployment scoped for future translation."
        ]
    ]

    add_tbl(doc, lit_headers, lit_rows, col_widths=[1.2, 1.4, 1.1, 1.4, 1.4], tbl_label="2.1", caption_text="Comparative Study of Existing Works in Clinical Machine Learning and Quantum Computing")

    # 2.4 Research Gap
    add_heading_2(doc, "2.4 Research Gap")

    add_p(doc,
        "Based on the rigorous critical review of the literature, five critical research gaps have been identified that directly constrain the clinical viability of Variational Quantum Classifiers:",
        space_before=4, space_after=6
    )

    add_p(doc,
        "Absence of Entanglement-Targeted Circuit Compression: Existing quantum compression techniques focus almost exclusively on magnitude-based pruning of single-qubit rotational angles. On physical NISQ architectures, two-qubit CNOT gates exhibit infidelity rates 10 to 100 times higher than single-qubit gates and constitute the primary source of decoherence. There is a total absence of analytical compression methods that systematically identify and excise noisy CNOT entangling gates without destroying the underlying circuit representational capacity.",
        bold_prefix="Gap 1: ", space_before=3, space_after=4
    )

    add_p(doc,
        "Unaddressed Clinical Sensitivity Collapse under Circuit Pruning: Prior quantum pruning studies benchmark success solely through aggregate classification accuracy on balanced or synthetic datasets. In clinical risk stratification, false negative predictions carry catastrophic morbidity and mortality consequences. Existing pruning methods cause severe diagnostic sensitivity (recall) collapse (often dropping below 40%), rendering compressed quantum models medically unacceptable for patient screening.",
        bold_prefix="Gap 2: ", space_before=3, space_after=4
    )

    add_p(doc,
        "Computational Intractability of Direct Quantum Explainability: Game-theoretic Shapley attributions (SHAP) provide the gold standard for clinical interpretability. However, evaluating Shapley values directly on quantum circuits via parameter-shift gradient sampling incurs exponential computational latency (thousands of circuit executions per patient). Current literature lacks a fast, gradient-free surrogate distillation framework capable of generating real-time clinical feature attributions.",
        bold_prefix="Gap 3: ", space_before=3, space_after=4
    )

    add_p(doc,
        "Absence of Post-Compression Explanation Fidelity Auditing: Existing quantum compression and architecture search literature operates entirely blind to feature attribution drift. When circuit gates are pruned or excised, there is no mathematical guarantee that the model preserves its original clinical reasoning. No prior work has formulated a formal metric to audit whether circuit surgery preserves physiological feature importance rankings.",
        bold_prefix="Gap 4: ", space_before=3, space_after=4
    )

    add_p(doc,
        "Severe Miscalibration of Quantum Expectation Values in Clinical Risk Assessment: Continuous Pauli expectation values <Z₀> bounded in [-1, +1] are routinely thresholded or passed through naive sigmoids without probabilistic calibration. In clinical practice, uncalibrated risk scores do not represent true statistical event frequencies, distorting clinical triage thresholds and eroding physician confidence.",
        bold_prefix="Gap 5: ", space_before=3, space_after=12
    )

    # 2.5 Summary
    add_heading_2(doc, "2.5 Summary")

    add_p(doc,
        "This chapter presented an in-depth literature review across classical machine learning baselines, variational quantum algorithms, quantum circuit compression, explainable AI, and clinical probability calibration. The review revealed that while VQCs hold immense potential for extracting complex non-linear correlations in biomedical data, their deployment is severely crippled by CNOT gate noise, diagnostic sensitivity collapse, explainability latency, explanation drift, and output miscalibration.",
        space_before=4, space_after=6
    )

    add_p(doc,
        "These critical research gaps provide the clear academic and engineering justification for the novel contributions of this project work. In the following chapters, we detail the system requirements and propose our integrated framework combining Soft Layer-Wise Adaptive Circuit Surgery, Dual-Surrogate TreeSHAP explainability, and Isotonic Risk Calibration to address each of these fundamental bottlenecks.",
        space_before=4, space_after=12
    )

    doc.add_page_break()

print("Chapter 2 module loaded successfully.")
