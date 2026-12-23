import os
import sys
import win32com.client

def scan_pages(docx_path):
    word = win32com.client.Dispatch("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    wdoc = word.Documents.Open(os.path.abspath(docx_path))
    wdoc.Repaginate()

    s1_range = wdoc.Sections(1).Range
    s2_range = wdoc.Sections(2).Range

    front_matter_items = [
        ("CERTIFICATE", "CERTIFICATE"),
        ("STUDENT DECLARATION", "STUDENT DECLARATION"),
        ("ACKNOWLEDGEMENTS", "ACKNOWLEDGEMENTS"),
        ("ABSTRACT", "ABSTRACT"),
        ("LIST OF FIGURES", "LIST OF FIGURES"),
        ("LIST OF TABLES", "LIST OF TABLES"),
        ("LIST OF ABBREVIATIONS", "LIST OF ABBREVIATIONS")
    ]

    def int_to_roman(n):
        val = [1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1]
        syb = ["m", "cm", "d", "cd", "c", "xc", "l", "xl", "x", "ix", "v", "iv", "i"]
        res = ''
        for i in range(len(val)):
            while n >= val[i]:
                res += syb[i]
                n -= val[i]
        return res

    front_pages = {}
    for key, text in front_matter_items:
        rng = wdoc.Sections(1).Range
        rng.Find.ClearFormatting()
        if rng.Find.Execute(text, True):
            pg_int = rng.Information(1)
            front_pages[key] = int_to_roman(int(pg_int))

    body_items = [
        ("CHAPTER 1", "CHAPTER 1", True),
        ("1.1 Background", "1.1 Background", False),
        ("1.2 Problem Statement", "1.2 Problem Statement", False),
        ("1.3 Motivation", "1.3 Motivation", False),
        ("1.4 Aim and Objectives", "1.4 Aim and Objectives", False),
        ("1.5 Scope of the Project", "1.5 Scope of the Project", False),
        ("1.6 Research Contributions", "1.6 Research Contributions", False),
        ("1.7 Report Organization", "1.7 Report Organization", False),
        ("CHAPTER 2", "CHAPTER 2", True),
        ("2.1 Introduction to Literature", "2.1 Introduction to Literature", False),
        ("2.2 Related Works", "2.2 Related Works", False),
        ("   2.2.1 Classical ML Approaches in Metabolic Disease Prediction", "2.2.1 Classical ML Approaches", False),
        ("   2.2.2 Parameterized Quantum Circuits and VQCs in Healthcare", "2.2.2 Parameterized Quantum Circuits", False),
        ("   2.2.3 Quantum Circuit Compression, Pruning, and Architecture Search", "2.2.3 Quantum Circuit Compression", False),
        ("   2.2.4 Explainable AI (XAI) and Surrogate Explainability in Quantum Models", "2.2.4 Explainable AI", False),
        ("   2.2.5 Probability Calibration and Uncertainty Quantification in Healthcare", "2.2.5 Probability Calibration", False),
        ("2.3 Comparative Study Table", "2.3 Comparative Study Table", False),
        ("2.4 Research Gap", "2.4 Research Gap", False),
        ("2.5 Summary", "2.5 Summary", False),
        ("CHAPTER 3", "CHAPTER 3", True),
        ("3.1 Hardware Requirements", "3.1 Hardware Requirements", False),
        ("3.2 Software Requirements", "3.2 Software Requirements", False),
        ("3.3 Dataset / Data Collection", "3.3 Dataset / Data Collection", False),
        ("   3.3.1 Primary Cohort: Pima Indians Diabetes Database", "3.3.1 Primary Cohort", False),
        ("   3.3.2 Biological Zero Artifacts and Clinical Implications", "3.3.2 Biological Zero Artifacts", False),
        ("   3.3.3 Supplementary Benchmark Cohorts", "3.3.3 Supplementary Benchmark Cohorts", False),
        ("3.4 Tools, Libraries, and Frameworks", "3.4 Tools, Libraries, and Frameworks", False),
        ("3.5 System Environment Setup", "3.5 System Environment Setup", False),
        ("CHAPTER 4", "CHAPTER 4", True),
        ("4.1 Overall Architecture", "4.1 Overall Architecture", False),
        ("4.2 Workflow", "4.2 Workflow", False),
        ("4.3 Module Description", "4.3 Module Description", False),
        ("   4.3.1 Clinical Data Preprocessing and Leakage Prevention Module", "4.3.1 Clinical Data Preprocessing", False),
        ("   4.3.2 Quantum Angle Encoding and State Preparation Module", "4.3.2 Quantum Angle Encoding", False),
        ("   4.3.3 Parameterized Variational Quantum Circuit (VQC) Module", "4.3.3 Parameterized Variational Quantum Circuit", False),
        ("   4.3.4 Layer-Wise Adaptive Circuit Surgery (LACS) Module", "4.3.4 Layer-Wise Adaptive Circuit Surgery", False),
        ("   4.3.5 Dual-Surrogate TreeSHAP Explainability Module", "4.3.5 Dual-Surrogate TreeSHAP", False),
        ("   4.3.6 Clinical Risk Calibration Module", "4.3.6 Clinical Risk Calibration", False),
        ("4.4 Algorithms", "4.4 Algorithms", False),
        ("   4.4.1 Algorithm 4.1: Composite Layer Scoring and Soft Circuit Surgery", "Algorithm 4.1", False),
        ("   4.4.2 Algorithm 4.2: Dual-Surrogate Distillation and Explanation Drift Audit", "Algorithm 4.2", False),
        ("   4.4.3 Algorithm 4.3: Zero-Leakage Isotonic Clinical Risk Calibration", "Algorithm 4.3", False),
        ("4.5 Mathematical Formulation", "4.5 Mathematical Formulation", False),
        ("   4.5.1 Quantum State Preparation and Pauli-Y Angle Encoding", "4.5.1 Quantum State Preparation", False),
        ("   4.5.2 Unitary Evolution under Strongly Entangling Layers", "4.5.2 Unitary Evolution under Strongly", False),
        ("   4.5.3 Expectation Value Measurement and Clinical Classification", "4.5.3 Expectation Value Measurement", False),
        ("   4.5.4 Layer Contribution Scoring (Magnitude × Entanglement Density)", "4.5.4 Layer Contribution Scoring", False),
        ("   4.5.5 Mild Soft Surgery Operator and CNOT Ring Excision", "4.5.5 Mild Soft Surgery Operator", False),
        ("   4.5.6 Dual-Surrogate Fidelity, Agreement, and Explanation Drift", "4.5.6 Dual-Surrogate Fidelity", False),
        ("   4.5.7 Isotonic Regression Optimization Problem and Brier Score", "4.5.7 Isotonic Regression", False),
        ("4.6 Assumptions and Constraints", "4.6 Assumptions and Constraints", False),
        ("CHAPTER 5", "CHAPTER 5", True),
        ("5.1 Implementation Overview", "5.1 Implementation Overview", False),
        ("5.2 Data Preprocessing Implementation", "5.2 Data Preprocessing Implementation", False),
        ("5.3 Model Training and Parameter Settings", "5.3 Model Training and Parameter Settings", False),
        ("5.4 Module-wise Implementation Details", "5.4 Module-wise Implementation Details", False),
        ("5.5 Pipeline & Workflow Execution", "5.5 Pipeline & Workflow Execution", False),
        ("5.6 Output Screenshots / Sample Outputs", "5.6 Output Screenshots / Sample Outputs", False),
        ("CHAPTER 6", "CHAPTER 6", True),
        ("6.1 Experimental Setup", "6.1 Experimental Setup", False),
        ("6.2 Evaluation Metrics", "6.2 Evaluation Metrics", False),
        ("6.3 Comprehensive Results", "6.3 Comprehensive Results", False),
        ("   6.3.1 Classical Baselines vs. Baseline VQC Performance", "6.3.1 Classical Baselines", False),
        ("   6.3.2 Circuit Architectural Grid Analysis (Depths 1–3, 4 vs 6 Qubits)", "6.3.2 Circuit Architectural Grid", False),
        ("   6.3.3 Circuit Compression and Soft Surgery Benchmarking", "6.3.3 Circuit Compression", False),
        ("   6.3.4 Layer Scoring Function Ablation", "6.3.4 Layer Scoring Function Ablation", False),
        ("   6.3.5 Dual-Surrogate Explainability and Explanation Drift Tracking", "6.3.5 Dual-Surrogate Explainability", False),
        ("   6.3.6 Clinical Risk Calibration Analysis", "6.3.6 Clinical Risk Calibration", False),
        ("   6.3.7 Physical NISQ Depolarizing Noise Resilience Analysis", "6.3.7 Physical NISQ Depolarizing Noise", False),
        ("   6.3.8 Multi-Dataset Validation Across Biomedical Benchmarks", "6.3.8 Multi-Dataset Validation", False),
        ("   6.3.9 Multi-Seed Statistical Significance and Paired Hypothesis Testing", "6.3.9 Multi-Seed Statistical Significance", False),
        ("6.4 Comparison with Existing Methods", "6.4 Comparison with Existing Methods", False),
        ("6.5 Discussion and Observations", "6.5 Discussion and Observations", False),
        ("CHAPTER 7", "CHAPTER 7", True),
        ("7.1 Conclusion", "7.1 Conclusion", False),
        ("7.2 Limitations", "7.2 Limitations", False),
        ("7.3 Future Scope and Enhancements", "7.3 Future Scope and Enhancements", False),
        ("REFERENCES", "REFERENCES", True)
    ]

    body_pages = {}
    for key, text, is_centered_chapter in body_items:
        rng = wdoc.Sections(2).Range
        rng.Find.ClearFormatting()
        if is_centered_chapter:
            while rng.Find.Execute(text, True):
                if rng.Paragraphs(1).Alignment == 1:
                    body_pages[key] = str(rng.Information(1))
                    break
        else:
            if rng.Find.Execute(text, False):
                body_pages[key] = str(rng.Information(1))

    fig_items = [
        "4.1", "4.2", "5.1", "5.2", "5.3", "5.4",
        "6.1", "6.2", "6.3", "6.4", "6.5", "6.6",
        "6.7", "6.8", "6.9", "6.10", "6.11", "6.12",
        "6.13", "6.14"
    ]
    fig_pages = {}
    for f_lbl in fig_items:
        rng = wdoc.Sections(2).Range
        rng.Find.ClearFormatting()
        if rng.Find.Execute(f"Fig. {f_lbl}:", False):
            fig_pages[f_lbl] = str(rng.Information(1))

    tbl_items = [
        "2.1", "3.1", "3.2", "3.3", "3.4",
        "6.1", "6.2", "6.3", "6.4", "6.5",
        "6.6", "6.7", "6.8", "6.9", "6.10",
        "6.11", "6.12"
    ]
    tbl_pages = {}
    for t_lbl in tbl_items:
        rng = wdoc.Sections(2).Range
        rng.Find.ClearFormatting()
        if rng.Find.Execute(f"Table {t_lbl}:", False):
            tbl_pages[t_lbl] = str(rng.Information(1))

    wdoc.Close(False)
    word.Quit()
    return front_pages, body_pages, fig_pages, tbl_pages

if __name__ == "__main__":
    fp, bp, fgp, tp = scan_pages("Project_Report.docx")
    print("\n--- FRONT MATTER ---")
    for k, v in fp.items():
        print(f"{k:<30} -> {v}")
    print("\n--- BODY SECTIONS ---")
    for k, v in bp.items():
        print(f"{k:<70} -> Page {v}")
    print("\n--- FIGURES ---")
    for k, v in fgp.items():
        print(f"Fig. {k:<5} -> Page {v}")
    print("\n--- TABLES ---")
    for k, v in tp.items():
        print(f"Table {k:<5} -> Page {v}")
