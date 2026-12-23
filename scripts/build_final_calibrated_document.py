"""
Build Final Calibrated Academic Project Document for External Evaluation.
Injects verified page numbers for all front matter, chapters, sections, figures, and tables.
Enforces multi-section layout:
- Section 1: Front Matter with lowercase Roman numerals (i, ii, iii...), Title page unnumbered.
- Section 2: Main Chapters starting at Arabic decimal Page 1.
"""

import os
import sys
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from thesis_sections.primary_pages import build_primary_pages
from thesis_sections.chapter1 import build_chapter_1
from thesis_sections.chapter2 import build_chapter_2
from thesis_sections.chapter3 import build_chapter_3
from thesis_sections.chapter4 import build_chapter_4
from thesis_sections.chapter5 import build_chapter_5
from thesis_sections.chapter6 import build_chapter_6
from thesis_sections.chapter7 import build_chapter_7
from thesis_sections.references import build_references

def add_roman_footer(section):
    """Add Roman numerals (i, ii, iii...) to Section 1 with Title Page suppressed."""
    section.different_first_page_header_footer = True
    
    footer = section.footer
    f_p = footer.paragraphs[0]
    f_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = f_p.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(120, 120, 120)
    
    fld1 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
    instr = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE \\* roman </w:instrText>')
    fld2 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
    fld3 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
    run._r.append(fld1)
    run._r.append(instr)
    run._r.append(fld2)
    run._r.append(fld3)

    first_footer = section.first_page_footer
    p_first = first_footer.paragraphs[0]
    p_first.text = ""

    sectPr = section._sectPr
    for el in sectPr.xpath('./w:pgNumType'):
        sectPr.remove(el)
    pgNumType = parse_xml(f'<w:pgNumType {nsdecls("w")} w:fmt="romanLower" w:start="1"/>')
    sectPr.append(pgNumType)

def add_arabic_footer(section):
    """Add Arabic page numbers (Page 1, Page 2...) restarting at 1 for Section 2."""
    section.different_first_page_header_footer = False
    section.footer.is_linked_to_previous = False
    section.header.is_linked_to_previous = False
    
    footer = section.footer
    f_p = footer.paragraphs[0]
    f_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run_pre = f_p.add_run("Page ")
    run_pre.font.name = "Times New Roman"
    run_pre.font.size = Pt(10)
    run_pre.font.color.rgb = RGBColor(100, 100, 100)
    
    run = f_p.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(100, 100, 100)
    
    fld1 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
    instr = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>')
    fld2 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
    fld3 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
    run._r.append(fld1)
    run._r.append(instr)
    run._r.append(fld2)
    run._r.append(fld3)

    sectPr = section._sectPr
    for el in sectPr.xpath('./w:pgNumType'):
        sectPr.remove(el)
    pgNumType = parse_xml(f'<w:pgNumType {nsdecls("w")} w:fmt="decimal" w:start="1"/>')
    sectPr.append(pgNumType)

# Exact calibrated Table of Contents
CALIBRATED_TOC = [
    ["", "CERTIFICATE", "ii"],
    ["", "STUDENT DECLARATION", "iii"],
    ["", "ACKNOWLEDGEMENTS", "iv"],
    ["", "ABSTRACT", "v"],
    ["", "LIST OF FIGURES", "xi"],
    ["", "LIST OF TABLES", "xiii"],
    ["", "LIST OF ABBREVIATIONS", "xiv"],
    ["1", "INTRODUCTION", "1"],
    ["", "1.1 Background", "1"],
    ["", "1.2 Problem Statement", "2"],
    ["", "1.3 Motivation", "3"],
    ["", "1.4 Aim and Objectives", "4"],
    ["", "1.5 Scope of the Project", "5"],
    ["", "1.6 Research Contributions", "6"],
    ["", "1.7 Report Organization", "7"],
    ["2", "LITERATURE SURVEY", "9"],
    ["", "2.1 Introduction to Literature", "9"],
    ["", "2.2 Related Works", "9"],
    ["", "   2.2.1 Classical ML Approaches in Metabolic Disease Prediction", "9"],
    ["", "   2.2.2 Parameterized Quantum Circuits and VQCs in Healthcare", "10"],
    ["", "   2.2.3 Quantum Circuit Compression, Pruning, and Architecture Search", "11"],
    ["", "   2.2.4 Explainable AI (XAI) and Surrogate Explainability in Quantum Models", "11"],
    ["", "   2.2.5 Probability Calibration and Uncertainty Quantification in Healthcare", "12"],
    ["", "2.3 Comparative Study Table", "13"],
    ["", "2.4 Research Gap", "14"],
    ["", "2.5 Summary", "15"],
    ["3", "SYSTEM REQUIREMENTS", "17"],
    ["", "3.1 Hardware Requirements", "17"],
    ["", "3.2 Software Requirements", "18"],
    ["", "3.3 Dataset / Data Collection", "18"],
    ["", "   3.3.1 Primary Cohort: Pima Indians Diabetes Database", "18"],
    ["", "   3.3.2 Biological Zero Artifacts and Clinical Implications", "19"],
    ["", "   3.3.3 Supplementary Benchmark Cohorts", "20"],
    ["", "3.4 Tools, Libraries, and Frameworks", "21"],
    ["", "3.5 System Environment Setup", "22"],
    ["4", "PROPOSED METHODOLOGY", "23"],
    ["", "4.1 Overall Architecture", "23"],
    ["", "4.2 Workflow", "24"],
    ["", "4.3 Module Description", "25"],
    ["", "   4.3.1 Clinical Data Preprocessing and Leakage Prevention Module", "25"],
    ["", "   4.3.2 Quantum Angle Encoding and State Preparation Module", "25"],
    ["", "   4.3.3 Parameterized Variational Quantum Circuit (VQC) Module", "26"],
    ["", "   4.3.4 Layer-Wise Adaptive Circuit Surgery (LACS) Module", "27"],
    ["", "   4.3.5 Dual-Surrogate TreeSHAP Explainability Module", "27"],
    ["", "   4.3.6 Clinical Risk Calibration Module", "28"],
    ["", "4.4 Algorithms", "28"],
    ["", "   4.4.1 Algorithm 4.1: Composite Layer Scoring and Soft Circuit Surgery", "28"],
    ["", "   4.4.2 Algorithm 4.2: Dual-Surrogate Distillation and Explanation Drift Audit", "29"],
    ["", "   4.4.3 Algorithm 4.3: Zero-Leakage Isotonic Clinical Risk Calibration", "29"],
    ["", "4.5 Mathematical Formulation", "30"],
    ["", "   4.5.1 Quantum State Preparation and Pauli-Y Angle Encoding", "30"],
    ["", "   4.5.2 Unitary Evolution under Strongly Entangling Layers", "30"],
    ["", "   4.5.3 Expectation Value Measurement and Clinical Classification", "30"],
    ["", "   4.5.4 Layer Contribution Scoring (Magnitude × Entanglement Density)", "31"],
    ["", "   4.5.5 Mild Soft Surgery Operator and CNOT Ring Excision", "31"],
    ["", "   4.5.6 Dual-Surrogate Fidelity, Agreement, and Explanation Drift", "31"],
    ["", "   4.5.7 Isotonic Regression Optimization Problem and Brier Score", "32"],
    ["", "4.6 Assumptions and Constraints", "32"],
    ["5", "IMPLEMENTATION", "33"],
    ["", "5.1 Implementation Overview", "33"],
    ["", "5.2 Data Preprocessing Implementation", "34"],
    ["", "5.3 Model Training and Parameter Settings", "34"],
    ["", "5.4 Module-wise Implementation Details", "35"],
    ["", "5.5 Pipeline & Workflow Execution", "35"],
    ["", "5.6 Output Screenshots / Sample Outputs", "36"],
    ["6", "RESULTS AND DISCUSSION", "39"],
    ["", "6.1 Experimental Setup", "39"],
    ["", "6.2 Evaluation Metrics", "39"],
    ["", "6.3 Comprehensive Results", "40"],
    ["", "   6.3.1 Classical Baselines vs. Baseline VQC Performance", "40"],
    ["", "   6.3.2 Circuit Architectural Grid Analysis (Depths 1–3, 4 vs 6 Qubits)", "41"],
    ["", "   6.3.3 Circuit Compression and Soft Surgery Benchmarking", "42"],
    ["", "   6.3.4 Layer Scoring Function Ablation", "44"],
    ["", "   6.3.5 Dual-Surrogate Explainability and Explanation Drift Tracking", "45"],
    ["", "   6.3.6 Clinical Risk Calibration Analysis", "47"],
    ["", "   6.3.7 Physical NISQ Depolarizing Noise Resilience Analysis", "49"],
    ["", "   6.3.8 Multi-Dataset Validation Across Biomedical Benchmarks", "50"],
    ["", "   6.3.9 Multi-Seed Statistical Significance and Paired Hypothesis Testing", "51"],
    ["", "6.4 Comparison with Existing Methods", "54"],
    ["", "6.5 Discussion and Observations", "55"],
    ["7", "CONCLUSION AND FUTURE WORK", "56"],
    ["", "7.1 Conclusion", "56"],
    ["", "7.2 Limitations", "57"],
    ["", "7.3 Future Scope and Enhancements", "58"],
    ["", "REFERENCES", "59"]
]

# Exact calibrated List of Figures (21 actual figures)
CALIBRATED_LOF = [
    ["4.1", "Overall Architecture of the Proposed Hybrid Quantum-Classical Clinical Framework", "24"],
    ["4.2", "Parameterized Variational Quantum Classifier (VQC) Circuit Architecture", "27"],
    ["5.1", "Variational Quantum Classifier Loss Convergence Dynamics and Training Trajectory", "36"],
    ["5.2", "Diagnostic Confusion Matrices Comparing Baseline VQC, Compressed VQC, and XGBoost", "36"],
    ["5.3", "Receiver Operating Characteristic (ROC) Curves across All Evaluated Models", "37"],
    ["5.4", "TreeSHAP Local Waterfall Explanations for Individual High-Risk Patient Risk Decisions", "37"],
    ["5.5", "TreeSHAP Local Waterfall Explanations for Individual Low-Risk Patient Protective Factors", "37"],
    ["6.1", "Circuit Architectural Depth and Qubit Grid Trade-off Analysis", "42"],
    ["6.2", "Parameter Compression vs. Diagnostic Metric Retention across Compression Techniques", "43"],
    ["6.3", "Pareto Frontier of Active Parameter Count and Circuit Depth vs. Classification Accuracy", "43"],
    ["6.4", "Classification Accuracy Retention as a Function of Active CNOT Entangling Gates", "44"],
    ["6.5", "Dual-Surrogate Explanation Drift Score (Spearman rho and Kendall tau) vs. Surgery Strength", "46"],
    ["6.6", "Global TreeSHAP Feature Attribution Rankings for Uncompressed vs. Surgically Compressed VQC", "46"],
    ["6.7", "Dual-Surrogate Feature Attribution Comparison Scatter and Concordance", "47"],
    ["6.8", "Summary Beeswarm Plot of Clinical Covariate Impact on Model Log-Odds", "47"],
    ["6.9", "Clinical Risk Probability Calibration Curves and Reliability Diagrams", "48"],
    ["6.10", "Physical NISQ Depolarizing Noise Resilience Curves across Error Probabilities", "50"],
    ["6.11", "Cross-Dataset Diagnostic Performance Benchmark across 4 Distinct Benchmark Datasets", "51"],
    ["6.12", "Cross-Dataset Depolarizing Noise Degradation Trajectories", "51"],
    ["6.13", "Multi-Component Pipeline Ablation Study Metric Comparison", "53"],
    ["6.14", "Final Benchmark Multi-Model Diagnostic Accuracy and Clinical Sensitivity Bar Chart", "54"]
]

# Exact calibrated List of Tables (17 actual tables)
CALIBRATED_LOT = [
    ["2.1", "Comparative Study of Existing Works in Clinical Machine Learning and Quantum Computing", "13"],
    ["3.1", "Hardware Specifications of Experimental Workstation", "17"],
    ["3.2", "Software Environment and Framework Specifications", "18"],
    ["3.3", "Clinical Cohort Covariates and Physiological Statistics (Pima Diabetes Database)", "20"],
    ["3.4", "Summary of Benchmark Datasets Utilized in Cross-Domain Validation", "21"],
    ["6.1", "Comprehensive Diagnostic Benchmark across Classical Baselines and Baseline VQC", "40"],
    ["6.2", "Variational Quantum Circuit Architecture Grid Study (Depths 1–3, 4 vs 6 Qubits)", "41"],
    ["6.3", "Circuit Compression and Soft Surgery Empirical Benchmark on Pima Diabetes", "42"],
    ["6.4", "Layer Scoring Function Ablation Study (Mean Magnitude vs. Entanglement vs. Product)", "44"],
    ["6.5", "Dual-Surrogate Fidelity and Sensitivity Analysis across Progressive Surgery Strengths", "45"],
    ["6.6", "Clinical Probability Calibration Metrics Before and After Non-Parametric Isotonic Regression", "48"],
    ["6.7", "Physical NISQ Depolarizing Noise Resilience Study across Error Probabilities p in [0.0, 0.02]", "49"],
    ["6.8", "Multi-Dataset Diagnostic Performance and Resource Footprint Benchmark", "50"],
    ["6.9", "10-Seed Statistical Significance Summary Reporting Mean, Std, and 95% Confidence Intervals", "52"],
    ["6.10", "Paired Statistical Hypothesis Testing Results (Mild Soft Surgery vs. Baseline VQC, N=10)", "52"],
    ["6.11", "Systematic Pipeline Component Ablation Study", "53"],
    ["6.12", "Comparison with State-of-the-Art Quantum and Classical Clinical Pruning Literature", "54"]
]

def build_project_document(output_path):
    print(f"Building '{output_path}' with exact calibrated page numbers...")
    doc = docx.Document()
    
    # SECTION 1: FRONT MATTER
    s1 = doc.sections[0]
    s1.page_width = Inches(8.27)
    s1.page_height = Inches(11.69)
    s1.left_margin = Inches(1.25)
    s1.right_margin = Inches(0.80)
    s1.top_margin = Inches(1.00)
    s1.bottom_margin = Inches(0.90)
    add_roman_footer(s1)

    build_primary_pages(doc, toc_rows=CALIBRATED_TOC, lof_rows=CALIBRATED_LOF, lot_rows=CALIBRATED_LOT)

    # SECTION 2: MAIN CHAPTERS & REFERENCES (Restarts at Decimal Page 1)
    s2 = doc.add_section(docx.enum.section.WD_SECTION.NEW_PAGE)
    s2.page_width = Inches(8.27)
    s2.page_height = Inches(11.69)
    s2.left_margin = Inches(1.25)
    s2.right_margin = Inches(0.80)
    s2.top_margin = Inches(1.00)
    s2.bottom_margin = Inches(0.90)
    add_arabic_footer(s2)

    build_chapter_1(doc)
    build_chapter_2(doc)
    build_chapter_3(doc)
    build_chapter_4(doc)
    build_chapter_5(doc)
    build_chapter_6(doc)
    build_chapter_7(doc)
    build_references(doc)

    doc.save(output_path)
    print(f"Successfully generated: {output_path}")

if __name__ == "__main__":
    primary = "Project_Report.docx"
    secondary = "Project_Thesis_Report.docx"
    build_project_document(primary)
    build_project_document(secondary)
    print("\nAll project documents successfully generated, calibrated, and aligned.")
