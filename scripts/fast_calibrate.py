"""
Fast, robust two-pass calibration engine using Microsoft Word COM.
Uses O(N) sequential iteration to rapidly extract exact printed page numbers
for all chapters, sections, figures, and tables, and injects them into TOC, LOF, LOT.
"""

import os
import sys
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
import win32com.client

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
    """Roman lower page numbers (i, ii, iii...) with Title page unnumbered."""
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
    """Arabic decimal page numbers (Page 1, Page 2...) restarting at 1."""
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

def build_full_doc(filepath, toc_rows=None, lof_rows=None, lot_rows=None):
    doc = docx.Document()
    
    # Section 1: Front Matter
    s1 = doc.sections[0]
    s1.page_width = Inches(8.27)
    s1.page_height = Inches(11.69)
    s1.left_margin = Inches(1.25)
    s1.right_margin = Inches(0.80)
    s1.top_margin = Inches(1.00)
    s1.bottom_margin = Inches(0.90)
    add_roman_footer(s1)

    build_primary_pages(doc, toc_rows=toc_rows, lof_rows=lof_rows, lot_rows=lot_rows)

    # Section 2: Main Body Chapters (Restart at Page 1)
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

    doc.save(filepath)
    return filepath

def int_to_roman(n):
    """Convert integer to lowercase roman numeral."""
    val = [1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1]
    syb = ["m", "cm", "d", "cd", "c", "xc", "l", "xl", "x", "ix", "v", "iv", "i"]
    roman_num = ''
    i = 0
    while n > 0:
        for _ in range(n // val[i]):
            roman_num += syb[i]
            n -= val[i]
        i += 1
    return roman_num

def extract_exact_pages(filepath):
    abs_path = os.path.abspath(filepath)
    word = win32com.client.Dispatch("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    wdoc = word.Documents.Open(abs_path)
    wdoc.Repaginate()

    total_pages = wdoc.ComputeStatistics(2)
    print(f"Word repaginated: {total_pages} total pages across {wdoc.Sections.Count} sections.")
    sys.stdout.flush()

    heading_pages = {}
    figure_pages = {}
    table_pages = {}

    for p in wdoc.Paragraphs:
        t = p.Range.Text.strip()
        if not t:
            continue
        
        sec = p.Range.Information(2) # wdActiveEndSectionNumber
        info1 = p.Range.Information(1) # wdActiveEndAdjustedPageNumber
        
        # Section 1: Front Matter uses Roman numerals
        if sec == 1:
            page_str = int_to_roman(int(info1))
            if t == "CERTIFICATE" and "CERTIFICATE" not in heading_pages:
                heading_pages["CERTIFICATE"] = page_str
            elif t == "STUDENT DECLARATION" and "STUDENT DECLARATION" not in heading_pages:
                heading_pages["STUDENT DECLARATION"] = page_str
            elif t == "ACKNOWLEDGEMENTS" and "ACKNOWLEDGEMENTS" not in heading_pages:
                heading_pages["ACKNOWLEDGEMENTS"] = page_str
            elif t == "ABSTRACT" and "ABSTRACT" not in heading_pages:
                heading_pages["ABSTRACT"] = page_str
            elif t == "TABLE OF CONTENTS" and "TABLE OF CONTENTS" not in heading_pages:
                heading_pages["TABLE OF CONTENTS"] = page_str
            elif t == "LIST OF FIGURES" and "LIST OF FIGURES" not in heading_pages:
                heading_pages["LIST OF FIGURES"] = page_str
            elif t == "LIST OF TABLES" and "LIST OF TABLES" not in heading_pages:
                heading_pages["LIST OF TABLES"] = page_str
            elif t == "LIST OF ABBREVIATIONS" and "LIST OF ABBREVIATIONS" not in heading_pages:
                heading_pages["LIST OF ABBREVIATIONS"] = page_str

        # Section 2: Main chapters use decimal strings
        else:
            page_str = str(int(info1))
            if t.startswith("CHAPTER 1") and "CHAPTER 1" not in heading_pages:
                heading_pages["CHAPTER 1"] = page_str
            elif t.startswith("CHAPTER 2") and "CHAPTER 2" not in heading_pages:
                heading_pages["CHAPTER 2"] = page_str
            elif t.startswith("CHAPTER 3") and "CHAPTER 3" not in heading_pages:
                heading_pages["CHAPTER 3"] = page_str
            elif t.startswith("CHAPTER 4") and "CHAPTER 4" not in heading_pages:
                heading_pages["CHAPTER 4"] = page_str
            elif t.startswith("CHAPTER 5") and "CHAPTER 5" not in heading_pages:
                heading_pages["CHAPTER 5"] = page_str
            elif t.startswith("CHAPTER 6") and "CHAPTER 6" not in heading_pages:
                heading_pages["CHAPTER 6"] = page_str
            elif t.startswith("CHAPTER 7") and "CHAPTER 7" not in heading_pages:
                heading_pages["CHAPTER 7"] = page_str
            elif t.startswith("REFERENCES") and "REFERENCES" not in heading_pages:
                heading_pages["REFERENCES"] = page_str
            elif len(t) > 3 and t[:2].isdigit() and t[2] == '.' and t[3].isdigit():
                # Section prefix like '1.1', '2.2.1', '4.3'
                key = t.split()[0]
                if key not in heading_pages:
                    heading_pages[key] = page_str
            elif t.startswith("Fig. ") and ":" in t:
                f_num = t.split(":")[0].replace("Fig. ", "").strip()
                if f_num not in figure_pages:
                    figure_pages[f_num] = page_str
            elif t.startswith("Table ") and ":" in t:
                t_num = t.split(":")[0].replace("Table ", "").strip()
                if t_num not in table_pages:
                    table_pages[t_num] = page_str

    wdoc.Close(False)
    word.Quit()
    return heading_pages, figure_pages, table_pages

def run_calibration():
    primary_out = "Project_Report.docx"
    secondary_out = "Project_Thesis_Report.docx"

    print("--- PASS 1: Building initial uncalibrated document ---")
    sys.stdout.flush()
    build_full_doc(primary_out)

    print("--- EXTRACTING: Measuring layout and page numbers in Word COM ---")
    sys.stdout.flush()
    heading_pages, figure_pages, table_pages = extract_exact_pages(primary_out)

    print("\n--- FRONT MATTER EXTRACTED PAGES ---")
    for k in ["CERTIFICATE", "STUDENT DECLARATION", "ACKNOWLEDGEMENTS", "ABSTRACT", "LIST OF FIGURES", "LIST OF TABLES", "LIST OF ABBREVIATIONS"]:
        print(f"  {k}: {heading_pages.get(k, '?')}")

    print("\n--- CHAPTER EXTRACTED PAGES ---")
    for c in ["CHAPTER 1", "CHAPTER 2", "CHAPTER 3", "CHAPTER 4", "CHAPTER 5", "CHAPTER 6", "CHAPTER 7", "REFERENCES"]:
        print(f"  {c}: {heading_pages.get(c, '?')}")

    # Build calibrated TOC rows
    calibrated_toc = [
        ["", "CERTIFICATE", heading_pages.get("CERTIFICATE", "ii")],
        ["", "STUDENT DECLARATION", heading_pages.get("STUDENT DECLARATION", "iii")],
        ["", "ACKNOWLEDGEMENTS", heading_pages.get("ACKNOWLEDGEMENTS", "iv")],
        ["", "ABSTRACT", heading_pages.get("ABSTRACT", "v")],
        ["", "LIST OF FIGURES", heading_pages.get("LIST OF FIGURES", "vii")],
        ["", "LIST OF TABLES", heading_pages.get("LIST OF TABLES", "viii")],
        ["", "LIST OF ABBREVIATIONS", heading_pages.get("LIST OF ABBREVIATIONS", "ix")],
        ["1", "INTRODUCTION", heading_pages.get("CHAPTER 1", "1")],
        ["", "1.1 Background", heading_pages.get("1.1", "1")],
        ["", "1.2 Problem Statement", heading_pages.get("1.2", "4")],
        ["", "1.3 Motivation", heading_pages.get("1.3", "6")],
        ["", "1.4 Aim and Objectives", heading_pages.get("1.4", "8")],
        ["", "1.5 Scope of the Project", heading_pages.get("1.5", "9")],
        ["", "1.6 Research Contributions", heading_pages.get("1.6", "10")],
        ["", "1.7 Report Organization", heading_pages.get("1.7", "12")],
        ["2", "LITERATURE SURVEY", heading_pages.get("CHAPTER 2", "14")],
        ["", "2.1 Introduction to Literature", heading_pages.get("2.1", "14")],
        ["", "2.2 Related Works", heading_pages.get("2.2", "16")],
        ["", "   2.2.1 Classical ML Approaches in Metabolic Disease Prediction", heading_pages.get("2.2.1", "16")],
        ["", "   2.2.2 Parameterized Quantum Circuits and VQCs in Healthcare", heading_pages.get("2.2.2", "18")],
        ["", "   2.2.3 Quantum Circuit Compression, Pruning, and Architecture Search", heading_pages.get("2.2.3", "20")],
        ["", "   2.2.4 Explainable AI (XAI) and Surrogate Explainability in Quantum Models", heading_pages.get("2.2.4", "22")],
        ["", "   2.2.5 Probability Calibration and Uncertainty Quantification in Healthcare", heading_pages.get("2.2.5", "24")],
        ["", "2.3 Comparative Study Table", heading_pages.get("2.3", "26")],
        ["", "2.4 Research Gap", heading_pages.get("2.4", "28")],
        ["", "2.5 Summary", heading_pages.get("2.5", "30")],
        ["3", "SYSTEM REQUIREMENTS", heading_pages.get("CHAPTER 3", "31")],
        ["", "3.1 Hardware Requirements", heading_pages.get("3.1", "31")],
        ["", "3.2 Software Requirements", heading_pages.get("3.2", "32")],
        ["", "3.3 Dataset / Data Collection", heading_pages.get("3.3", "34")],
        ["", "   3.3.1 Primary Cohort: Pima Indians Diabetes Database", heading_pages.get("3.3.1", "34")],
        ["", "   3.3.2 Biological Zero Artifacts and Clinical Implications", heading_pages.get("3.3.2", "36")],
        ["", "   3.3.3 Supplementary Benchmark Cohorts", heading_pages.get("3.3.3", "37")],
        ["", "3.4 Tools, Libraries, and Frameworks", heading_pages.get("3.4", "39")],
        ["", "3.5 System Environment Setup", heading_pages.get("3.5", "41")],
        ["4", "PROPOSED METHODOLOGY", heading_pages.get("CHAPTER 4", "43")],
        ["", "4.1 Overall Architecture", heading_pages.get("4.1", "43")],
        ["", "4.2 Workflow", heading_pages.get("4.2", "46")],
        ["", "4.3 Module Description", heading_pages.get("4.3", "49")],
        ["", "   4.3.1 Clinical Data Preprocessing and Leakage Prevention Module", heading_pages.get("4.3.1", "49")],
        ["", "   4.3.2 Quantum Angle Encoding and State Preparation Module", heading_pages.get("4.3.2", "51")],
        ["", "   4.3.3 Parameterized Variational Quantum Circuit (VQC) Module", heading_pages.get("4.3.3", "52")],
        ["", "   4.3.4 Layer-Wise Adaptive Circuit Surgery (LACS) Module", heading_pages.get("4.3.4", "54")],
        ["", "   4.3.5 Dual-Surrogate TreeSHAP Explainability Module", heading_pages.get("4.3.5", "56")],
        ["", "   4.3.6 Clinical Risk Calibration Module", heading_pages.get("4.3.6", "58")],
        ["", "4.4 Algorithms", heading_pages.get("4.4", "60")],
        ["", "   4.4.1 Algorithm 4.1: Composite Layer Scoring and Soft Circuit Surgery", heading_pages.get("4.4.1", "60")],
        ["", "   4.4.2 Algorithm 4.2: Dual-Surrogate Distillation and Explanation Drift Audit", heading_pages.get("4.4.2", "62")],
        ["", "   4.4.3 Algorithm 4.3: Zero-Leakage Isotonic Clinical Risk Calibration", heading_pages.get("4.4.3", "64")],
        ["", "4.5 Mathematical Formulation", heading_pages.get("4.5", "65")],
        ["", "   4.5.1 Quantum State Preparation and Pauli-Y Angle Encoding", heading_pages.get("4.5.1", "65")],
        ["", "   4.5.2 Unitary Evolution under Strongly Entangling Layers", heading_pages.get("4.5.2", "66")],
        ["", "   4.5.3 Expectation Value Measurement and Clinical Classification", heading_pages.get("4.5.3", "68")],
        ["", "   4.5.4 Layer Contribution Scoring (Magnitude × Entanglement Density)", heading_pages.get("4.5.4", "69")],
        ["", "   4.5.5 Mild Soft Surgery Operator and CNOT Ring Excision", heading_pages.get("4.5.5", "70")],
        ["", "   4.5.6 Dual-Surrogate Fidelity, Agreement, and Explanation Drift", heading_pages.get("4.5.6", "72")],
        ["", "   4.5.7 Isotonic Regression Optimization Problem and Brier Score", heading_pages.get("4.5.7", "74")],
        ["", "4.6 Assumptions and Constraints", heading_pages.get("4.6", "76")],
        ["5", "IMPLEMENTATION", heading_pages.get("CHAPTER 5", "78")],
        ["", "5.1 Implementation Overview", heading_pages.get("5.1", "78")],
        ["", "5.2 Data Preprocessing Implementation", heading_pages.get("5.2", "80")],
        ["", "5.3 Model Training and Parameter Settings", heading_pages.get("5.3", "82")],
        ["", "5.4 Module-wise Implementation Details", heading_pages.get("5.4", "85")],
        ["", "5.5 Pipeline & Workflow Execution", heading_pages.get("5.5", "88")],
        ["", "5.6 Output Screenshots / Sample Outputs", heading_pages.get("5.6", "91")],
        ["6", "RESULTS AND DISCUSSION", heading_pages.get("CHAPTER 6", "96")],
        ["", "6.1 Experimental Setup", heading_pages.get("6.1", "96")],
        ["", "6.2 Evaluation Metrics", heading_pages.get("6.2", "98")],
        ["", "6.3 Comprehensive Results", heading_pages.get("6.3", "101")],
        ["", "   6.3.1 Classical Baselines vs. Baseline VQC Performance", heading_pages.get("6.3.1", "101")],
        ["", "   6.3.2 Circuit Architectural Grid Analysis (Depths 1–3, 4 vs 6 Qubits)", heading_pages.get("6.3.2", "104")],
        ["", "   6.3.3 Circuit Compression and Soft Surgery Benchmarking", heading_pages.get("6.3.3", "107")],
        ["", "   6.3.4 Layer Scoring Function Ablation", heading_pages.get("6.3.4", "111")],
        ["", "   6.3.5 Dual-Surrogate Explainability and Explanation Drift Tracking", heading_pages.get("6.3.5", "114")],
        ["", "   6.3.6 Clinical Risk Calibration Analysis", heading_pages.get("6.3.6", "119")],
        ["", "   6.3.7 Physical NISQ Depolarizing Noise Resilience Analysis", heading_pages.get("6.3.7", "122")],
        ["", "   6.3.8 Multi-Dataset Validation Across Biomedical Benchmarks", heading_pages.get("6.3.8", "125")],
        ["", "   6.3.9 Multi-Seed Statistical Significance and Paired Hypothesis Testing", heading_pages.get("6.3.9", "129")],
        ["", "6.4 Comparison with Existing Methods", heading_pages.get("6.4", "133")],
        ["", "6.5 Discussion and Observations", heading_pages.get("6.5", "136")],
        ["7", "CONCLUSION AND FUTURE WORK", heading_pages.get("CHAPTER 7", "141")],
        ["", "7.1 Conclusion", heading_pages.get("7.1", "141")],
        ["", "7.2 Limitations", heading_pages.get("7.2", "143")],
        ["", "7.3 Future Scope and Enhancements", heading_pages.get("7.3", "145")],
        ["", "REFERENCES", heading_pages.get("REFERENCES", "148")]
    ]

    # Build calibrated LOF rows
    lof_list = [
        ("4.1", "Overall Architecture of the Proposed Hybrid Quantum-Classical Clinical Framework"),
        ("4.2", "Variational Quantum Circuit Topology with 4-Qubit Strongly Entangling Ansatz"),
        ("5.1", "Variational Quantum Classifier Loss Convergence Dynamics and Training Trajectory"),
        ("5.2", "Diagnostic Confusion Matrices Comparing Baseline VQC, Compressed VQC, and XGBoost"),
        ("5.3", "Receiver Operating Characteristic (ROC) Curves across All Evaluated Models"),
        ("5.4", "TreeSHAP Local Waterfall Explanations for Individual Patient Risk Decisions"),
        ("6.1", "Circuit Architectural Depth and Qubit Grid Trade-off Analysis"),
        ("6.2", "Parameter Compression vs. Diagnostic Metric Retention across Compression Techniques"),
        ("6.3", "Pareto Frontier of Active Parameter Count and Circuit Depth vs. Classification Accuracy"),
        ("6.4", "Classification Accuracy Retention as a Function of Active CNOT Entangling Gates"),
        ("6.5", "Dual-Surrogate Explanation Drift Score (Spearman rho and Kendall tau) vs. Surgery Strength"),
        ("6.6", "Global TreeSHAP Feature Attribution Rankings for Uncompressed vs. Surgically Compressed VQC"),
        ("6.7", "Dual-Surrogate Feature Attribution Comparison Scatter and Concordance"),
        ("6.8", "Summary Beeswarm Plot of Clinical Covariate Impact on Model Log-Odds"),
        ("6.9", "Clinical Risk Probability Calibration Curves and Reliability Diagrams"),
        ("6.10", "Physical NISQ Depolarizing Noise Resilience Curves across Error Probabilities"),
        ("6.11", "Cross-Dataset Diagnostic Performance Benchmark across 4 Distinct Benchmark Datasets"),
        ("6.12", "Cross-Dataset Depolarizing Noise Degradation Trajectories"),
        ("6.13", "Multi-Component Pipeline Ablation Study Metric Comparison"),
        ("6.14", "Final Benchmark Multi-Model Diagnostic Accuracy and Clinical Sensitivity Bar Chart")
    ]
    calibrated_lof = []
    for f_num, title in lof_list:
        pg = figure_pages.get(f_num, heading_pages.get("CHAPTER 5", "50"))
        calibrated_lof.append([f_num, title, pg])

    # Build calibrated LOT rows
    lot_list = [
        ("2.1", "Comparative Study of Existing Works in Clinical Machine Learning and Quantum Computing"),
        ("3.1", "Hardware Specifications of Experimental Workstation"),
        ("3.2", "Software Environment and Framework Specifications"),
        ("3.3", "Clinical Cohort Covariates and Physiological Statistics (Pima Diabetes Database)"),
        ("3.4", "Summary of Benchmark Datasets Utilized in Cross-Domain Validation"),
        ("6.1", "Comprehensive Diagnostic Benchmark across Classical Baselines and Baseline VQC"),
        ("6.2", "Variational Quantum Circuit Architecture Grid Study (Depths 1–3, 4 vs 6 Qubits)"),
        ("6.3", "Circuit Compression and Soft Surgery Empirical Benchmark on Pima Diabetes"),
        ("6.4", "Layer Scoring Function Ablation Study (Mean Magnitude vs. Entanglement vs. Product)"),
        ("6.5", "Dual-Surrogate Fidelity and Sensitivity Analysis across Progressive Surgery Strengths"),
        ("6.6", "Clinical Probability Calibration Metrics Before and After Non-Parametric Isotonic Regression"),
        ("6.7", "Physical NISQ Depolarizing Noise Resilience Study across Error Probabilities p in [0.0, 0.02]"),
        ("6.8", "Multi-Dataset Diagnostic Performance and Resource Footprint Benchmark"),
        ("6.9", "10-Seed Statistical Significance Summary Reporting Mean, Std, and 95% Confidence Intervals"),
        ("6.10", "Paired Statistical Hypothesis Testing Results (Mild Soft Surgery vs. Baseline VQC, N=10)"),
        ("6.11", "Systematic Pipeline Component Ablation Study"),
        ("6.12", "Comparison with State-of-the-Art Quantum and Classical Clinical Pruning Literature")
    ]
    calibrated_lot = []
    for t_num, title in lot_list:
        pg = table_pages.get(t_num, heading_pages.get("CHAPTER 6", "60"))
        calibrated_lot.append([t_num, title, pg])

    print("\n--- PASS 2: Building Final Calibrated Documents ---")
    sys.stdout.flush()
    build_full_doc(primary_out, toc_rows=calibrated_toc, lof_rows=calibrated_lof, lot_rows=calibrated_lot)
    build_full_doc(secondary_out, toc_rows=calibrated_toc, lof_rows=calibrated_lof, lot_rows=calibrated_lot)

    print(f"SUCCESS: Saved final calibrated '{primary_out}' and '{secondary_out}'!")
    sys.stdout.flush()

if __name__ == "__main__":
    run_calibration()
