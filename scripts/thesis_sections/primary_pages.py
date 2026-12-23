"""
Primary Pages Generation Module for JNTUACEP M.Tech Project Document.
Includes: Title Page, Certificate (with External Evaluation block), Student Declaration,
Acknowledgements, Abstract, Table of Contents, List of Figures, List of Tables, and List of Abbreviations.
Incorporate the exact institutional colors, typography, and official college logo from Primary Pages.docx.
"""

import os
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from build_full_thesis import (
    add_p, add_heading_1, add_heading_2, add_tbl, 
    set_cell_background, set_cell_margins, set_table_borders
)

# Institutional Color Palette matching Primary Pages.docx
COLOR_TITLE = RGBColor(0x31, 0x3D, 0x4F)      # Slate / Navy (#313D4F)
COLOR_RED = RGBColor(0xEF, 0x05, 0x05)        # Crimson Red (#EF0505)
COLOR_ROYAL_BLUE = RGBColor(0x00, 0x6F, 0xC0) # Royal Blue (#006FC0)
COLOR_GREEN = RGBColor(0x00, 0xAF, 0x50)      # Forest Green (#00AF50)
COLOR_NAVY = RGBColor(0x00, 0x1F, 0x5F)       # Dark Navy (#001F5F)
COLOR_PINK = RGBColor(0xFF, 0x00, 0x66)       # Vibrant Magenta/Pink (#FF0066)
COLOR_CYAN = RGBColor(0x00, 0xAF, 0xEF)       # Sky Cyan (#00AFEF)
COLOR_BURGUNDY = RGBColor(0xC0, 0x00, 0x00)   # Deep Burgundy (#C00000)
COLOR_DARK_GREEN = RGBColor(0x00, 0x66, 0x00) # Dark Green (#006600)
COLOR_PURPLE = RGBColor(0x6F, 0x2F, 0x9F)     # Royal Purple (#6F2F9F)

COLLEGE_LOGO_PATH = "figures/college_logo.jpeg"

def add_centered_logo(doc, width_in=1.2, space_before=6, space_after=6):
    """Embed centered official college emblem."""
    if os.path.exists(COLLEGE_LOGO_PATH):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.space_after = Pt(space_after)
        run = p.add_run()
        run.add_picture(COLLEGE_LOGO_PATH, width=Inches(width_in))
    elif os.path.exists("results/figures/college_logo.jpeg"):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.space_after = Pt(space_after)
        run = p.add_run()
        run.add_picture("results/figures/college_logo.jpeg", width=Inches(width_in))

def build_primary_pages(doc, toc_rows=None, lof_rows=None, lot_rows=None):
    # -------------------------------------------------------------
    # 1. TITLE / COVER PAGE
    # -------------------------------------------------------------
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(18)
    p_title.paragraph_format.space_after = Pt(12)
    p_title.paragraph_format.line_spacing = 1.25
    r = p_title.add_run("RESOURCE-AWARE HYBRID QUANTUM-CLASSICAL VARIATIONAL CLASSIFIER WITH LAYER-WISE ADAPTIVE CIRCUIT SURGERY, DUAL-SURROGATE EXPLAINABILITY, AND CLINICAL RISK CALIBRATION FOR DISEASE RISK STRATIFICATION")
    r.font.name = "Times New Roman"
    r.font.size = Pt(15.5)
    r.bold = True
    r.font.color.rgb = COLOR_TITLE

    p_doc = doc.add_paragraph()
    p_doc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_doc.paragraph_format.space_before = Pt(6)
    p_doc.paragraph_format.space_after = Pt(4)
    r = p_doc.add_run("A Project Report")
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)
    r.bold = True

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_before = Pt(4)
    p_sub.paragraph_format.space_after = Pt(4)
    r = p_sub.add_run("Submitted in partial fulfillment of the Requirements for the award of the Degree of")
    r.font.name = "Times New Roman"
    r.font.size = Pt(12.5)
    r.bold = True
    r.font.color.rgb = COLOR_RED

    p_deg = doc.add_paragraph()
    p_deg.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_deg.paragraph_format.space_before = Pt(4)
    p_deg.paragraph_format.space_after = Pt(2)
    r = p_deg.add_run("MASTER OF TECHNOLOGY")
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)
    r.bold = True
    r.font.color.rgb = COLOR_ROYAL_BLUE

    p_in = doc.add_paragraph()
    p_in.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_in.paragraph_format.space_before = Pt(1)
    p_in.paragraph_format.space_after = Pt(1)
    r = p_in.add_run("In")
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.bold = True

    p_dept = doc.add_paragraph()
    p_dept.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_dept.paragraph_format.space_before = Pt(1)
    p_dept.paragraph_format.space_after = Pt(10)
    r = p_dept.add_run("COMPUTER SCIENCE AND ENGINEERING")
    r.font.name = "Times New Roman"
    r.font.size = Pt(13)
    r.bold = True
    r.font.color.rgb = COLOR_GREEN

    p_by = doc.add_paragraph()
    p_by.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_by.paragraph_format.space_before = Pt(4)
    p_by.paragraph_format.space_after = Pt(2)
    r = p_by.add_run("By")
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.bold = True

    p_stud = doc.add_paragraph()
    p_stud.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_stud.paragraph_format.space_before = Pt(2)
    p_stud.paragraph_format.space_after = Pt(8)
    p_stud.paragraph_format.line_spacing = 1.15
    r1 = p_stud.add_run("KATRAVATH SRINU NAIK\n")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(14)
    r1.bold = True
    r1.font.color.rgb = COLOR_NAVY

    r2 = p_stud.add_run("(25191D5802)")
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(13.5)
    r2.bold = True
    r2.font.color.rgb = COLOR_PINK

    p_gui = doc.add_paragraph()
    p_gui.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_gui.paragraph_format.space_before = Pt(4)
    p_gui.paragraph_format.space_after = Pt(2)
    r = p_gui.add_run("Under the esteemed guidance of")
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.italic = True

    p_prof = doc.add_paragraph()
    p_prof.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_prof.paragraph_format.space_before = Pt(2)
    p_prof.paragraph_format.space_after = Pt(8)
    p_prof.paragraph_format.line_spacing = 1.15
    r = p_prof.add_run("Dr. G. Murali M.E., Ph.D.\n")
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)
    r.bold = True
    r.font.color.rgb = COLOR_CYAN

    r_desig = p_prof.add_run("Associate Professor")
    r_desig.font.name = "Times New Roman"
    r_desig.font.size = Pt(12)
    r_desig.bold = True

    # Embed College Emblem on Cover Page
    add_centered_logo(doc, width_in=1.15, space_before=4, space_after=6)

    p_inst = doc.add_paragraph()
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_inst.paragraph_format.space_before = Pt(4)
    p_inst.paragraph_format.space_after = Pt(2)
    p_inst.paragraph_format.line_spacing = 1.15
    r = p_inst.add_run("DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING\nJAWAHARLAL NEHRU TECHNOLOGICAL UNIVERSITY ANANTAPUR\nCOLLEGE OF ENGINEERING (AUTONOMOUS)\nPULIVENDULA - 516 390\n2024 – 2026")
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5)
    r.bold = True
    r.font.color.rgb = COLOR_NAVY

    doc.add_page_break()

    # -------------------------------------------------------------
    # 2. CERTIFICATE PAGE (FOR EXTERNAL EVALUATION)
    # -------------------------------------------------------------
    p_chead = doc.add_paragraph()
    p_chead.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_chead.paragraph_format.space_before = Pt(2)
    p_chead.paragraph_format.space_after = Pt(2)
    p_chead.paragraph_format.line_spacing = 1.15
    r = p_chead.add_run("JAWAHARLAL NEHRU TECHNOLOGICAL UNIVERSITY ANANTAPUR\nCOLLEGE OF ENGINEERING (AUTONOMOUS)\nPULIVENDULA - 516 390")
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.bold = True
    r.font.color.rgb = COLOR_BURGUNDY

    p_cdept = doc.add_paragraph()
    p_cdept.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cdept.paragraph_format.space_before = Pt(1)
    p_cdept.paragraph_format.space_after = Pt(2)
    r = p_cdept.add_run("DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING")
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.bold = True
    r.font.color.rgb = COLOR_ROYAL_BLUE

    # Add College Logo on Certificate
    add_centered_logo(doc, width_in=0.95, space_before=2, space_after=4)

    p_cert_title = doc.add_paragraph()
    p_cert_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cert_title.paragraph_format.space_before = Pt(4)
    p_cert_title.paragraph_format.space_after = Pt(8)
    r = p_cert_title.add_run("CERTIFICATE")
    r.font.name = "Times New Roman"
    r.font.size = Pt(15)
    r.bold = True
    r.underline = True

    add_p(doc, 
        "This is to certify that the project report entitled \"RESOURCE-AWARE HYBRID QUANTUM-CLASSICAL VARIATIONAL CLASSIFIER WITH LAYER-WISE ADAPTIVE CIRCUIT SURGERY, DUAL-SURROGATE EXPLAINABILITY, AND CLINICAL RISK CALIBRATION FOR DISEASE RISK STRATIFICATION\" being submitted by KATRAVATH SRINU NAIK (25191D5802) in partial fulfillment of the requirement for the award of the Degree of Master of Technology in Computer Science and Engineering to the Jawaharlal Nehru Technological University Anantapur, College of Engineering (Autonomous) Pulivendula, is a record of bonafide project work carried out by him under my guidance and supervision.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=2, space_after=6, line_spacing=1.3
    )

    add_p(doc,
        "The results embodied in this project report have not been submitted to any other University or Institute for the award of any degree or diploma, and this work is approved for external evaluation.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=2, space_after=12, line_spacing=1.3
    )

    # Signatures table
    sig_table = doc.add_table(rows=1, cols=2)
    sig_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    sig_table.rows[0].cells[0].width = Inches(3.2)
    sig_table.rows[0].cells[1].width = Inches(3.2)
    set_table_borders(sig_table, color="FFFFFF", sz="0", val="none")

    p_sig1 = sig_table.rows[0].cells[0].paragraphs[0]
    p_sig1.paragraph_format.line_spacing = 1.15
    r = p_sig1.add_run("Signature of the Supervisor\n\n\n")
    r.font.name = "Times New Roman"
    r.font.size = Pt(11)
    r.bold = True
    r2 = p_sig1.add_run("Dr. G. Murali M.E., Ph.D.\nAssociate Professor\nDepartment of CSE\nJNTUACE, Pulivendula - 516 390")
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(10.5)

    p_sig2 = sig_table.rows[0].cells[1].paragraphs[0]
    p_sig2.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_sig2.paragraph_format.line_spacing = 1.15
    r = p_sig2.add_run("Signature of the Head of the Department\n\n\n")
    r.font.name = "Times New Roman"
    r.font.size = Pt(11)
    r.bold = True
    r2 = p_sig2.add_run("Dr. S. Jessica Saritha M.E., Ph.D.\nAssociate Professor & Head\nDepartment of CSE\nJNTUACE, Pulivendula - 516 390")
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(10.5)

    # External Examiner evaluation block
    p_ext = doc.add_paragraph()
    p_ext.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_ext.paragraph_format.space_before = Pt(14)
    p_ext.paragraph_format.space_after = Pt(2)
    r = p_ext.add_run("EXTERNAL EXAMINER\n\n\n___________________________________\nSignature of the External Examiner")
    r.font.name = "Times New Roman"
    r.font.size = Pt(11)
    r.bold = True

    doc.add_page_break()

    # -------------------------------------------------------------
    # 3. STUDENT DECLARATION PAGE
    # -------------------------------------------------------------
    p_dhead = doc.add_paragraph()
    p_dhead.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_dhead.paragraph_format.space_before = Pt(2)
    p_dhead.paragraph_format.space_after = Pt(2)
    p_dhead.paragraph_format.line_spacing = 1.15
    r = p_dhead.add_run("JAWAHARLAL NEHRU TECHNOLOGICAL UNIVERSITY ANANTAPUR\nCOLLEGE OF ENGINEERING (AUTONOMOUS)\nPULIVENDULA - 516 390")
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.bold = True
    r.font.color.rgb = COLOR_DARK_GREEN

    p_ddept = doc.add_paragraph()
    p_ddept.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_ddept.paragraph_format.space_before = Pt(1)
    p_ddept.paragraph_format.space_after = Pt(2)
    r = p_ddept.add_run("DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING")
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.bold = True
    r.font.color.rgb = COLOR_PINK

    # Add College Logo on Declaration
    add_centered_logo(doc, width_in=0.95, space_before=2, space_after=4)

    p_dec_title = doc.add_paragraph()
    p_dec_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_dec_title.paragraph_format.space_before = Pt(4)
    p_dec_title.paragraph_format.space_after = Pt(8)
    r = p_dec_title.add_run("STUDENT DECLARATION")
    r.font.name = "Times New Roman"
    r.font.size = Pt(15)
    r.bold = True
    r.underline = True
    r.font.color.rgb = COLOR_PURPLE

    add_p(doc,
        "I hereby declare that this submission is my own project work and that to the best of my knowledge and belief, it contains no material previously published or material which has been accepted for the award of any degree or diploma of any University or institute of higher learning.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=2, space_after=6, line_spacing=1.3
    )

    add_p(doc,
        "The project entitled \"RESOURCE-AWARE HYBRID QUANTUM-CLASSICAL VARIATIONAL CLASSIFIER WITH LAYER-WISE ADAPTIVE CIRCUIT SURGERY, DUAL-SURROGATE EXPLAINABILITY, AND CLINICAL RISK CALIBRATION FOR DISEASE RISK STRATIFICATION\" is an authentic record of bonafide research work carried out by me under the esteemed guidance and supervision of Dr. G. Murali M.E., Ph.D., Associate Professor, Department of Computer Science and Engineering, JNTUA College of Engineering Pulivendula.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=2, space_after=24, line_spacing=1.3
    )

    p_dstud = doc.add_paragraph()
    p_dstud.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_dstud.paragraph_format.line_spacing = 1.15
    r = p_dstud.add_run("KATRAVATH SRINU NAIK\n(25191D5802)\nDepartment of CSE\nJNTUACE, Pulivendula - 516 390")
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5)
    r.bold = True

    doc.add_page_break()

    # -------------------------------------------------------------
    # 4. ACKNOWLEDGEMENTS
    # -------------------------------------------------------------
    p_ack_title = doc.add_paragraph()
    p_ack_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_ack_title.paragraph_format.space_before = Pt(4)
    p_ack_title.paragraph_format.space_after = Pt(8)
    r = p_ack_title.add_run("ACKNOWLEDGEMENTS")
    r.font.name = "Times New Roman"
    r.font.size = Pt(16)
    r.bold = True
    r.underline = True

    add_p(doc,
        "I have taken efforts in this project work. However, it would not have been possible without the kind support, guidance, and encouragement of many individuals and organizations. I would like to extend my sincere thanks to all of them.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=2, space_after=5, line_spacing=1.3
    )

    add_p(doc,
        "I wish to thank Prof. H. Sudarsana Rao Garu, Honorable Vice Chancellor i/c, Jawaharlal Nehru Technological University Anantapur, for his kind co-operation, academic leadership, and encouragement by providing excellent facilities in the development of the institution and the individual.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=2, space_after=5, line_spacing=1.3
    )

    add_p(doc,
        "I would like to express special gratitude to Dr. D. Vishnu Vardhan Garu, Principal, JNTUA College of Engineering Pulivendula, for his continuous encouragement and administrative backing.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=2, space_after=5, line_spacing=1.3
    )

    add_p(doc,
        "It is my pleasure to say thanks to Prof. K. Sesha Maheswaramma Garu, Vice Principal, JNTUA College of Engineering Pulivendula, for providing constructive advice and support throughout this program.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=2, space_after=5, line_spacing=1.3
    )

    add_p(doc,
        "I would like to express my heartfelt gratitude to Dr. S. Jessica Saritha Garu, Head of the Department, Department of Computer Science and Engineering, JNTUACE Pulivendula, for providing advanced computational facilities, encouragement, and for facilitating external evaluation.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=2, space_after=5, line_spacing=1.3
    )

    add_p(doc,
        "I express my deep sense of gratitude and respect to Dr. G. Murali Garu, Associate Professor, Department of Computer Science and Engineering, JNTUACE Pulivendula, for his inspiring guidance, constant support, and visionary mentorship throughout the execution of this project work.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=2, space_after=5, line_spacing=1.3
    )

    add_p(doc,
        "I also thank my entire faculty, technicians of the Department of Computer Science, my family members, and friends for their continuous moral support and help in bringing this project report to fruition.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=2, space_after=16, line_spacing=1.3
    )

    p_astud = doc.add_paragraph()
    p_astud.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_astud.paragraph_format.line_spacing = 1.15
    r = p_astud.add_run("With gratitude,\n\nKATRAVATH SRINU NAIK\n(25191D5802)")
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5)
    r.bold = True

    doc.add_page_break()

    # -------------------------------------------------------------
    # 5. ABSTRACT
    # -------------------------------------------------------------
    p_abs_title = doc.add_paragraph()
    p_abs_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_abs_title.paragraph_format.space_before = Pt(4)
    p_abs_title.paragraph_format.space_after = Pt(8)
    r = p_abs_title.add_run("ABSTRACT")
    r.font.name = "Times New Roman"
    r.font.size = Pt(16)
    r.bold = True
    r.underline = True

    add_p(doc,
        "Type 2 diabetes mellitus is an escalating global metabolic health crisis characterized by chronic hyperglycemia, peripheral insulin resistance, and progressive beta-cell dysfunction. Early and accurate clinical risk stratification is essential to prevent severe microvascular and macrovascular sequelae, including diabetic retinopathy, nephropathy, and cardiovascular disease. Variational Quantum Classifiers (VQCs) represent a promising computational paradigm capable of projecting clinical covariates into high-dimensional Hilbert spaces to capture complex non-linear physiological interactions. However, deploying parameterized quantum circuits in real-world clinical screening workflows is hindered by three fundamental physical and algorithmic bottlenecks: (i) elevated two-qubit Controlled-NOT (CNOT) gate error rates (10⁻² to 10⁻³) and rapid decoherence on physical Noisy Intermediate-Scale Quantum (NISQ) processors; (ii) severe clinical sensitivity (recall) collapse induced by conventional unstructured circuit pruning; and (iii) the computational intractability of calculating quantum Shapley feature attributions alongside uncalibrated risk probabilities derived from raw quantum expectation values.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=2, space_after=6, line_spacing=1.3
    )

    add_p(doc,
        "To resolve these interconnected bottlenecks, this project report presents an integrated, resource-aware hybrid quantum-classical classification framework evaluated on the benchmark Pima Indians Diabetes Database (N=768) and cross-validated across multiple biomedical benchmarks. We propose Soft Layer-Wise Adaptive Circuit Surgery (LACS), an analytical compression methodology that ranks variational layers via a composite vitality metric combining parameter magnitude and entanglement density (Score_l = mean(|W_l|) × Entanglement_l). Rather than excising entire variational layers—which destroys feature representations—Mild Soft Surgery removes 50% of the CNOT entangling gates in the weakest variational layer while preserving all 24 single-qubit rotational parameters. This topological surgery reduces total CNOT gate overhead by 25% (from 8 to 6 active CNOTs) while maintaining 100.0% accuracy retention (0.6558) and 100.0% clinical recall retention (0.6852), completely averting the catastrophic diagnostic sensitivity collapse observed in prior pruning heuristics.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=2, space_after=6, line_spacing=1.3
    )

    add_p(doc,
        "To provide rigorous, audit-grade clinical interpretability without exponential quantum gradient overhead, we formulate a Dual-Surrogate TreeSHAP framework. Dual gradient-boosted trees replicate uncompressed baseline and compressed quantum models with high fidelity (R² >= 0.84, classification agreement = 100.0%). We establish the Explanation Drift Score, demonstrating that surgical CNOT de-entanglement incurs zero clinical feature attribution rank distortion (Spearman rho = 1.0000, Kendall tau = 1.0000). Furthermore, non-parametric Isotonic Risk Calibration fitted strictly on an internal validation partition reduces the test Brier score from 0.2234 to 0.2120, transforming raw expectation values into reliable, mathematically bounded clinical probabilities. Physical depolarizing noise simulations demonstrate that the 25% CNOT-reduced circuit exhibits enhanced noise resilience on noisy backends. In a multi-seed statistical evaluation (N=10), paired hypothesis testing confirms no statistically significant performance degradation (p >= 0.05). This project establishes a comprehensive, mathematically grounded, and hardware-conscious framework for executing interpretable, calibrated, and compressed quantum classifiers on near-term quantum infrastructure.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=2, space_after=8, line_spacing=1.3
    )

    add_p(doc,
        "Quantum Machine Learning (QML), Variational Quantum Classifier (VQC), Parameterized Quantum Circuits (PQC), Circuit Surgery, Two-Qubit Entangling Gates, Dual-Surrogate Explainability, TreeSHAP, Clinical Risk Calibration, Brier Score, NISQ Computing.",
        bold_prefix="Keywords: ", align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=4, space_after=12, line_spacing=1.2, font_size=10.5
    )

    doc.add_page_break()

    # -------------------------------------------------------------
    # 6. TABLE OF CONTENTS
    # -------------------------------------------------------------
    p_toc_title = doc.add_paragraph()
    p_toc_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_toc_title.paragraph_format.space_before = Pt(12)
    p_toc_title.paragraph_format.space_after = Pt(18)
    r = p_toc_title.add_run("TABLE OF CONTENTS")
    r.font.name = "Times New Roman"
    r.font.size = Pt(18)
    r.bold = True
    r.underline = True

    default_toc_rows = [
        ["", "CERTIFICATE", "ii"],
        ["", "STUDENT DECLARATION", "iii"],
        ["", "ACKNOWLEDGEMENTS", "iv"],
        ["", "ABSTRACT", "v"],
        ["", "LIST OF FIGURES", "viii"],
        ["", "LIST OF TABLES", "x"],
        ["", "LIST OF ABBREVIATIONS", "xi"],
        ["1", "INTRODUCTION", "1"],
        ["", "1.1 Background", "1"],
        ["", "1.2 Problem Statement", "4"],
        ["", "1.3 Motivation", "6"],
        ["", "1.4 Aim and Objectives", "8"],
        ["", "1.5 Scope of the Project", "9"],
        ["", "1.6 Research Contributions", "10"],
        ["", "1.7 Report Organization", "12"],
        ["2", "LITERATURE SURVEY", "14"],
        ["", "2.1 Introduction to Literature", "14"],
        ["", "2.2 Related Works", "16"],
        ["", "   2.2.1 Classical ML Approaches in Metabolic Disease Prediction", "16"],
        ["", "   2.2.2 Parameterized Quantum Circuits and VQCs in Healthcare", "18"],
        ["", "   2.2.3 Quantum Circuit Compression, Pruning, and Architecture Search", "20"],
        ["", "   2.2.4 Explainable AI (XAI) and Surrogate Explainability in Quantum Models", "22"],
        ["", "   2.2.5 Probability Calibration and Uncertainty Quantification in Healthcare", "24"],
        ["", "2.3 Comparative Study Table", "26"],
        ["", "2.4 Research Gap", "28"],
        ["", "2.5 Summary", "30"],
        ["3", "SYSTEM REQUIREMENTS", "31"],
        ["", "3.1 Hardware Requirements", "31"],
        ["", "3.2 Software Requirements", "32"],
        ["", "3.3 Dataset / Data Collection", "34"],
        ["", "   3.3.1 Primary Cohort: Pima Indians Diabetes Database", "34"],
        ["", "   3.3.2 Biological Zero Artifacts and Clinical Implications", "36"],
        ["", "   3.3.3 Supplementary Benchmark Cohorts", "37"],
        ["", "3.4 Tools, Libraries, and Frameworks", "39"],
        ["", "3.5 System Environment Setup", "41"],
        ["4", "PROPOSED METHODOLOGY", "43"],
        ["", "4.1 Overall Architecture", "43"],
        ["", "4.2 Workflow", "46"],
        ["", "4.3 Module Description", "49"],
        ["", "   4.3.1 Clinical Data Preprocessing and Leakage Prevention Module", "49"],
        ["", "   4.3.2 Quantum Angle Encoding and State Preparation Module", "51"],
        ["", "   4.3.3 Parameterized Variational Quantum Circuit (VQC) Module", "52"],
        ["", "   4.3.4 Layer-Wise Adaptive Circuit Surgery (LACS) Module", "54"],
        ["", "   4.3.5 Dual-Surrogate TreeSHAP Explainability Module", "56"],
        ["", "   4.3.6 Clinical Risk Calibration Module", "58"],
        ["", "4.4 Algorithms", "60"],
        ["", "   4.4.1 Algorithm 4.1: Composite Layer Scoring and Soft Circuit Surgery", "60"],
        ["", "   4.4.2 Algorithm 4.2: Dual-Surrogate Distillation and Explanation Drift Audit", "62"],
        ["", "   4.4.3 Algorithm 4.3: Zero-Leakage Isotonic Clinical Risk Calibration", "64"],
        ["4.5 Mathematical Formulation", "65"],
        ["", "   4.5.1 Quantum State Preparation and Pauli-Y Angle Encoding", "65"],
        ["", "   4.5.2 Unitary Evolution under Strongly Entangling Layers", "66"],
        ["", "   4.5.3 Expectation Value Measurement and Clinical Classification", "68"],
        ["", "   4.5.4 Layer Contribution Scoring (Magnitude × Entanglement Density)", "69"],
        ["", "   4.5.5 Mild Soft Surgery Operator and CNOT Ring Excision", "70"],
        ["", "   4.5.6 Dual-Surrogate Fidelity, Agreement, and Explanation Drift", "72"],
        ["", "   4.5.7 Isotonic Regression Optimization Problem and Brier Score", "74"],
        ["", "4.6 Assumptions and Constraints", "76"],
        ["5", "IMPLEMENTATION", "78"],
        ["", "5.1 Implementation Overview", "78"],
        ["", "5.2 Data Preprocessing Implementation", "80"],
        ["", "5.3 Model Training and Parameter Settings", "82"],
        ["", "5.4 Module-wise Implementation Details", "85"],
        ["", "5.5 Pipeline & Workflow Execution", "88"],
        ["", "5.6 Output Screenshots / Sample Outputs", "91"],
        ["6", "RESULTS AND DISCUSSION", "96"],
        ["", "6.1 Experimental Setup", "96"],
        ["", "6.2 Evaluation Metrics", "98"],
        ["", "6.3 Comprehensive Results", "101"],
        ["", "   6.3.1 Classical Baselines vs. Baseline VQC Performance", "101"],
        ["", "   6.3.2 Circuit Architectural Grid Analysis (Depths 1–3, 4 vs 6 Qubits)", "104"],
        ["", "   6.3.3 Circuit Compression and Soft Surgery Benchmarking", "107"],
        ["", "   6.3.4 Layer Scoring Function Ablation", "111"],
        ["", "   6.3.5 Dual-Surrogate Explainability and Explanation Drift Tracking", "114"],
        ["", "   6.3.6 Clinical Risk Calibration Analysis", "119"],
        ["", "   6.3.7 Physical NISQ Depolarizing Noise Resilience Analysis", "122"],
        ["", "   6.3.8 Multi-Dataset Validation Across Biomedical Benchmarks", "125"],
        ["", "   6.3.9 Multi-Seed Statistical Significance and Paired Hypothesis Testing", "129"],
        ["", "6.4 Comparison with Existing Methods", "133"],
        ["", "6.5 Discussion and Observations", "136"],
        ["7", "CONCLUSION AND FUTURE WORK", "141"],
        ["", "7.1 Conclusion", "141"],
        ["", "7.2 Limitations", "143"],
        ["", "7.3 Future Scope and Enhancements", "145"],
        ["", "REFERENCES", "148"]
    ]

    active_toc = toc_rows if toc_rows is not None else default_toc_rows
    add_tbl(doc, ["CHAPTER", "TITLE", "PAGE NO."], active_toc, col_widths=[1.0, 4.4, 0.9])
    doc.add_page_break()

    # -------------------------------------------------------------
    # 7. LIST OF FIGURES
    # -------------------------------------------------------------
    p_lof_title = doc.add_paragraph()
    p_lof_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_lof_title.paragraph_format.space_before = Pt(12)
    p_lof_title.paragraph_format.space_after = Pt(18)
    r = p_lof_title.add_run("LIST OF FIGURES")
    r.font.name = "Times New Roman"
    r.font.size = Pt(18)
    r.bold = True
    r.underline = True

    default_lof_rows = [
        ["4.1", "Overall Architecture of the Proposed Hybrid Quantum-Classical Clinical Framework", "45"],
        ["4.2", "Variational Quantum Circuit Topology with 4-Qubit Strongly Entangling Ansatz", "53"],
        ["5.1", "Variational Quantum Classifier Loss Convergence Dynamics and Training Trajectory", "92"],
        ["5.2", "Diagnostic Confusion Matrices Comparing Baseline VQC, Compressed VQC, and XGBoost", "93"],
        ["5.3", "Receiver Operating Characteristic (ROC) Curves across All Evaluated Models", "94"],
        ["5.4", "TreeSHAP Local Waterfall Explanations for Individual High-Risk Patient Risk Decisions", "36"],
        ["5.5", "TreeSHAP Local Waterfall Explanations for Individual Low-Risk Patient Protective Factors", "36"],
        ["6.1", "Circuit Architectural Depth and Qubit Grid Trade-off Analysis", "40"],
        ["6.2", "Parameter Compression vs. Diagnostic Metric Retention across Compression Techniques", "109"],
        ["6.3", "Pareto Frontier of Active Parameter Count and Circuit Depth vs. Classification Accuracy", "110"],
        ["6.4", "Classification Accuracy Retention as a Function of Active CNOT Entangling Gates", "111"],
        ["6.5", "Dual-Surrogate Explanation Drift Score (Spearman rho and Kendall tau) vs. Surgery Strength", "116"],
        ["6.6", "Global TreeSHAP Feature Attribution Rankings for Uncompressed vs. Surgically Compressed VQC", "117"],
        ["6.7", "Dual-Surrogate Feature Attribution Comparison Scatter and Concordance", "118"],
        ["6.8", "Summary Beeswarm Plot of Clinical Covariate Impact on Model Log-Odds", "118"],
        ["6.9", "Clinical Risk Probability Calibration Curves and Reliability Diagrams", "121"],
        ["6.10", "Physical NISQ Depolarizing Noise Resilience Curves across Error Probabilities", "124"],
        ["6.11", "Cross-Dataset Diagnostic Performance Benchmark across 4 Distinct Benchmark Datasets", "127"],
        ["6.12", "Cross-Dataset Depolarizing Noise Degradation Trajectories", "128"],
        ["6.13", "Multi-Component Pipeline Ablation Study Metric Comparison", "132"],
        ["6.14", "Final Benchmark Multi-Model Diagnostic Accuracy and Clinical Sensitivity Bar Chart", "135"]
    ]

    active_lof = lof_rows if lof_rows is not None else default_lof_rows
    add_tbl(doc, ["FIGURE NO.", "TITLE", "PAGE NO."], active_lof, col_widths=[1.2, 4.2, 0.9])
    doc.add_page_break()

    # -------------------------------------------------------------
    # 8. LIST OF TABLES
    # -------------------------------------------------------------
    p_lot_title = doc.add_paragraph()
    p_lot_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_lot_title.paragraph_format.space_before = Pt(12)
    p_lot_title.paragraph_format.space_after = Pt(18)
    r = p_lot_title.add_run("LIST OF TABLES")
    r.font.name = "Times New Roman"
    r.font.size = Pt(18)
    r.bold = True
    r.underline = True

    default_lot_rows = [
        ["2.1", "Comparative Study of Existing Works in Clinical Machine Learning and Quantum Computing", "27"],
        ["3.1", "Hardware Specifications of Experimental Workstation", "32"],
        ["3.2", "Software Environment and Framework Specifications", "33"],
        ["3.3", "Clinical Cohort Covariates and Physiological Statistics (Pima Diabetes Database)", "35"],
        ["3.4", "Summary of Benchmark Datasets Utilized in Cross-Domain Validation", "38"],
        ["6.1", "Comprehensive Diagnostic Benchmark across Classical Baselines and Baseline VQC", "102"],
        ["6.2", "Variational Quantum Circuit Architecture Grid Study (Depths 1–3, 4 vs 6 Qubits)", "105"],
        ["6.3", "Circuit Compression and Soft Surgery Empirical Benchmark on Pima Diabetes", "108"],
        ["6.4", "Layer Scoring Function Ablation Study (Mean Magnitude vs. Entanglement vs. Product)", "113"],
        ["6.5", "Dual-Surrogate Fidelity and Sensitivity Analysis across Progressive Surgery Strengths", "115"],
        ["6.6", "Clinical Probability Calibration Metrics Before and After Non-Parametric Isotonic Regression", "120"],
        ["6.7", "Physical NISQ Depolarizing Noise Resilience Study across Error Probabilities p in [0.0, 0.02]", "123"],
        ["6.8", "Multi-Dataset Diagnostic Performance and Resource Footprint Benchmark", "126"],
        ["6.9", "10-Seed Statistical Significance Summary Reporting Mean, Std, and 95% Confidence Intervals", "130"],
        ["6.10", "Paired Statistical Hypothesis Testing Results (Mild Soft Surgery vs. Baseline VQC, N=10)", "131"],
        ["6.11", "Systematic Pipeline Component Ablation Study", "132"],
        ["6.12", "Comparison with State-of-the-Art Quantum and Classical Clinical Pruning Literature", "134"]
    ]

    active_lot = lot_rows if lot_rows is not None else default_lot_rows
    add_tbl(doc, ["TABLE NO.", "TITLE", "PAGE NO."], active_lot, col_widths=[1.2, 4.2, 0.9])
    doc.add_page_break()

    # -------------------------------------------------------------
    # 9. LIST OF ABBREVIATIONS
    # -------------------------------------------------------------
    p_loa_title = doc.add_paragraph()
    p_loa_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_loa_title.paragraph_format.space_before = Pt(12)
    p_loa_title.paragraph_format.space_after = Pt(18)
    r = p_loa_title.add_run("LIST OF ABBREVIATIONS")
    r.font.name = "Times New Roman"
    r.font.size = Pt(18)
    r.bold = True
    r.underline = True

    loa_rows = [
        ["AI", "Artificial Intelligence"],
        ["AUC", "Area Under the ROC Curve"],
        ["BMI", "Body Mass Index"],
        ["CI", "Confidence Interval"],
        ["CNOT", "Controlled-NOT (Two-Qubit Entangling Gate)"],
        ["COBYLA", "Constrained Optimization BY Linear Approximation"],
        ["ECE", "Expected Calibration Error"],
        ["EDA", "Exploratory Data Analysis"],
        ["FNR", "False Negative Rate"],
        ["FPR", "False Positive Rate"],
        ["IDF", "International Diabetes Federation"],
        ["IoMT", "Internet of Medical Things"],
        ["LACS", "Layer-Wise Adaptive Circuit Surgery"],
        ["ML", "Machine Learning"],
        ["MLP", "Multi-Layer Perceptron"],
        ["NIDDK", "National Institute of Diabetes and Digestive and Kidney Diseases"],
        ["NISQ", "Noisy Intermediate-Scale Quantum"],
        ["PCA", "Principal Component Analysis"],
        ["PQC", "Parameterized Quantum Circuit"],
        ["QML", "Quantum Machine Learning"],
        ["QPU", "Quantum Processing Unit"],
        ["RBF", "Radial Basis Function"],
        ["ROC", "Receiver Operating Characteristic"],
        ["SHAP", "SHapley Additive exPlanations"],
        ["SVM", "Support Vector Machine"],
        ["TBME", "Transactions on Biomedical Engineering"],
        ["TreeSHAP", "Tree-based SHapley Additive exPlanations"],
        ["UCI", "University of California, Irvine Machine Learning Repository"],
        ["VQC", "Variational Quantum Classifier"],
        ["WMSDSCM", "Weighted Multisize Depthwise Separable Convolution Module"],
        ["XAI", "Explainable Artificial Intelligence"],
        ["XGBoost", "eXtreme Gradient Boosting"]
    ]

    add_tbl(doc, ["ABBREVIATION", "EXPANSION / DESCRIPTION"], loa_rows, col_widths=[1.8, 4.5])
    doc.add_page_break()

print("Primary pages module loaded successfully with authentic colors, roll number 25191D5802, and college logo.")
