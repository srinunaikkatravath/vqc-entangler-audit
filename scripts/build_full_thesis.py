"""
Master Project Document Generator Script for Project-VQC.
Orchestrates the creation of the complete Master of Technology Project Report:
'Resource-Aware Hybrid Quantum-Classical Variational Classifier with Layer-Wise Adaptive Circuit Surgery,
Dual-Surrogate Explainability, and Clinical Risk Calibration for Disease Risk Stratification'

Saves the generated document to:
- 'Project_Report.docx'
- 'Project_Thesis_Report.docx'
"""

import os
import sys
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

# Set path for local imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def set_cell_background(cell, fill_hex="F2F4F7"):
    """Set background color of a table cell."""
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def set_cell_margins(cell, top=120, bottom=120, left=160, right=160):
    """Set inner padding for table cell."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(f'''
        <w:tcMar {nsdecls('w')}>
            <w:top w:w="{top}" w:type="dxa"/>
            <w:bottom w:w="{bottom}" w:type="dxa"/>
            <w:left w:w="{left}" w:type="dxa"/>
            <w:right w:w="{right}" w:type="dxa"/>
        </w:tcMar>
    ''')
    tcPr.append(tcMar)

def set_table_borders(table, color="B0B0B0", sz="4", val="single"):
    """Apply clean borders to a table."""
    tblPr = table._tbl.tblPr
    borders = parse_xml(f'''
        <w:tblBorders {nsdecls('w')}>
            <w:top w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>
            <w:left w:val="none"/>
            <w:bottom w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>
            <w:right w:val="none"/>
            <w:insideH w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>
            <w:insideV w:val="none"/>
        </w:tblBorders>
    ''')
    tblPr.append(borders)

def add_page_number_to_section(section):
    """Add 'Page X' footer to the section."""
    footer = section.footer
    f_p = footer.paragraphs[0]
    f_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = f_p.add_run("Page ")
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

def add_p(doc, text="", bold_prefix="", italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=0, space_after=6, line_spacing=1.5, font_size=12):
    """Helper to add standard body paragraph with exact styling."""
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.font.name = "Times New Roman"
        r_pre.font.size = Pt(font_size)
        r_pre.bold = True
        
    if text:
        r_txt = p.add_run(text)
        r_txt.font.name = "Times New Roman"
        r_txt.font.size = Pt(font_size)
        r_txt.italic = italic
        
    return p

def add_heading_1(doc, text, space_before=18, space_after=12):
    """Chapter Level Heading (18pt Bold Centered)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(18)
    r.bold = True
    return p

def add_heading_2(doc, text, space_before=14, space_after=6):
    """Section Heading (14pt Bold Left)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)
    r.bold = True
    return p

def add_heading_3(doc, text, space_before=10, space_after=4):
    """Subsection Heading (13pt Bold Left)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(13)
    r.bold = True
    return p

def add_heading_4(doc, text, space_before=8, space_after=2):
    """Sub-subsection Heading (12pt Bold Left)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.bold = True
    return p

def add_fig(doc, img_rel_path, fig_label, caption_text, width_in=5.8):
    """Embed centered high-res image with academic caption."""
    if os.path.exists(img_rel_path):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(10)
        p_img.paragraph_format.space_after = Pt(4)
        run_img = p_img.add_run()
        run_img.add_picture(img_rel_path, width=Inches(width_in))
        
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_before = Pt(2)
        p_cap.paragraph_format.space_after = Pt(14)
        p_cap.paragraph_format.keep_with_next = False
        
        r_lbl = p_cap.add_run(f"Fig. {fig_label}: ")
        r_lbl.bold = True
        r_lbl.font.name = "Times New Roman"
        r_lbl.font.size = Pt(10.5)
        
        r_cap = p_cap.add_run(caption_text)
        r_cap.font.name = "Times New Roman"
        r_cap.font.size = Pt(10.5)
    else:
        print(f"Warning: Figure image not found at {img_rel_path}")

def add_tbl(doc, headers, rows_data, col_widths=None, tbl_label="", caption_text=""):
    """Insert a professional, styled academic table."""
    if tbl_label and caption_text:
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_before = Pt(12)
        p_cap.paragraph_format.space_after = Pt(6)
        p_cap.paragraph_format.keep_with_next = True
        
        r_lbl = p_cap.add_run(f"Table {tbl_label}: ")
        r_lbl.bold = True
        r_lbl.font.name = "Times New Roman"
        r_lbl.font.size = Pt(11)
        
        r_cap = p_cap.add_run(caption_text)
        r_cap.bold = False
        r_cap.italic = True
        r_cap.font.name = "Times New Roman"
        r_cap.font.size = Pt(11)

    table = doc.add_table(rows=len(rows_data) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table, color="7F8C8D", sz="4", val="single")
    
    # Header Row
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        set_cell_background(hdr_cells[i], "EAEDED")
        set_cell_margins(hdr_cells[i], top=100, bottom=100, left=140, right=140)
        p = hdr_cells[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        for r in p.runs:
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(10)
            
    # Data Rows
    for r_idx, row in enumerate(rows_data):
        row_cells = table.rows[r_idx + 1].cells
        bg_color = "FFFFFF" if r_idx % 2 == 0 else "FDFEFE"
        for c_idx, val in enumerate(row):
            row_cells[c_idx].text = str(val)
            set_cell_background(row_cells[c_idx], bg_color)
            set_cell_margins(row_cells[c_idx], top=80, bottom=80, left=140, right=140)
            p = row_cells[c_idx].paragraphs[0]
            val_str = str(val).replace('.', '', 1).replace('-', '', 1).replace('%', '', 1)
            if val_str.isdigit() or len(str(val)) <= 6:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            for r in p.runs:
                r.font.name = "Times New Roman"
                r.font.size = Pt(9.5)
                
    if col_widths and len(col_widths) == len(headers):
        for row in table.rows:
            for idx, width in enumerate(col_widths):
                row.cells[idx].width = Inches(width)
                
    p_spacer = doc.add_paragraph()
    p_spacer.paragraph_format.space_before = Pt(0)
    p_spacer.paragraph_format.space_after = Pt(6)

def add_algorithm_box(doc, alg_num, title, lines):
    """Insert a formal algorithm block."""
    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(12)
    p_cap.paragraph_format.space_after = Pt(4)
    p_cap.paragraph_format.keep_with_next = True
    r_lbl = p_cap.add_run(f"Algorithm {alg_num}: ")
    r_lbl.bold = True
    r_lbl.font.name = "Times New Roman"
    r_lbl.font.size = Pt(11)
    r_title = p_cap.add_run(title)
    r_title.bold = True
    r_title.font.name = "Times New Roman"
    r_title.font.size = Pt(11)

    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0)
    set_cell_background(cell, "F8F9FA")
    set_cell_margins(cell, top=140, bottom=140, left=180, right=180)
    set_table_borders(table, color="34495E", sz="8", val="single")

    # Add code lines
    cell.paragraphs[0].text = lines[0]
    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_before = Pt(2)
    p0.paragraph_format.space_after = Pt(1)
    p0.paragraph_format.line_spacing = 1.15
    for r in p0.runs:
        r.font.name = "Consolas"
        r.font.size = Pt(9)

    for line in lines[1:]:
        p = cell.add_paragraph(line)
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing = 1.15
        for r in p.runs:
            r.font.name = "Consolas"
            r.font.size = Pt(9)
            
    p_after = doc.add_paragraph()
    p_after.paragraph_format.space_before = Pt(0)
    p_after.paragraph_format.space_after = Pt(8)

def main():
    print("=" * 60)
    print("STARTING FULL PROJECT DOCUMENT GENERATION FOR PROJECT-VQC")
    print("=" * 60)

    doc = docx.Document()
    
    # Configure A4 Paper and Institutional Margins
    for s in doc.sections:
        s.page_width = Inches(8.27)   # A4 Width
        s.page_height = Inches(11.69) # A4 Height
        s.left_margin = Inches(1.25)  # 31.75 mm (binding margin)
        s.right_margin = Inches(0.80) # 20.3 mm
        s.top_margin = Inches(1.00)   # 25.4 mm
        s.bottom_margin = Inches(0.90)# 22.8 mm
        add_page_number_to_section(s)

    # Import Section Builders
    from thesis_sections.primary_pages import build_primary_pages
    from thesis_sections.chapter1 import build_chapter_1
    from thesis_sections.chapter2 import build_chapter_2
    from thesis_sections.chapter3 import build_chapter_3
    from thesis_sections.chapter4 import build_chapter_4
    from thesis_sections.chapter5 import build_chapter_5
    from thesis_sections.chapter6 import build_chapter_6
    from thesis_sections.chapter7 import build_chapter_7
    from thesis_sections.references import build_references

    print("Building Primary Pages (Colors, College Emblem, External Evaluation Certificate, Declaration, Abstract, TOC, Lists)...")
    build_primary_pages(doc)

    print("Building Chapter 1: Introduction...")
    build_chapter_1(doc)

    print("Building Chapter 2: Literature Survey...")
    build_chapter_2(doc)

    print("Building Chapter 3: System Requirements...")
    build_chapter_3(doc)

    print("Building Chapter 4: Proposed Methodology...")
    build_chapter_4(doc)

    print("Building Chapter 5: Implementation...")
    build_chapter_5(doc)

    print("Building Chapter 6: Results and Discussion...")
    build_chapter_6(doc)

    print("Building Chapter 7: Conclusion and Future Work...")
    build_chapter_7(doc)

    print("Building References...")
    build_references(doc)

    # Save to Project_Report.docx (Primary submission document)
    primary_out = "Project_Report.docx"
    print(f"Saving compiled document to '{primary_out}'...")
    doc.save(primary_out)
    
    # Also update Project_Thesis_Report.docx for reference
    secondary_out = "Project_Thesis_Report.docx"
    doc.save(secondary_out)
    
    file_size_mb = os.path.getsize(primary_out) / (1024 * 1024)
    print(f"SUCCESS! Project Document generated successfully: {primary_out} ({file_size_mb:.2f} MB)")
    print(f"Secondary copy updated: {secondary_out}")
    print("=" * 60)

if __name__ == "__main__":
    main()
