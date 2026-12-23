"""
Two-Pass Document Builder and Page Number Calibration Script.
Accurately calibrates all page numbers in Table of Contents, List of Figures,
and List of Tables using Microsoft Word's layout engine.
Enforces multi-section layout:
- Section 1: Front Matter (Roman numerals i, ii, iii... with Title page suppressed)
- Section 2: Main Chapters (Arabic numerals starting at Page 1)
"""

import os
import sys
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
import win32com.client

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from build_full_thesis import (
    set_cell_background, set_cell_margins, set_table_borders,
    add_p, add_heading_1, add_heading_2, add_heading_3, add_heading_4,
    add_fig, add_tbl, add_algorithm_box
)

def add_roman_footer(section):
    """Add roman numeral footer (i, ii, iii...) to Section 1, with first page suppressed."""
    section.different_first_page_header_footer = True
    
    # Normal footer for page 2 onwards (Certificate is page ii, etc.)
    footer = section.footer
    f_p = footer.paragraphs[0]
    f_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = f_p.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(120, 120, 120)
    
    fld1 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
    instr = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>')
    fld2 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
    fld3 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
    run._r.append(fld1)
    run._r.append(instr)
    run._r.append(fld2)
    run._r.append(fld3)

    # First page footer is left completely empty!
    first_footer = section.first_page_footer
    p_first = first_footer.paragraphs[0]
    p_first.text = ""

    # Format page numbers as romanLower starting at 1
    sectPr = section._sectPr
    pgNumType = parse_xml(f'<w:pgNumType {nsdecls("w")} w:fmt="romanLower" w:start="1"/>')
    sectPr.append(pgNumType)

def add_arabic_footer(section):
    """Add Arabic page numbers (Page 1, Page 2...) to Section 2, restarting at 1."""
    section.different_first_page_header_footer = False
    section.footer.is_linked_to_previous = False
    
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

    # Format page numbers as decimal starting at 1
    sectPr = section._sectPr
    pgNumType = parse_xml(f'<w:pgNumType {nsdecls("w")} w:fmt="decimal" w:start="1"/>')
    sectPr.append(pgNumType)

def build_document(output_filename, custom_toc=None, custom_lof=None, custom_lot=None):
    """Build the complete document with multi-section structure."""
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

    from thesis_sections.primary_pages import build_primary_pages
    from thesis_sections.chapter1 import build_chapter_1
    from thesis_sections.chapter2 import build_chapter_2
    from thesis_sections.chapter3 import build_chapter_3
    from thesis_sections.chapter4 import build_chapter_4
    from thesis_sections.chapter5 import build_chapter_5
    from thesis_sections.chapter6 import build_chapter_6
    from thesis_sections.chapter7 import build_chapter_7
    from thesis_sections.references import build_references

    build_primary_pages(doc, toc_rows=custom_toc, lof_rows=custom_lof, lot_rows=custom_lot)

    # SECTION 2: MAIN CHAPTERS & REFERENCES (Restarts at Arabic Page 1)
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

    doc.save(output_filename)
    return output_filename

def extract_page_numbers_via_word(docx_path):
    """Extract the exact section-2 page numbers for all headings, figures, and tables using Word."""
    abs_path = os.path.abspath(docx_path)
    word = win32com.client.Dispatch("Word.Application")
    word.Visible = False
    
    doc = word.Documents.Open(abs_path)
    
    # Force layout calculation
    doc.Repaginate()
    
    heading_pages = {}
    figure_pages = {}
    table_pages = {}
    
    for i in range(1, doc.Paragraphs.Count + 1):
        p = doc.Paragraphs(i)
        t = p.Range.Text.strip()
        if not t:
            continue
            
        page = p.Range.Information(3) # wdActiveEndPageNumber (relative to current section!)
        
        # Check Chapter and Section Headings
        if t.startswith("CHAPTER"):
            heading_pages[t.split("\n")[0].strip()] = page
        elif t.startswith("REFERENCES"):
            heading_pages["REFERENCES"] = page
        elif len(t) > 3 and t[:2].isdigit() and t[2] == '.' and t[3].isdigit():
            # e.g., 1.1 Background or 4.3.1 Clinical Data Preprocessing...
            key = t.split()[0] # e.g., '1.1' or '4.3.1'
            if key not in heading_pages:
                heading_pages[key] = page
        elif t.startswith("Fig. ") and ":" in t:
            # e.g., Fig. 4.1: Overall Architecture...
            f_num = t.split(":")[0].replace("Fig. ", "").strip()
            if f_num not in figure_pages:
                figure_pages[f_num] = page
        elif t.startswith("Table ") and ":" in t:
            # e.g., Table 2.1: Comparative Study...
            t_num = t.split(":")[0].replace("Table ", "").strip()
            if t_num not in table_pages:
                table_pages[t_num] = page

    doc.Close(False)
    word.Quit()
    
    return heading_pages, figure_pages, table_pages

print("Calibration engine helper loaded.")
