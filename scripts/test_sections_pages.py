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
    section.different_first_page_header_footer = True
    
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

    first_footer = section.first_page_footer
    p_first = first_footer.paragraphs[0]
    p_first.text = ""

    sectPr = section._sectPr
    for el in sectPr.xpath('./w:pgNumType'):
        sectPr.remove(el)
    pgNumType = parse_xml(f'<w:pgNumType {nsdecls("w")} w:fmt="romanLower" w:start="1"/>')
    sectPr.append(pgNumType)

def add_arabic_footer(section):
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

def test_build():
    doc = docx.Document()
    s1 = doc.sections[0]
    s1.page_width = Inches(8.27)
    s1.page_height = Inches(11.69)
    s1.left_margin = Inches(1.25)
    s1.right_margin = Inches(0.80)
    s1.top_margin = Inches(1.00)
    s1.bottom_margin = Inches(0.90)
    add_roman_footer(s1)

    print("Building Section 1: Front Matter...")
    build_primary_pages(doc)

    print("Building Section 2: Main Chapters...")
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

    test_out = "test_calibrated_doc.docx"
    doc.save(test_out)
    print(f"Saved {test_out}")

    print("Opening Word COM to inspect layout and page numbers...")
    word = win32com.client.Dispatch("Word.Application")
    word.Visible = False
    wdoc = word.Documents.Open(os.path.abspath(test_out))
    wdoc.Repaginate()

    total_pages = wdoc.ComputeStatistics(2)
    print(f"Total physical pages in document: {total_pages}")
    print(f"Number of sections: {wdoc.Sections.Count}")

    key_items = [
        "CERTIFICATE", "STUDENT DECLARATION", "ACKNOWLEDGEMENTS", "ABSTRACT",
        "TABLE OF CONTENTS", "LIST OF FIGURES", "LIST OF TABLES", "LIST OF ABBREVIATIONS",
        "CHAPTER 1", "1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "1.7",
        "CHAPTER 2", "2.1", "2.2", "2.3", "2.4", "2.5",
        "CHAPTER 3", "3.1", "3.2", "3.3", "3.4", "3.5",
        "CHAPTER 4", "4.1", "4.2", "4.3", "4.4", "4.5", "4.6",
        "CHAPTER 5", "5.1", "5.2", "5.3", "5.4", "5.5", "5.6",
        "CHAPTER 6", "6.1", "6.2", "6.3", "6.4", "6.5",
        "CHAPTER 7", "7.1", "7.2", "7.3",
        "REFERENCES"
    ]

    extracted = {}
    for i in range(1, wdoc.Paragraphs.Count + 1):
        p = wdoc.Paragraphs(i)
        t = p.Range.Text.strip()
        if not t:
            continue
        
        info1 = p.Range.Information(1) # Adjusted page number (printed)
        info3 = p.Range.Information(3) # Physical page count
        sec_num = p.Range.Information(2) # Section number

        for item in key_items:
            if item not in extracted:
                if t.startswith(item):
                    extracted[item] = (info1, info3, sec_num)
                    print(f"Found '{item}' -> Printed Page: {info1}, Physical Page: {info3}, Section: {sec_num}")

    wdoc.Close(False)
    word.Quit()
    return extracted

if __name__ == "__main__":
    test_build()
