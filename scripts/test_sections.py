import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

def add_footer_page_number(section, prefix=""):
    footer = section.footer
    f_p = footer.paragraphs[0]
    f_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    if prefix:
        run_pre = f_p.add_run(prefix)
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

doc = docx.Document()
s1 = doc.sections[0]
s1.top_margin = Inches(1.0)
s1.bottom_margin = Inches(0.9)
s1.left_margin = Inches(1.25)
s1.right_margin = Inches(0.8)

# Set romanLower for section 1
sectPr1 = s1._sectPr
pgNumType1 = parse_xml(f'<w:pgNumType {nsdecls("w")} w:fmt="romanLower" w:start="1"/>')
sectPr1.append(pgNumType1)
add_footer_page_number(s1)

doc.add_paragraph("Front Matter - Title Page")
doc.add_page_break()
doc.add_paragraph("Front Matter - Certificate")
doc.add_page_break()
doc.add_paragraph("Front Matter - Declaration")

# Section 2 - Main Body
s2 = doc.add_section(docx.enum.section.WD_SECTION.NEW_PAGE)
s2.top_margin = Inches(1.0)
s2.bottom_margin = Inches(0.9)
s2.left_margin = Inches(1.25)
s2.right_margin = Inches(0.8)
s2.footer.is_linked_to_previous = False

sectPr2 = s2._sectPr
pgNumType2 = parse_xml(f'<w:pgNumType {nsdecls("w")} w:fmt="decimal" w:start="1"/>')
sectPr2.append(pgNumType2)
add_footer_page_number(s2, prefix="Page ")

doc.add_paragraph("Chapter 1 - Introduction (Page 1)")
doc.add_page_break()
doc.add_paragraph("Chapter 2 - Literature (Page 2)")

doc.save("test_sections.docx")
print("Saved test_sections.docx successfully!")
