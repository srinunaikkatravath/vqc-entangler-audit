import os
import docx
import win32com.client
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

doc = docx.Document()
s = doc.sections[0]
s.different_first_page_header_footer = True

# First page footer empty
p_first = s.first_page_footer.paragraphs[0]
p_first.text = ""

# Page 2+ footer has PAGE \* roman
f = s.footer
p = f.paragraphs[0]
run = p.add_run()
fld1 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
instr = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE \\* roman </w:instrText>')
fld2 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
fld3 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
run._r.append(fld1)
run._r.append(instr)
run._r.append(fld2)
run._r.append(fld3)

doc.add_paragraph("Cover Page (Page 1)")
doc.add_page_break()
doc.add_paragraph("Certificate Page (Page 2)")
doc.add_page_break()
doc.add_paragraph("Declaration Page (Page 3)")
doc.save("test_roman_switch.docx")

word = win32com.client.Dispatch("Word.Application")
word.Visible = False
wdoc = word.Documents.Open(os.path.abspath("test_roman_switch.docx"))
wdoc.Repaginate()
wdoc.Fields.Update()

print("Field Count:", wdoc.Sections(1).Footers(1).Range.Fields.Count)
for i in range(1, wdoc.Sections(1).Footers(1).Range.Fields.Count + 1):
    f = wdoc.Sections(1).Footers(1).Range.Fields(i)
    print(f"Field {i} Code: {repr(f.Code.Text)}, Result: {repr(f.Result.Text)}")

wdoc.Close(False)
word.Quit()
