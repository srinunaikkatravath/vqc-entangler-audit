#!/usr/bin/env python3
"""
scripts/extract_clean_sections.py

Extracts exact text of Sections 4 and 7 from paper/main.pdf.
"""

import os
import re
import pymupdf

doc = pymupdf.open("paper/main.pdf")
full_text = "\n".join([page.get_text() for page in doc])

# Extract Section 4: Audit Toolkit
sec4_match = re.search(r"(4\s+Audit Toolkit:.*?)(?=\n5\s+Re-examining Circuit Surgery)", full_text, re.DOTALL)
sec4_text = sec4_match.group(1).strip() if sec4_match else "NOT FOUND"

# Extract Section 7: Selecting Gates
sec7_match = re.search(r"(7\s+Selecting Gates:.*?)(?=\n8\s+Classical Baselines)", full_text, re.DOTALL)
sec7_text = sec7_match.group(1).strip() if sec7_match else "NOT FOUND"

with open("paper/extracted_sec4.txt", "w", encoding="utf-8") as f:
    f.write(sec4_text)

with open("paper/extracted_sec7.txt", "w", encoding="utf-8") as f:
    f.write(sec7_text)

print("Section 4 length:", len(sec4_text))
print("Section 7 length:", len(sec7_text))
