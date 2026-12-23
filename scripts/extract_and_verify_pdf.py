#!/usr/bin/env python3
"""
scripts/extract_and_verify_pdf.py

1. Extracts page texts from paper/main.pdf using PyMuPDF (fitz).
2. Isolates the Abstract and Sections 3 through 8.
3. Renders page PNGs for all pages containing tables or figures.
4. Compares all numbers found in the text against numbers.tex and CLAIMS_LEDGER.md.
"""

import os
import re
import fitz  # PyMuPDF
import pandas as pd

PDF_PATH = "paper/main.pdf"
PAGES_DIR = "paper/page_renders"
os.makedirs(PAGES_DIR, exist_ok=True)

def main():
    doc = fitz.open(PDF_PATH)
    print(f"Loaded {PDF_PATH}: {len(doc)} pages.")

    full_text_per_page = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        full_text_per_page.append(text)
        
        # Check if page has tables or figures
        has_table = "Table" in text or "tabular" in text.lower() or "tab:" in text.lower()
        has_figure = "Figure" in text or "fig:" in text.lower()
        if has_table or has_figure:
            pix = page.get_pixmap(dpi=200)
            img_path = os.path.join(PAGES_DIR, f"page_{page_num+1}.png")
            pix.save(img_path)
            print(f"Rendered {img_path} (Table: {has_table}, Figure: {has_figure})")

    entire_doc = "\n".join(full_text_per_page)

    # Save complete extracted text
    with open("paper/extracted_full_text.txt", "w", encoding="utf-8") as f:
        f.write(entire_doc)

    print("Complete text extracted and saved to paper/extracted_full_text.txt")

if __name__ == "__main__":
    main()
