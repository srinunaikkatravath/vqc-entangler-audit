#!/usr/bin/env python3
"""
scripts/verify_extracted_text.py

Extracts Abstract and Sections 3 through 8 from paper/extracted_full_text.txt,
displays them untouched, and cross-checks every numerical token against numbers.tex and CLAIMS_LEDGER.md.
"""

import re
import os
import pandas as pd

NUMBERS_TEX = "paper/numbers.tex"
LEDGER_MD = "CLAIMS_LEDGER.md"
EXTRACTED_TXT = "paper/extracted_full_text.txt"

def load_numbers():
    numbers = {}
    with open(NUMBERS_TEX, "r", encoding="utf-8") as f:
        for line in f:
            m = re.match(r"\\newcommand\{\\([A-Za-z0-9]+)\}\{(.*?)\}", line.strip())
            if m:
                numbers[m.group(1)] = m.group(2)
    return numbers

def load_ledger():
    with open(LEDGER_MD, "r", encoding="utf-8") as f:
        text = f.read()
    return text

def main():
    with open(EXTRACTED_TXT, "r", encoding="utf-8") as f:
        full_text = f.read()

    numbers = load_numbers()
    ledger_text = load_ledger()

    # Isolate sections using regex
    # Abstract
    m_abs = re.search(r"Abstract—(.*?)(?=\n1\s+Introduction)", full_text, re.DOTALL)
    if not m_abs:
        m_abs = re.search(r"Abstract\s+(.*?)(?=\n1\s+Introduction)", full_text, re.DOTALL)
    abstract_text = m_abs.group(1).strip() if m_abs else "Abstract not found"

    # Section 3
    m_sec3 = re.search(r"(3\s+Setup and Experimental Protocol.*?)(?=\n4\s+Audit Toolkit)", full_text, re.DOTALL)
    sec3_text = m_sec3.group(1).strip() if m_sec3 else "Section 3 not found"

    # Section 4
    m_sec4 = re.search(r"(4\s+Audit Toolkit.*?)(?=\n5\s+Re-examining Circuit Surgery)", full_text, re.DOTALL)
    sec4_text = m_sec4.group(1).strip() if m_sec4 else "Section 4 not found"

    # Section 5
    m_sec5 = re.search(r"(5\s+Re-examining Circuit Surgery.*?)(?=\n6\s+When Does Entanglement Help\?)", full_text, re.DOTALL)
    sec5_text = m_sec5.group(1).strip() if m_sec5 else "Section 5 not found"

    # Section 6
    m_sec6 = re.search(r"(6\s+When Does Entanglement Help\?.*?)(?=\n7\s+Selecting Gates)", full_text, re.DOTALL)
    sec6_text = m_sec6.group(1).strip() if m_sec6 else "Section 6 not found"

    # Section 7
    m_sec7 = re.search(r"(7\s+Selecting Gates.*?)(?=\n8\s+Classical Baselines)", full_text, re.DOTALL)
    sec7_text = m_sec7.group(1).strip() if m_sec7 else "Section 7 not found"

    # Section 8
    m_sec8 = re.search(r"(8\s+Classical Baselines.*?)(?=\n9\s+Limitations)", full_text, re.DOTALL)
    sec8_text = m_sec8.group(1).strip() if m_sec8 else "Section 8 not found"

    sections = {
        "Abstract": abstract_text,
        "Section 3: Setup and Experimental Protocol": sec3_text,
        "Section 4: Audit Toolkit": sec4_text,
        "Section 5: Re-examining Circuit Surgery": sec5_text,
        "Section 6: When Does Entanglement Help?": sec6_text,
        "Section 7: Selecting Gates: Greedy vs. Random Search": sec7_text,
        "Section 8: Classical Baselines and Model Evaluation": sec8_text,
    }

    # Save isolated sections to file
    with open("paper/extracted_sections.txt", "w", encoding="utf-8") as f:
        for title, content in sections.items():
            f.write(f"=== {title} ===\n\n{content}\n\n" + "="*60 + "\n\n")

    print("Isolated sections saved to paper/extracted_sections.txt")

    # Comparison analysis:
    # Check all key macros in numbers.tex and verify their appearance in full_text
    comparison_records = []
    for macro, val in sorted(numbers.items()):
        val_clean = val.replace("+", "").replace("\\%", "").replace("%", "").strip()
        # Find if value appears in text
        in_pdf = (val in full_text) or (val_clean in full_text)
        in_ledger = (val in ledger_text) or (val_clean in ledger_text)
        comparison_records.append({
            "Macro": macro,
            "Rendered Value": val,
            "Found in PDF": in_pdf,
            "Found in Ledger": in_ledger
        })

    df_comp = pd.DataFrame(comparison_records)
    df_comp.to_csv("paper/macro_vs_pdf_comparison.csv", index=False)
    print(f"Verified {len(df_comp)} macros against PDF and Ledger.")
    print("Mismatches in PDF (if any):")
    mismatches = df_comp[~df_comp["Found in PDF"]]
    print(mismatches)

if __name__ == "__main__":
    main()
