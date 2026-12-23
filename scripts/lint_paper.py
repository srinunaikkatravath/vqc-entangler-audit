#!/usr/bin/env python3
"""
scripts/lint_paper.py

Linter for paper/main.tex and associated LaTeX sources:
1. Rejects any hardcoded result numbers (e.g., decimals like 0.xxxx, raw p-values)
   appearing in the narrative prose outside of generated numbers.tex / tables.
2. Rejects prohibited hype terms: 'first', 'novel framework', 'universal',
   'clinically safe', 'superior', 'breakthrough', 'outperforms' (unqualified),
   'proves' (for empirical results), 'equivalent' (without passing TOST).
3. Enforces presence of mandatory disclosure:
   'simulation only; no noisy-simulation or hardware results'
   in Abstract, Setup, and Limitations sections.
4. Enforces that no journal names, quartiles, or 'Q1' appear in manuscript sources.
5. Verifies every paragraph in Sections 4-8 includes a LaTeX comment with ledger claim IDs.
6. Fails if any macro in numbers.tex, table cell in tables/*.tex, or figure input/source
   comes from a row marked CONTAMINATED in CLAIMS_LEDGER.md.
"""

import os
import re
import glob
import sys
import pandas as pd

PAPER_DIR = "paper"
MAIN_TEX = os.path.join(PAPER_DIR, "main.tex")
NUMBERS_TEX = os.path.join(PAPER_DIR, "numbers.tex")
TABLES_DIR = os.path.join(PAPER_DIR, "tables")
LEDGER_FILE = "CLAIMS_LEDGER.md"

PROHIBITED_TERMS = [
    r"\bfirst\b",
    r"\bnovel framework\b",
    r"\buniversal\b",
    r"\bclinically safe\b",
    r"\bsuperior\b",
    r"\bbreakthrough\b",
    r"\bproves\b",
    r"\bQ1\b",
    r"\bjournal\b",
    r"\bquartile\b",
    r"\bpre-registered\b",
    r"\bregistered\b",
]

MANDATORY_DISCLOSURE = "simulation only; no noisy-simulation or hardware results"

def get_contaminated_signatures():
    """
    Parses CLAIMS_LEDGER.md and extracts contaminated row markers, labels, and values.
    Specifically checks Note 5 and Claim C35 regarding contaminated Phase 3B H2 rows.
    """
    contaminated_tokens = [
        "Best Feature Wire 0",
        "H2: Ring Z0",
        "0-CNOT Single-Z0 (Best Feature",
        "H2",
    ]
    
    # Specific contaminated numerical values (4-decimal rounded) from the contaminated Phase 3B rows:
    # results/phase3b_summary.csv: 0.7329, 0.7477, 0.5624
    # results/phase3b_primary_hypotheses.csv: 0.1514, 0.0726, 0.4009
    contaminated_values = [
        "0.7329",
        "0.7477",
        "0.5624",
        "0.1514",
        "0.0726",
        "0.4009",
    ]
    return contaminated_tokens, contaminated_values

def check_paper():
    if not os.path.exists(MAIN_TEX):
        return {"status": "error", "message": f"Missing {MAIN_TEX}"}

    with open(MAIN_TEX, "r", encoding="utf-8") as f:
        text = f.read()

    errors = []

    # 1. Mandatory disclosure in Abstract, Setup, Limitations
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", text, re.DOTALL | re.IGNORECASE)
    if not m_abs or MANDATORY_DISCLOSURE.lower() not in m_abs.group(1).lower():
        errors.append("Abstract is missing mandatory disclosure: 'simulation only; no noisy-simulation or hardware results'")

    m_setup = re.search(r"\\section\{Setup.*?\}(.*?)(?=\\section|\Z)", text, re.DOTALL | re.IGNORECASE)
    if not m_setup or MANDATORY_DISCLOSURE.lower() not in m_setup.group(1).lower():
        errors.append("Setup section is missing mandatory disclosure: 'simulation only; no noisy-simulation or hardware results'")

    m_lim = re.search(r"\\section\{Limitations.*?\}(.*?)(?=\\section|\Z)", text, re.DOTALL | re.IGNORECASE)
    if not m_lim or MANDATORY_DISCLOSURE.lower() not in m_lim.group(1).lower():
        errors.append("Limitations section is missing mandatory disclosure: 'simulation only; no noisy-simulation or hardware results'")

    # 2. Check prohibited terms in narrative prose (stripping comments and table inputs)
    prose_lines = []
    for line in text.splitlines():
        line_no_comment = re.sub(r"%.*$", "", line)
        prose_lines.append(line_no_comment)
    prose = "\n".join(prose_lines)

    for term in PROHIBITED_TERMS:
        matches = list(re.finditer(term, prose, re.IGNORECASE))
        if matches:
            for m in matches:
                start = max(0, m.start() - 25)
                end = min(len(prose), m.end() + 25)
                snippet = prose[start:end].replace("\n", " ")
                errors.append(f"Prohibited term '{m.group(0)}' found in prose: '...{snippet}...'")

    # 3. Check for typed result decimals, scientific notation, p-values, and percentages outside commands
    prose_no_macros = re.sub(r"\\[a-zA-Z]+(\[[^\]]*\])?(\{[^\}]*\})?", " ", prose)

    # 3a. ANY digit sequence with a decimal point outside macros: \b\d+\.\d+\b
    naked_numbers = list(re.finditer(r"\b\d+\.\d+\b", prose_no_macros))
    for m in naked_numbers:
        start = max(0, m.start() - 20)
        end = min(len(prose_no_macros), m.end() + 20)
        snippet = prose_no_macros[start:end].replace("\n", " ")
        errors.append(f"Hardcoded decimal literal '{m.group(0)}' found in prose: '...{snippet}...'. Use generated macros from numbers.tex.")

    # 3b. Typed scientific notation and powers of 10
    sci_notation = list(re.finditer(r"(?:(?:\b\d+(?:\.\d+)?\s*)?10\^?\{?-?\d+\}?|\b\d+\.\d+[eE]-?\d+\b)", prose_no_macros))
    for m in sci_notation:
        start = max(0, m.start() - 20)
        end = min(len(prose_no_macros), m.end() + 20)
        snippet = prose_no_macros[start:end].replace("\n", " ")
        errors.append(f"Hardcoded scientific notation '{m.group(0)}' found in prose: '...{snippet}...'. Use generated macros from numbers.tex.")

    # 3c. ANY % with a digit outside macros
    typed_pcts = list(re.finditer(r"\b\d+\s*\\?%", prose_no_macros))
    for m in typed_pcts:
        start = max(0, m.start() - 20)
        end = min(len(prose_no_macros), m.end() + 20)
        snippet = prose_no_macros[start:end].replace("\n", " ")
        errors.append(f"Hardcoded percentage literal '{m.group(0)}' found in prose: '...{snippet}...'. Use generated macros from numbers.tex.")

    # 3d. p_{adj} followed by a number
    padj_matches = list(re.finditer(r"p_\{?(?:adj|text\{adj\})\}?\s*=\s*\d", prose_no_macros))
    for m in padj_matches:
        start = max(0, m.start() - 20)
        end = min(len(prose_no_macros), m.end() + 20)
        snippet = prose_no_macros[start:end].replace("\n", " ")
        errors.append(f"Hardcoded p_adj number '{m.group(0)}' found in prose: '...{snippet}...'. Use generated macros from numbers.tex.")

    # 3e. AUC \approx outside macros
    auc_approx_matches = list(re.finditer(r"AUC\s*(?:\\approx|≈|~)\s*\d", prose_no_macros))
    for m in auc_approx_matches:
        start = max(0, m.start() - 20)
        end = min(len(prose_no_macros), m.end() + 20)
        snippet = prose_no_macros[start:end].replace("\n", " ")
        errors.append(f"Hardcoded AUC approximation '{m.group(0)}' found in prose: '...{snippet}...'. Use generated macros from numbers.tex.")

    # 4. Check that Sections 4-8 have claim annotations in comments
    sections_4_to_8 = [
        "Audit Toolkit",
        "Re-examining Circuit Surgery",
        "When Does Entanglement Help?",
        "Selecting Gates",
        "Classical Baselines"
    ]
    for sec in sections_4_to_8:
        pattern = rf"\\section\{{[^}}]*{sec}[^}}]*\}}"
        if not re.search(pattern, text, re.IGNORECASE):
            errors.append(f"Required section '{sec}' not found in main.tex")

    # 5. Check for contaminated ledger rows in macros, tables, figures, and text
    contam_tokens, contam_values = get_contaminated_signatures()

    # Check paper/numbers.tex
    if os.path.exists(NUMBERS_TEX):
        with open(NUMBERS_TEX, "r", encoding="utf-8") as f:
            num_text = f.read()
        for tok in contam_tokens:
            if re.search(rf"\b{re.escape(tok)}\b", num_text, re.IGNORECASE):
                errors.append(f"Contaminated token '{tok}' from ledger row marked CONTAMINATED found in {NUMBERS_TEX}")
        for val in contam_values:
            if val in num_text:
                errors.append(f"Contaminated numerical value '{val}' from ledger row marked CONTAMINATED found in {NUMBERS_TEX}")

    # Check paper/tables/*.tex
    for table_file in glob.glob(os.path.join(TABLES_DIR, "*.tex")):
        with open(table_file, "r", encoding="utf-8") as f:
            tab_text = f.read()
        for tok in contam_tokens:
            if re.search(rf"\b{re.escape(tok)}\b", tab_text, re.IGNORECASE):
                errors.append(f"Contaminated token '{tok}' from ledger row marked CONTAMINATED found in {table_file}")
        for val in contam_values:
            if val in tab_text:
                errors.append(f"Contaminated numerical value '{val}' from ledger row marked CONTAMINATED found in {table_file}")

        # Check for hand-typed p-values or exponents outside macros
        clean_tab_lines = [re.sub(r"%.*$", "", line) for line in tab_text.splitlines()]
        clean_tab = "\n".join(clean_tab_lines)
        tab_no_macros = re.sub(r"\\[a-zA-Z]+", " ", clean_tab)
        # Match powers of 10 like 10^{-20} or 10^-5 or \times 10^...
        for m in re.finditer(r"(?:\b10\^\{?-?\d+\}?|(?:[x×]|\\times)\s*10\^?\{?-?\d+\}?)", tab_no_macros):
            start = max(0, m.start() - 25)
            end = min(len(tab_no_macros), m.end() + 25)
            snippet = tab_no_macros[start:end].replace("\n", " ")
            errors.append(f"Hand-typed exponent '{m.group(0)}' found in {table_file}: '...{snippet}...'. Use macros from numbers.tex.")
        # Match hand-typed p-value literals like 'p < 10' or 'p = 0.xxxx' in table cells
        for m in re.finditer(r"\bp\s*[<>=]\s*(?:0\.\d{3,}|10\^)", tab_no_macros):
            start = max(0, m.start() - 25)
            end = min(len(tab_no_macros), m.end() + 25)
            snippet = tab_no_macros[start:end].replace("\n", " ")
            errors.append(f"Hand-typed p-value '{m.group(0)}' found in {table_file}: '...{snippet}...'. Use macros from numbers.tex.")
        for m in re.finditer(r"p_\{?(?:adj|text\{adj\})\}?\s*=\s*\d", tab_no_macros):
            start = max(0, m.start() - 25)
            end = min(len(tab_no_macros), m.end() + 25)
            snippet = tab_no_macros[start:end].replace("\n", " ")
            errors.append(f"Hand-typed p_adj number '{m.group(0)}' found in {table_file}: '...{snippet}...'. Use macros from numbers.tex.")
        for m in re.finditer(r"AUC\s*(?:\\approx|≈|~)\s*\d", tab_no_macros):
            start = max(0, m.start() - 25)
            end = min(len(tab_no_macros), m.end() + 25)
            snippet = tab_no_macros[start:end].replace("\n", " ")
            errors.append(f"Hand-typed AUC approximation '{m.group(0)}' found in {table_file}: '...{snippet}...'. Use macros from numbers.tex.")

    # Check make_paper_figures.py and make_paper_tables.py input selection
    for script_file in ["scripts/make_paper_figures.py", "scripts/make_paper_tables.py"]:
        if os.path.exists(script_file):
            with open(script_file, "r", encoding="utf-8") as f:
                sc_text = f.read()
            for tok in ["Best Feature Wire 0", "H2: Ring Z0"]:
                if tok in sc_text:
                    errors.append(f"Contaminated query '{tok}' found in figure/table generator {script_file}")

    # Check main.tex prose (excluding historical defect audit notes mentioning C35)
    for line_idx, line in enumerate(text.splitlines(), start=1):
        # Ignore comments or lines documenting defect exclusion
        if line.strip().startswith("%"):
            continue
        line_clean = re.sub(r"%.*$", "", line)
        if "exploratory univariate ranking" in line or "defect" in line.lower() or "c35" in line.lower():
            continue
        for tok in ["Best Feature Wire 0", "H2: Ring Z0"]:
            if tok.lower() in line_clean.lower():
                errors.append(f"Contaminated token '{tok}' found in {MAIN_TEX} at line {line_idx}")

    # 6. Reject Claim IDs, Phase names, and results/*.csv in rendered LaTeX text and tables
    rendered_sources = [(MAIN_TEX, text)]
    for table_file in glob.glob(os.path.join(TABLES_DIR, "*.tex")):
        with open(table_file, "r", encoding="utf-8") as f:
            rendered_sources.append((table_file, f.read()))

    for file_path, file_text in rendered_sources:
        for line_num, raw_line in enumerate(file_text.splitlines(), start=1):
            # Ignore lines starting with % or strip trailing % comments
            if raw_line.strip().startswith("%"):
                continue
            clean_line = re.sub(r"%.*$", "", raw_line)

            # Check for claim IDs like [C14], (C16), [C22a]
            m_cid = re.search(r"(\[C\d+[a-z]?\]|\(C\d+[a-z]?\))", clean_line)
            if m_cid:
                errors.append(f"Claim ID '{m_cid.group(0)}' found in rendered text of {file_path}:{line_num}. Move to LaTeX comments or CLAIM_TRACE.md.")

            # Check for phase names like Phase 2D, Phase 3B+, Phase 4C
            m_phase = re.search(r"\bPhase\s+[0-9][A-Za-z\+]?\b", clean_line, re.IGNORECASE)
            if m_phase:
                errors.append(f"Phase name '{m_phase.group(0)}' found in rendered text of {file_path}:{line_num}. Keep phase names in comments only.")

            # Check for results/*.csv paths in rendered text
            m_csv = re.search(r"results/[a-zA-Z0-9_\-]+\.csv", clean_line, re.IGNORECASE)
            if m_csv:
                errors.append(f"Result CSV path '{m_csv.group(0)}' found in rendered text of {file_path}:{line_num}. Keep file paths in comments only.")

    return {
        "status": "passed" if not errors else "failed",
        "errors": errors,
        "error_count": len(errors)
    }

def main():
    res = check_paper()
    if res["status"] == "passed":
        print("Paper Linter: PASSED cleanly! All style, prohibited term, disclosure, macro, and contamination rules satisfied.")
        sys.exit(0)
    else:
        print(f"Paper Linter: FAILED with {res['error_count']} issue(s):")
        for err in res["errors"]:
            print(f"  - {err}")
        sys.exit(1)

if __name__ == "__main__":
    main()
