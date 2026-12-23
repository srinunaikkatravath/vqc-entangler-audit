import os, sys
sys.path.insert(0, os.path.abspath("."))
from scripts.generate_phase4a_final_tables import build_markdown_section

new_section = build_markdown_section()
report_path = "REPORT.md"

with open(report_path, "r", encoding="utf-8") as f:
    text = f.read()

header_target = "## Phase 4A: Pruning Study Protocol and Pre-Specification"
if header_target in text:
    updated_text = text + "\n\n" + new_section
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(updated_text)
    print("Successfully appended Phase 4A results to REPORT.md")
else:
    print("Header target not found!")
