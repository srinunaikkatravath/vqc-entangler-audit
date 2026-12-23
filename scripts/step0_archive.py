import os
import shutil

ARCHIVE_DIR = os.path.join("archive", "old_papers")
FIG_DIR = os.path.join(ARCHIVE_DIR, "figures")
TAB_DIR = os.path.join(ARCHIVE_DIR, "tables")
RES_FIG_DIR = os.path.join(ARCHIVE_DIR, "results_figures")
DOC_DIR = os.path.join(ARCHIVE_DIR, "word_docs")

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)
os.makedirs(RES_FIG_DIR, exist_ok=True)
os.makedirs(DOC_DIR, exist_ok=True)

# 1. Root manuscripts
root_manuscripts = [
    "IEEE_Conference_Paper.md",
    "IEEE_Conference_Paper.tex",
    "Federated_IEEE_Paper.md",
    "Federated_IEEE_Paper.tex",
    "Overleaf_Project_VQC.zip",
    "Overleaf_Project_VQC_backup.zip",
]

for f in root_manuscripts:
    if os.path.exists(f):
        dest = os.path.join(ARCHIVE_DIR, f)
        shutil.move(f, dest)
        print(f"Moved: {f} -> {dest}")

# 2. Word docs in root
word_docs = [
    "Primary Pages.docx",
    "Project_Report.docx",
    "Project_Thesis_Report.docx",
    "Thesis.docx",
    "test_calibrated_doc.docx",
    "test_roman_switch.docx",
    "test_sections.docx",
    "~$st_calibrated_doc.docx",
]

for f in word_docs:
    if os.path.exists(f):
        dest = os.path.join(DOC_DIR, f)
        shutil.move(f, dest)
        print(f"Moved: {f} -> {dest}")

# 3. Old generated tables in results/tables/
if os.path.exists("results/tables"):
    for f in os.listdir("results/tables"):
        src = os.path.join("results/tables", f)
        dest = os.path.join(TAB_DIR, f)
        shutil.move(src, dest)
        print(f"Moved table: {src} -> {dest}")

# 4. Old figures in figures/
if os.path.exists("figures"):
    for f in os.listdir("figures"):
        src = os.path.join("figures", f)
        dest = os.path.join(FIG_DIR, f)
        shutil.move(src, dest)
        print(f"Moved figure: {src} -> {dest}")

# 5. Old figures in results/figures/
if os.path.exists("results/figures"):
    for f in os.listdir("results/figures"):
        src = os.path.join("results/figures", f)
        dest = os.path.join(RES_FIG_DIR, f)
        shutil.move(src, dest)
        print(f"Moved result figure: {src} -> {dest}")

# 6. Specific old visualization pngs in results/
res_pngs = ["loss_curves_4cnot.png", "mask_heatmap.png", "vitality_rank.png"]
for f in res_pngs:
    src = os.path.join("results", f)
    if os.path.exists(src):
        dest = os.path.join(RES_FIG_DIR, f)
        shutil.move(src, dest)
        print(f"Moved result plot: {src} -> {dest}")

print("Archiving file moves completed successfully.")
