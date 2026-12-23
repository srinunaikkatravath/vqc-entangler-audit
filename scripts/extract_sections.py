import os
import re
import fitz

doc = fitz.open("paper/main.pdf")
print(f"Total pages: {len(doc)}")

out_dir = "paper/page_renders"
os.makedirs(out_dir, exist_ok=True)

# Render pages 4, 7, 8, 11
for p in [4, 7, 8, 11]:
    if p <= len(doc):
        pix = doc[p-1].get_pixmap(dpi=200)
        img_path = f"{out_dir}/page_{p}.png"
        pix.save(img_path)
        print(f"Saved {img_path}")

full_text = ""
for page_num in range(len(doc)):
    page_text = doc[page_num].get_text("text")
    full_text += f"\n--- PAGE {page_num + 1} ---\n" + page_text

with open("paper/extracted_full_text.txt", "w", encoding="utf-8") as f:
    f.write(full_text)

print("Full text saved to paper/extracted_full_text.txt")
