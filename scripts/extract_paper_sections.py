import pymupdf

def main():
    doc = pymupdf.open("paper/main.pdf")
    print(f"Total Pages: {len(doc)}")
    
    full_text = []
    total_words = 0
    for page_idx, page in enumerate(doc):
        text = page.get_text()
        full_text.append(text)
        total_words += len(text.split())
    
    print(f"Total Word Count: {total_words}")
    
    combined = "\n".join(full_text)
    with open("paper/extracted_text.txt", "w", encoding="utf-8") as f:
        f.write(combined)
    print("Saved extracted text to paper/extracted_text.txt")

if __name__ == "__main__":
    main()
