
from pypdf import PdfReader
import os

PDF_PATH = "sample.pdf"


def extract_text(pdf_path):
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    reader = PdfReader(pdf_path)
    pages = []

    for page_number, page in enumerate(
        reader.pages, start=1
    ):
        text = page.extract_text() or ""

        pages.append({
            "page": page_number,
            "text": text
        })

    return pages


if __name__ == "__main__":
    pages = extract_text(PDF_PATH)

    print("Total pages:", len(pages))

    for page in pages:
        print(f"\n--- Page {page['page']} ---")
        print(page["text"][:500])

    print("\nPDF ingestion completed!")
